"""FID и описательная статистика изображений; сохранённые признаки можно переиспользовать."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv, io, math, hashlib, importlib.metadata, json, time
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
from scripts.common import ROOT, read, read_jsonl, write_json, new_run_directory, sha256 as sha256_file
from scripts.fastfood.prepare import stable_hash
from scripts.hagrid import augment as augmentation
METHOD_GROUP={"geometric":"Geometric","photometric":"Photometric"}
def describe(values):
    a=np.asarray(list(values),dtype=float); a=a[np.isfinite(a)]
    if not len(a): return {k:None for k in ("mean","median","std","min","max","q25","q75")}|{"n":0}
    return {"n":len(a),"mean":float(a.mean()),"median":float(np.median(a)),"std":float(a.std(ddof=1)) if len(a)>1 else 0.,
            "min":float(a.min()),"max":float(a.max()),"q25":float(np.quantile(a,.25)),"q75":float(np.quantile(a,.75))}


def gaussian_statistics(features):
    a=np.asarray(features,dtype=np.float64)
    if a.ndim!=2 or len(a)<2 or not np.isfinite(a).all(): raise ValueError("Need >=2 finite feature vectors")
    return a.mean(axis=0),np.atleast_2d(np.cov(a,rowvar=False,ddof=1))


def frechet_distance(mu_a,cov_a,mu_b,cov_b):
    """Standard FID formula and pytorch-fid numerical convention.

    SciPy >=1.18 removed sqrtm(disp=False). Calling sqrtm without that argument
    gives the same square root. No change of feature representation/dimension.
    Reference: mseitzer/pytorch-fid (Apache-2.0), calculate_frechet_distance.
    """
    from scipy.linalg import sqrtm
    mu_a=np.atleast_1d(np.asarray(mu_a,dtype=np.float64)); mu_b=np.atleast_1d(np.asarray(mu_b,dtype=np.float64))
    cov_a=np.atleast_2d(np.asarray(cov_a,dtype=np.float64)); cov_b=np.atleast_2d(np.asarray(cov_b,dtype=np.float64))
    if mu_a.shape!=mu_b.shape or cov_a.shape!=cov_b.shape or cov_a.shape!=(len(mu_a),len(mu_a)):
        raise ValueError("Mismatched Gaussian dimensions")
    if not all(np.isfinite(a).all() for a in (mu_a,mu_b,cov_a,cov_b)): raise ValueError("Nonfinite Gaussian")
    root=sqrtm(cov_a@cov_b)
    if not np.isfinite(root).all():
        offset=np.eye(len(mu_a))*1e-6
        root=sqrtm((cov_a+offset)@(cov_b+offset))
    if np.iscomplexobj(root):
        if np.max(np.abs(root.diagonal().imag))>1e-3: raise ValueError("Substantial imaginary FID component")
        root=root.real
    result=float(np.sum((mu_a-mu_b)**2)+np.trace(cov_a)+np.trace(cov_b)-2*np.trace(root))
    if not math.isfinite(result) or result < -1e-5: raise ValueError(f"Invalid FID: {result}")
    return max(0.,result)


def js_divergence(left,right):
    p=np.asarray(left,dtype=float); q=np.asarray(right,dtype=float)
    if p.sum()<=0 or q.sum()<=0: raise ValueError("Empty class distribution")
    p=p/p.sum(); q=q/q.sum(); m=(p+q)/2
    def kl(a):
        nonzero=a>0
        return float(np.sum(a[nonzero]*np.log2(a[nonzero]/m[nonzero])))
    return (kl(p)+kl(q))/2


def visual_characteristics(image,c):
    histogram=np.asarray(image.convert("L").histogram(),dtype=np.float64)
    probabilities=histogram/histogram.sum(); levels=np.arange(256,dtype=float)/255
    brightness=float(probabilities@levels)
    contrast=float(np.sqrt(probabilities@((levels-brightness)**2)))
    saturation=np.asarray(image.convert("HSV").getchannel("S").histogram(),dtype=np.float64)
    return {"brightness":brightness,"contrast":contrast,"saturation":float(saturation@levels/saturation.sum()),
            "dark_fraction":float(probabilities[:c["dark_luminance_max"]+1].sum()),
            "bright_fraction":float(probabilities[c["bright_luminance_min"]:].sum())}

def saved_fid():
    return pd.DataFrame([{'comparison':name,**r} for name,r in read(ROOT/'results/hagrid/synthetic_quality/fid.json')['main'].items()])

def fid_from_features(reference, comparison):
    return frechet_distance(*gaussian_statistics(np.asarray(reference)),*gaussian_statistics(np.asarray(comparison)))


def load_config():
    return read(ROOT/'configs/hagrid_quality.json')


def load_benchmark():
    original=read_jsonl(ROOT/'data/processed/hagrid_experiment/original.jsonl')
    synthetic=read_jsonl(ROOT/'data/synthetic/hagrid/annotations.jsonl')
    train=[dict(r,dataset='Original Train',parent_source_id=r['source_id']) for r in original if r['split']=='train']
    parents={r['source_id']:r for r in train}
    for r in original+synthetic:
        if r.get('split')!='excluded' and not augmentation.valid_boxes(r['labels'],r['bboxes'],augmentation.CLASSES):
            raise ValueError('Non-target classes or invalid boxes')
    if len(parents)!=len(train):raise ValueError('Duplicate original IDs')
    for r in synthetic:
        parent=parents.get(r['parent_source_id'])
        if parent is None or r['split']!='train' or not r['is_synthetic']:
            raise ValueError('Synthetic parent is not in Original Train')
        if any(r[k]!=parent[k] for k in ['labels','group_id','user_id']):raise ValueError('Changed labels/group/user')
        r.update(dataset=METHOD_GROUP[r['augmentation_method']],primary_class=parent['primary_class'])
    manual=[dict(r,dataset='Manual',parent_source_id=r['source_id'])
            for r in read_jsonl(ROOT/'data/annotations/hagrid/hagrid_training_final.jsonl')]
    rows=train+synthetic+manual
    if len({r['source_id'] for r in rows})!=len(rows):raise ValueError('Duplicate canonical IDs')
    return rows

def cohorts(rows):
    result={g:[r for r in rows if r["dataset"]==g] for g in GROUPS if g!="Synthetic"}
    result["Synthetic"]=result["Geometric"]+result["Photometric"]
    return result


def stratified_sample(rows,n,seed):
    """Proportional primary-folder strata; all object labels remain attached."""
    if n>len(rows) or n<1:
        raise ValueError("Invalid sample size")
    groups=defaultdict(list)
    for r in rows: groups[r["primary_class"]].append(r)
    quotas={k:int(n*len(v)/len(rows)) for k,v in groups.items()}
    remaining=n-sum(quotas.values())
    order=sorted(groups,key=lambda k:(-(n*len(groups[k])/len(rows)-quotas[k]),stable_hash(k,seed)))
    for key in order[:remaining]: quotas[key]+=1
    selected=[]
    for key in sorted(groups):
        selected.extend(sorted(groups[key],key=lambda r:stable_hash(r["source_id"],seed))[:quotas[key]])
    return sorted(selected,key=lambda r:stable_hash(r["source_id"],seed))


def review_selection(rows,n,seed):
    selected=[]
    for group in ("Geometric","Photometric"):
        part=[r for r in rows if r["dataset"]==group]
        by_class=defaultdict(list)
        for r in part: by_class[r["primary_class"]].append(r)
        chosen=[]
        for label in sorted(by_class):
            chosen.append(min(by_class[label],key=lambda r:stable_hash(r["source_id"],seed)))
        if n<len(chosen): raise ValueError("Review size cannot cover all primary classes")
        ids={r["source_id"] for r in chosen}
        candidates=sorted((r for r in part if r["source_id"] not in ids),
                          key=lambda r:(len(set(r["labels"]))<2, stable_hash(r["source_id"],seed)))
        chosen.extend(candidates[:n-len(chosen)])
        selected.extend(chosen)
    return selected


def make_plan(rows,c):
    groups=cohorts(rows)
    maps={g:{r["parent_source_id"]:r for r in groups[g]} for g in ("Geometric","Photometric")}
    common=set(maps["Geometric"])&set(maps["Photometric"])
    pool=[r for r in groups["Original Train"] if r["source_id"] in common]
    n=min(c["fid_images"] or len(pool),len(pool))
    if n%2: n-=1
    if n < 2: raise ValueError("FID needs at least two common parents")
    parents=stratified_sample(pool,n,c["seed"])
    occupied={r["group_id"] for r in parents}
    complement=[r for r in groups["Original Train"] if r["group_id"] not in occupied]
    baseline_n=min(n,len(complement))
    if baseline_n < 2: raise ValueError("Not enough group-independent Train originals for baseline")
    baseline=stratified_sample(complement,baseline_n,c["seed"]+1)
    baseline_reference=stratified_sample(parents,baseline_n,c["seed"]+1)
    ids=[r["source_id"] for r in parents]
    geometric=[maps["Geometric"][sid]["source_id"] for sid in ids]
    photometric=[maps["Photometric"][sid]["source_id"] for sid in ids]
    subset=stratified_sample(parents,min(c["tsne_per_group"],n),c["seed"]+2)
    tsne_ids=[r["source_id"] for r in subset]
    review=review_selection(rows,c["review_per_method"],c["seed"])
    plan={"seed":c["seed"],"common_sources":len(common),"fid_images":n,
          "Original Train":ids,"Geometric":geometric,"Photometric":photometric,
          "Synthetic":[geometric[i] if i<n//2 else photometric[i] for i in range(n)],
          "baseline_original": [r["source_id"] for r in baseline],
          "baseline_reference": [r["source_id"] for r in baseline_reference],
          "baseline_group_overlap":len(occupied&{r["group_id"] for r in baseline}),
          "tsne":{"Original Train":tsne_ids,"Geometric":[maps["Geometric"][sid]["source_id"] for sid in tsne_ids],
                  "Photometric":[maps["Photometric"][sid]["source_id"] for sid in tsne_ids],"Manual":[r["source_id"] for r in groups["Manual"]]},
          "review_ids":[r["source_id"] for r in review],
          "manual_fid":"Not computed: 200 images, 4 selected classes, covariance rank <=199 for 2048 features",
          "full_fid":"Not computed: primary paired equal-size protocol fixed before FID; CPU resources reserved for this protocol"}
    return plan


def feature_signature(c,records):
    protocol={"pytorch-fid":importlib.metadata.version("pytorch-fid"),"torch":importlib.metadata.version("torch"),
              "torchvision":importlib.metadata.version("torchvision"),"Pillow":importlib.metadata.version("Pillow"),
              "weights_sha256":c["weights_sha256"],"preprocessing":c["preprocessing"],"block":3,"dimensions":2048,"dtype":"float32"}
    body={"protocol":protocol,"rows":[(r["source_id"],r["sha256"]) for r in records]}
    return hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest(),protocol


def load_feature_cache(out,signature):
    index=json.loads((out/"features_index.json").read_text())
    if index["signature"]!=signature: raise ValueError("Stale feature cache")
    features=np.load(out/"inception_features.npy",mmap_mode="r",allow_pickle=False)
    done=np.load(out/"features_done.npy",mmap_mode="r",allow_pickle=False)
    if features.shape!=(len(index["rows"]),2048) or not done.all() or not np.isfinite(features).all():
        raise ValueError("Incomplete/invalid features")
    return features,{r["source_id"]:i for i,r in enumerate(index["rows"])}


def required_features(rows,plan):
    if 'feature_ids' in plan:
        ids=set(plan['feature_ids'])
        if not ids <= {r['source_id'] for r in rows}:raise ValueError('Missing planned feature IDs')
        return sorted((r for r in rows if r['source_id'] in ids),key=lambda r:r['source_id'])
    ids=set()
    for key in ("Original Train","Geometric","Photometric","baseline_original"):
        ids.update(plan[key])
    ids.update(plan["tsne"]["Manual"])
    return sorted((r for r in rows if r["source_id"] in ids),key=lambda r:r["source_id"])


def file_state(path):
    info=path.stat()
    return [info.st_size,info.st_mtime_ns,info.st_ctime_ns]


def verify_image_hashes(records,cache_path=None):
    cache=json.loads(cache_path.read_text()) if cache_path is not None and cache_path.exists() else {}
    for r in records:
        path=ROOT/r["path"]; before=file_state(path)
        entry=cache.get(r["path"])
        if entry and entry["sha256"]==r["sha256"] and entry["file_state"]==before:
            continue
        if sha256_file(path)!=r["sha256"] or file_state(path)!=before:
            raise ValueError(f"Changed image, cached features are invalid: {r['path']}")
        cache[r["path"]]={"sha256":r["sha256"],"file_state":before}
    if cache_path is not None: write_json(cache_path,cache)
    return cache


class ImageFeaturesDataset:
    """A minimal map-style dataset; only each worker's current images are decoded."""
    def __init__(self,records): self.records=records
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        import torch
        import torch.nn.functional as functional
        record=self.records[index]; path=ROOT/record["path"]
        before=file_state(path)
        if record.get("verified_file_state",before)!=before: raise ValueError("Image changed after checksum verification")
        with Image.open(path) as opened:
            pixels=np.asarray(ImageOps.exif_transpose(opened).convert("RGB")).copy()
        if file_state(path)!=before: raise ValueError("Image changed during decoding")
        tensor=torch.from_numpy(pixels).permute(2,0,1).float().unsqueeze(0)/255
        return index,functional.interpolate(tensor,size=(299,299),mode="bilinear",align_corners=False,antialias=False)[0]


def features(c,rows,out,limit=None):
    out=new_run_directory(out);out.mkdir(parents=True,exist_ok=True)
    import torch
    from torch.utils.data import DataLoader,Subset
    from pytorch_fid.inception import InceptionV3,FID_WEIGHTS_URL
    plan=json.loads((out/"sampling_plan.json").read_text())
    records=required_features(rows,plan)
    signature,protocol=feature_signature(c,records)
    verified=verify_image_hashes(records,out/"image_hash_cache.json")
    for r in records: r["verified_file_state"]=verified[r["path"]]["file_state"]
    index_path=out/"features_index.json"
    if index_path.exists():
        if json.loads(index_path.read_text())["signature"]!=signature:
            raise ValueError("Cache protocol/input changed: use a new output directory")
        array=np.load(out/"inception_features.npy",mmap_mode="r+",allow_pickle=False)
        done=np.load(out/"features_done.npy",mmap_mode="r+",allow_pickle=False)
    else:
        array=np.lib.format.open_memmap(out/"inception_features.npy",mode="w+",dtype="float32",shape=(len(records),2048))
        done=np.lib.format.open_memmap(out/"features_done.npy",mode="w+",dtype="bool",shape=(len(records),))
        array[:]=np.nan; done[:]=False; array.flush(); done.flush()
        write_json(index_path,{"signature":signature,"protocol":protocol,"rows":[{k:r[k] for k in ("source_id","sha256","path","dataset")} for r in records]})
        reuse=ROOT/c.get("feature_reuse_dir",".local/no_feature_cache")
        if (reuse/"features_index.json").exists():
            previous=json.loads((reuse/"features_index.json").read_text())
            reused=0
            if previous["protocol"]==protocol:
                old=np.load(reuse/"inception_features.npy",mmap_mode="r",allow_pickle=False)
                old_done=np.load(reuse/"features_done.npy",mmap_mode="r",allow_pickle=False)
                positions={(r["source_id"],r["sha256"]):i for i,r in enumerate(previous["rows"])}
                for i,r in enumerate(records):
                    j=positions.get((r["source_id"],r["sha256"]))
                    if j is not None and old_done[j] and np.isfinite(old[j]).all():
                        array[i]=old[j]; done[i]=True; reused+=1
                array.flush();done.flush()
            write_json(out/"cache_reuse_check.json",{"matching_protocol":previous["protocol"]==protocol,
                       "reused_features":reused,"required_features":len(records),"source":str(reuse.relative_to(ROOT)),
                       "matching":"source_id + current verified SHA256 + exact preprocessing/weights/library versions"})
    pending=np.flatnonzero(~done | ~np.isfinite(array).all(axis=1)).tolist()
    if limit is not None: pending=pending[:limit]
    if not pending:
        if not (out/"features_progress.json").exists():
            write_json(out/"features_progress.json",{"runs":[],"total_seconds":0,"cached_features":int(done.sum()),"required_features":len(records)})
        print(f"Inception: reuse {int(done.sum())} cached features",flush=True); return
    torch.set_num_threads(c["torch_threads"]); torch.manual_seed(c["seed"])
    torch.hub.set_dir(str(ROOT/c["model_cache"]))
    device="cuda" if c["device"]=="auto" and torch.cuda.is_available() else ("cpu" if c["device"]=="auto" else c["device"])
    started=time.perf_counter()
    weights=ROOT/c["model_cache"]/"checkpoints"/FID_WEIGHTS_URL.rsplit("/",1)[1]
    if not weights.is_file():raise FileNotFoundError('Нужны сохранённые FID-веса: '+str(weights))
    if sha256_file(weights)!=c["weights_sha256"]: raise ValueError("Unexpected FID weights")
    model=InceptionV3([3],resize_input=False,normalize_input=True,use_fid_inception=True).to(device).eval()
    loader=DataLoader(Subset(ImageFeaturesDataset(records),pending),batch_size=c["batch_size"],shuffle=False,
                      num_workers=c["loader_workers"],pin_memory=device.startswith("cuda"))
    progress_path=out/"features_progress.json"
    old=json.loads(progress_path.read_text()) if progress_path.exists() else {"runs":[],"total_seconds":0}
    completed=0
    run={"seconds":0.,"completed":0,"device":device,"batch_size":c["batch_size"],
         "torch_threads":c["torch_threads"],"loader_workers":c["loader_workers"],"status":"running"}
    for previous in old["runs"]:
        if previous.get("status")=="running": previous.update(status="interrupted",time_is_lower_bound=True)
    old["runs"].append(run)
    write_json(progress_path,old)
    try:
        for indices,batch in loader:
            with torch.inference_mode(): values=model(batch.to(device))[0].flatten(1).cpu().numpy()
            if values.shape!=(len(indices),2048) or not np.isfinite(values).all(): raise ValueError("Nonfinite Inception features")
            array[indices.numpy()]=values; array.flush()
            done[indices.numpy()]=True; done.flush(); completed+=len(indices)
            if completed%200<c["batch_size"] or completed==len(pending):
                run.update(seconds=time.perf_counter()-started,completed=completed)
                old.update(total_seconds=sum(r["seconds"] for r in old["runs"]),cached_features=int(done.sum()),required_features=len(records))
                write_json(progress_path,old)
                print(f"Inception: {int(done.sum())}/{len(records)}; run {time.perf_counter()-started:.1f} s",flush=True)
    finally:
        elapsed=time.perf_counter()-started
        run.update(seconds=elapsed,completed=completed,status="complete" if completed==len(pending) else "interrupted")
        old["total_seconds"]=sum(r["seconds"] for r in old["runs"]); old["cached_features"]=int(done.sum()); old["required_features"]=len(records)
        write_json(progress_path,old)


def fid(c,rows,out):
    out=new_run_directory(out);out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((out/"sampling_plan.json").read_text())
    verify_image_hashes(required_features(rows,plan),out/"image_hash_cache.json")
    signature,_=feature_signature(c,required_features(rows,plan))
    result_protocol={"feature_signature":signature,"sampling_plan_sha256":sha256_file(out/"sampling_plan.json"),
                     "repeat_images":c["repeat_images"],"repeat_seeds":c["repeat_seeds"],"implementation":"gaussian-fid-scipy-sqrtm-v1",
                     "numpy":importlib.metadata.version("numpy"),"scipy":importlib.metadata.version("scipy")}
    results_signature=hashlib.sha256(json.dumps(result_protocol,sort_keys=True).encode()).hexdigest()
    array,positions=load_feature_cache(out,signature)
    def selected(ids): return np.asarray(array[[positions[sid] for sid in ids]],dtype=np.float64)
    def evaluate(ids_a,ids_b):
        mean_a,cov_a=gaussian_statistics(selected(ids_a)); mean_b,cov_b=gaussian_statistics(selected(ids_b))
        return frechet_distance(mean_a,cov_a,mean_b,cov_b)
    path=out/"fid_results.json"
    result=json.loads(path.read_text()) if path.exists() else {}
    if result and result.get("results_signature")!=results_signature: raise ValueError("Stale FID results")
    result=result or {"feature_signature":signature,"results_signature":results_signature,"protocol":result_protocol,
                     "implementation":"pytorch-fid Inception pool3 2048; standard Gaussian FID; SciPy sqrtm API adaptation",
                     "main":{},"repeats":[],"manual_fid":plan["manual_fid"],"full_fid":plan["full_fid"]}
    started=time.perf_counter()
    for group in ("Geometric","Photometric","Synthetic","Original baseline"):
        if group in result["main"]: continue
        ids_b=plan["baseline_original"] if group=="Original baseline" else plan[group]
        ids_a=plan.get("baseline_reference",plan["Original Train"]) if group=="Original baseline" else plan["Original Train"]
        comparison_started=time.perf_counter(); value=evaluate(ids_a,ids_b)
        result["main"][group]={"fid":value,"n_reference":len(ids_a),"n_comparison":len(ids_b),"seconds":time.perf_counter()-comparison_started}
        write_json(path,result); print(f"FID {group}: {value:.6f}",flush=True)
    lookup={r["source_id"]:r for r in rows}
    for seed in c["repeat_seeds"]:
        if any(r["seed"]==seed for r in result["repeats"]): continue
        repeat_started=time.perf_counter(); n=min(c["repeat_images"],plan["fid_images"],len(plan["baseline_original"]))
        parents=stratified_sample([lookup[sid] for sid in plan["Original Train"]],n,seed)
        index={sid:i for i,sid in enumerate(plan["Original Train"])}
        indices=[index[r["source_id"]] for r in parents]
        original=[r["source_id"] for r in parents]
        geo=[plan["Geometric"][i] for i in indices]; photo=[plan["Photometric"][i] for i in indices]
        mixed=[geo[i] if i<n//2 else photo[i] for i in range(n)]
        baseline=[r["source_id"] for r in stratified_sample([lookup[sid] for sid in plan["baseline_original"]],n,seed)]
        values={g:evaluate(original,ids) for g,ids in (("Geometric",geo),("Photometric",photo),("Synthetic",mixed),("Original baseline",baseline))}
        result["repeats"].append({"seed":seed,"images":n,"values":values,"parent_ids":original,"baseline_ids":baseline,"seconds":time.perf_counter()-repeat_started})
        write_json(path,result); print(f"FID repeat {seed}: {values}",flush=True)
    result["repeat_summary"]={g:describe(r["values"][g] for r in result["repeats"]) for g in result["main"]}
    result["repeat_scope"]="Subsamples of fixed parent and baseline pools; not independent reruns or confidence intervals"
    result["last_run_seconds"]=time.perf_counter()-started
    result["computation_seconds"]=sum(r["seconds"] for r in result["main"].values())+sum(r["seconds"] for r in result["repeats"])
    write_json(path,result)


def bbox_records(rows):
    result=[]
    for r in rows:
        for i,box in enumerate(r["bboxes"]):
            a=np.asarray(box,dtype=float)
            finite=a.shape==(4,) and np.isfinite(a).all()
            if finite:
                x,y,w,h=a; nonpositive=w<=0 or h<=0
                outside=x<0 or y<0 or x+w>1+1e-12 or y+h>1+1e-12
                record={"area":float(w*h),"width":float(w),"height":float(h),"aspect_ratio":float(w/h) if h>0 else None,
                        "center_x":float(x+w/2),"center_y":float(y+h/2),"outside":bool(outside),"nonpositive":bool(nonpositive)}
            else: record={k:None for k in ("area","width","height","aspect_ratio","center_x","center_y")}|{"outside":False,"nonpositive":False}
            result.append({"source_id":r["source_id"],"dataset":r["dataset"],"label":r["labels"][i],"box_index":i,
                           "invalid":not finite or (record["outside"] or record["nonpositive"]),**record})
    return pd.DataFrame(result)


def tsne(c,rows,out):
    out=new_run_directory(out);out.mkdir(parents=True,exist_ok=True)
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    plan=json.loads((out/"sampling_plan.json").read_text())
    verify_image_hashes(required_features(rows,plan),out/"image_hash_cache.json")
    signature,_=feature_signature(c,required_features(rows,plan)); array,positions=load_feature_cache(out,signature)
    ids=[sid for group in plan["tsne"].values() for sid in group]
    lookup={r["source_id"]:r for r in rows}
    values=np.asarray(array[[positions[sid] for sid in ids]])
    original=np.array([lookup[sid]["dataset"]=="Original Train" for sid in ids])
    pca=PCA(n_components=min(c["pca_components"],int(original.sum())-1),svd_solver="randomized",random_state=c["seed"])
    pca.fit(values[original]); reduced=pca.transform(values)
    estimator=TSNE(n_components=2,random_state=c["seed"],n_jobs=2,**c["tsne"])
    coordinates=estimator.fit_transform(reduced)
    records=[]
    for sid,xy in zip(ids,coordinates):
        r=lookup[sid]
        records.append({"source_id":sid,"parent_source_id":r["parent_source_id"],"dataset":r["dataset"],"x":float(xy[0]),"y":float(xy[1]),
                        "labels":json.dumps(r["labels"]),
                        "primary_class_for_sampling":r["primary_class"]})
    pd.DataFrame(records).to_csv(out/"tsne_coordinates.csv",index=False)
    write_json(out/"tsne_protocol.json",{"rows":len(records),"group_sizes":{g:len(v) for g,v in plan["tsne"].items()},"seed":c["seed"],
               "pca_fit":"Original Train sample only","pca_components":pca.n_components_,"explained_variance":float(pca.explained_variance_ratio_.sum()),
               "tsne":c["tsne"],"kl_divergence":float(estimator.kl_divergence_),"feature_signature":signature,
               "multilabel_display":"Four target gesture classes; all target boxes retained; no_gesture is background metadata"})
    print("One shared Inception -> PCA -> t-SNE projection complete",flush=True)


def hand_characteristics(image, boxes, config):
    """The same oriented native-pixel floor/ceil crop rule for cache and refresh."""
    rois=[]
    for x,y,w,h in boxes:
        rectangle=(max(0,int(math.floor(x*image.width))),max(0,int(math.floor(y*image.height))),
                   min(image.width,int(math.ceil((x+w)*image.width))),min(image.height,int(math.ceil((y+h)*image.height))))
        if rectangle[2]>rectangle[0] and rectangle[3]>rectangle[1]:
            rois.append(visual_characteristics(image.crop(rectangle),config))
    keys=('brightness','contrast','saturation','dark_fraction','bright_fraction')
    return {'hand_'+key:float(np.mean([r[key] for r in rois])) if rois else None for key in keys}


def statistics_record_signature(row, config):
    body={'image':row['sha256'],'labels':row['labels'],'bboxes':row['bboxes'],
          'width':row['width'],'height':row['height'],'crop':'EXIF RGB native floor/ceil v1',
          'dark':config['dark_luminance_max'],'bright':config['bright_luminance_min']}
    return hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()


def partition_statistics_cache(rows, saved, config):
    """Discard stale entries before appending replacements, including legacy caches."""
    lookup={r['source_id']:r for r in saved}
    if len(lookup)!=len(saved):raise ValueError('Duplicate statistics IDs')
    if not set(lookup)<={r['source_id'] for r in rows}:raise ValueError('Unexpected statistics IDs')
    kept=[];pending=[]
    for row in rows:
        record=lookup.get(row['source_id'])
        if record and record.get('annotation_signature')==statistics_record_signature(row,config):kept.append(record)
        else:pending.append(row)
    return kept,pending


def replace_manual_csv(path, replacements, key=('source_id',)):
    """Replace only Manual lines; preserve Original/Synthetic CSV bytes verbatim."""
    path=Path(path);lines=path.read_text().splitlines(keepends=True)
    fields=next(csv.reader([lines[0]]))
    lookup={tuple(str(r[k]) for k in key):r for r in replacements};seen=set();output=[lines[0]]
    for line in lines[1:]:
        old=dict(zip(fields,next(csv.reader([line]))))
        if old.get('source')=='manual' or old.get('dataset')=='Manual':
            identity=tuple(old[k] for k in key);seen.add(identity)
            stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n',extrasaction='ignore')
            writer.writerow(lookup[identity]);output.append(stream.getvalue())
        else:output.append(line)
    if seen!=set(lookup):raise ValueError('Manual CSV inventory differs')
    path.write_text(''.join(output))


def refresh_manual_statistics(manual, snapshot):
    """Only Manual geometry/hand ROIs; no models, full-frame features, FID or t-SNE."""
    from copy import deepcopy
    from scripts.common import write_jsonl
    out=ROOT/'.local/hagrid_synthetic_quality';config=load_config()
    ledger=out/'image_statistics.jsonl';saved=read_jsonl(ledger);by_id={r['source_id']:r for r in saved}
    for row in manual:
        record=by_id[row['source_id']]
        signature=statistics_record_signature(row,config)
        if record.get('annotation_signature')!=signature:
            with Image.open(ROOT/row['path']) as image:
                record.update(hand_characteristics(ImageOps.exif_transpose(image).convert('RGB'),row['bboxes'],config))
        record.update(annotation_signature=signature,bbox_reference=row['annotation_rule'])
    write_jsonl(ledger,saved)
    boxes=bbox_records([dict(r,dataset='Manual') for r in manual])
    replace_manual_csv(out/'bbox_metrics.csv',boxes.to_dict('records'),key=('source_id','box_index'))
    summary_path=out/'statistics_summary.json';summaries=read(summary_path)
    summary=summaries['Manual']
    summary['bbox']={k:describe(boxes[k]) for k in summary['bbox']}
    for key in summary['visual']:
        if key.startswith('hand_'):summary['visual'][key]=describe(by_id[r['source_id']][key] for r in manual)
    write_json(summary_path,summaries)
    public_path=ROOT/'results/hagrid/synthetic_quality/image_quality.json'
    public=read(public_path);public['Manual']=deepcopy(summary);write_json(public_path,public)
    before=read(Path(snapshot)/'.local/hagrid_synthetic_quality/statistics_summary.json')['Manual']
    write_json(ROOT/'data/annotations/hagrid/manual_descriptive_final.json',{
        'scope':'Manual only: mean of 200 paired boxes; three technical additions retained; full-frame pixels, Original/Synthetic, FID and t-SNE unchanged',
        'recomputed_roi_images':[r['source_id'] for r in manual],'before':before,'after':summary})
    # Pixel protocol remains frozen; per-record signatures track annotation changes.
    protocol_path=out/'statistics_protocol.json';protocol=read(protocol_path)
    protocol['annotation_cache']='Per-record annotation_signature: image SHA256, labels, bbox coordinates, dimensions and crop thresholds'
    write_json(protocol_path,protocol)


def statistics_job(payload):
    row,parent,c,ac=payload
    path=ROOT/row["path"]; before=file_state(path)
    errors=[]
    if row["dataset"] in ("Geometric","Photometric"):
        errors,_=augmentation.validate_record(row,parent,ac,replay=False)
    elif sha256_file(path)!=row["sha256"]: errors.append("input_sha256_changed")
    with Image.open(path) as opened:
        image=ImageOps.exif_transpose(opened).convert("RGB")
        values=visual_characteristics(image,c)
        if image.size!=(row["width"],row["height"]): errors.append("dimensions_changed")
        values.update(hand_characteristics(image,row['bboxes'],c))
        pixels=row.get("pixel_sha256") if row["dataset"]!="Manual" else None
        pixels=pixels or augmentation.pixel_hash(image)
    after=file_state(path)
    if before!=after: errors.append("input_changed_during_read")
    return {"source_id":row["source_id"],"parent_source_id":row["parent_source_id"],"dataset":row["dataset"],
            "sha256":row["sha256"],"pixel_sha256":pixels,"width":row["width"],"height":row["height"],
            "objects":len(row["labels"]),"validation_errors":errors,"verified_file_state":after,
            "annotation_signature":statistics_record_signature(row,c),**values}

def statistics(c,rows,out):
    out=new_run_directory(out);out.mkdir(parents=True,exist_ok=True)
    ac=augmentation.load_config(); lookup={r["source_id"]:r for r in rows}
    ledger=out/"image_statistics.jsonl"
    signature=hashlib.sha256(json.dumps({"inputs":[(r["source_id"],r["sha256"]) for r in rows],"metrics":"Pillow L and HSV native resolution v1; oriented RGB",
                                        "dark":c["dark_luminance_max"],"bright":c["bright_luminance_min"]},sort_keys=True).encode()).hexdigest()
    protocol_path=out/"statistics_protocol.json"
    versions={p:importlib.metadata.version(p) for p in ("Pillow","numpy")}
    if protocol_path.exists() and json.loads(protocol_path.read_text())["signature"]!=signature:
        raise ValueError("Statistics cache changed: use new output directory")
    if protocol_path.exists() and json.loads(protocol_path.read_text()).get("versions",versions)!=versions:
        raise ValueError("Statistics library versions changed")
    write_json(protocol_path,{"signature":signature,"brightness":"Mean Pillow 8-bit L /255 (quantized Rec.601)",
                             "workers_last_run":c["statistics_workers"],
                             "annotation_cache":"Per-record annotation_signature: image SHA256, labels, bbox coordinates, dimensions and crop thresholds",
                             "versions":versions,
                             "contrast":"Population SD of Pillow L /255","saturation":"Mean Pillow HSV S /255",
                             "dark":f"L <= {c['dark_luminance_max']}","bright":f"L >= {c['bright_luminance_min']}",
                             "resolution":"Native oriented image; no subsampling","hands":"Each normalized bbox cropped by floor/ceil; equal mean over hands per image; overlap not removed",
                             "validation":"augment_hagrid.validate_record(replay=False) on all synthetic images; original/manual SHA256 verified"})
    saved=augmentation.read_jsonl(ledger,recover_tail=True)
    saved,pending=partition_statistics_cache(rows,saved,c)
    existing={r['source_id'] for r in saved}
    verified=verify_image_hashes([r for r in rows if r["source_id"] in existing],out/"image_hash_cache.json")
    print(f"Statistics cache: {len(existing)}/{len(rows)}; pending {len(pending)}",flush=True)
    if pending:
        from scripts.common import write_jsonl
        write_jsonl(ledger,saved)
        started=time.perf_counter()
        payloads=((r,lookup[r["parent_source_id"]],c,ac) for r in pending)
        with ledger.open("a",encoding="utf-8") as stream,ProcessPoolExecutor(max_workers=c["statistics_workers"]) as pool:
            for i,record in enumerate(pool.map(statistics_job,payloads,chunksize=8),1):
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                if i%250==0 or i==len(pending):
                    stream.flush(); print(f"Image statistics: {len(existing)+i}/{len(rows)}; {time.perf_counter()-started:.1f} s",flush=True)
        saved=augmentation.read_jsonl(ledger)
    values=pd.DataFrame(saved).set_index("source_id")
    if set(values.index)!=set(lookup): raise ValueError("Incomplete statistics")
    for record in saved:
        row=lookup[record["source_id"]]
        if not record["validation_errors"] and record.get("verified_file_state")==file_state(ROOT/row["path"]):
            verified[row["path"]]={"sha256":row["sha256"],"file_state":record["verified_file_state"]}
    write_json(out/"image_hash_cache.json",verified)
    boxes=bbox_records(rows); boxes.to_csv(out/"bbox_metrics.csv",index=False)
    classes=sorted({label for r in rows for label in r["labels"]})
    counts={g:Counter(label for r in part for label in r["labels"]) for g,part in cohorts(rows).items()}
    base=np.array([counts["Original Train"][label] for label in classes],dtype=float); base/=base.sum()
    summaries={}; class_rows=[]
    metric_names=("brightness","contrast","saturation","dark_fraction","bright_fraction",
                  "hand_brightness","hand_contrast","hand_saturation","hand_dark_fraction","hand_bright_fraction","width","height")
    reference_ids=[r["source_id"] for r in rows if r["dataset"] in ("Original Train","Manual")]
    reference_pixels=set(values.loc[reference_ids,"pixel_sha256"])
    for group,part in cohorts(rows).items():
        frame=values.loc[[r["source_id"] for r in part]]
        b=boxes.loc[boxes.dataset.isin(("Geometric","Photometric"))] if group=="Synthetic" else boxes.loc[boxes.dataset.eq(group)]
        proportions=np.array([counts[group][label] for label in classes],dtype=float); proportions/=proportions.sum()
        deviation=np.abs(proportions-base)*100
        summaries[group]={"images":len(part),"objects":sum(counts[group].values()),"objects_per_image":float(frame.objects.mean()),
                          "multi_object_fraction":float(frame.objects.gt(1).mean()),"multiclass_fraction":float(np.mean([len(set(r['labels']))>1 for r in part])),
                          "class_jsd_base2":js_divergence(base,proportions),"max_class_deviation_pp":float(deviation.max()),"mean_class_deviation_pp":float(deviation.mean()),
                          "bbox":{k:describe(b[k].dropna()) for k in ("area","width","height","aspect_ratio","center_x","center_y")},
                          "invalid_boxes":int(b.invalid.sum()),"outside_boxes":int(b.outside.sum()),"nonpositive_boxes":int(b.nonpositive.sum()),
                          "visual":{k:describe(frame[k].dropna()) for k in metric_names},
                          "file_duplicates":int(frame.sha256.duplicated().sum()),"pixel_duplicates":int(frame.pixel_sha256.duplicated().sum()),
                          "validation_errors":int(frame.validation_errors.map(bool).sum())}
        summaries[group]["pixel_matches_original_or_manual"]=int(frame.pixel_sha256.isin(reference_pixels).sum()) if group in ("Geometric","Photometric","Synthetic") else None
        summaries[group]["resolution_modes"]=[{"width":int(w),"height":int(h),"images":int(number)}
                                               for (w,h),number in frame.groupby(["width","height"]).size().nlargest(5).items()]
        image_presence=Counter(label for r in part for label in set(r["labels"]))
        for i,label in enumerate(classes):
            class_rows.append({"dataset":group,"label":label,"objects":counts[group][label],"object_share":float(proportions[i]),
                               "images_with_class":image_presence[label],"deviation_pp":float((proportions[i]-base[i])*100)})
    pair_rows=[]
    for r in rows:
        if r["dataset"] not in ("Geometric","Photometric"): continue
        a=values.loc[r["parent_source_id"]]; b=values.loc[r["source_id"]]
        record={"source_id":r["source_id"],"parent_source_id":r["parent_source_id"],"dataset":r["dataset"]}
        for key in metric_names[:10]: record[f"delta_{key}"]=float(b[key]-a[key])
        original=np.asarray(lookup[r["parent_source_id"]]["bboxes"]); changed=np.asarray(r["bboxes"])
        record["mean_area_ratio"]=float(np.mean(changed[:,2]*changed[:,3]/(original[:,2]*original[:,3])))
        record["mean_center_shift"]=float(np.linalg.norm((changed[:,:2]+changed[:,2:]/2)-(original[:,:2]+original[:,2:]/2),axis=1).mean())
        record["boxes_exactly_equal"]=r["bboxes"]==lookup[r["parent_source_id"]]["bboxes"]
        pair_rows.append(record)
    pairs=pd.DataFrame(pair_rows); pairs.to_csv(out/"paired_visual_metrics.csv",index=False)
    paired={}
    for group in ("Geometric","Photometric","Synthetic"):
        part=pairs if group=="Synthetic" else pairs.loc[pairs.dataset.eq(group)]
        paired[group]={k:describe(part[k]) for k in part.select_dtypes(include="number").columns}
        paired[group]["mean_absolute_changes"]={key:float(part[f"delta_{key}"].abs().mean()) for key in metric_names[:10]}
        paired[group]["hand_clipping_increase_fraction"]={key:float(part[f"delta_{key}"].gt(1e-12).mean()) for key in ("hand_dark_fraction","hand_bright_fraction")}
        paired[group]["pairs"]=len(part); paired[group]["boxes_exactly_equal"]=int(part.boxes_exactly_equal.sum())
    common=pairs.pivot(index="parent_source_id",columns="dataset",values=[f"delta_{k}" for k in metric_names[:10]]).dropna()
    common_summary={"parents":len(common),"contrast":"Geometric delta minus Photometric delta for same parent"}
    for key in metric_names[:10]: common_summary[key]=describe(common[f"delta_{key}"]["Geometric"]-common[f"delta_{key}"]["Photometric"])
    common_summary["mean_absolute_changes"]={key:{g:float(common[f"delta_{key}"][g].abs().mean()) for g in ("Geometric","Photometric")} for key in metric_names[:10]}
    for key in ("mean_area_ratio","mean_center_shift"):
        aligned=pairs.pivot(index="parent_source_id",columns="dataset",values=key).dropna()
        common_summary[key]={"Geometric":describe(aligned.Geometric),"Photometric":describe(aligned.Photometric),
                             "difference":describe(aligned.Geometric-aligned.Photometric)}
    write_json(out/"paired_visual_summary.json",paired); write_json(out/"common_parent_visual_comparison.json",common_summary)
    pd.DataFrame(class_rows).to_csv(out/"class_distribution.csv",index=False)
    write_json(out/"statistics_summary.json",summaries)
    errors=[{"source_id":r["source_id"],"errors":r["validation_errors"]} for r in saved if r["validation_errors"]]
    write_json(out/"validation_errors.json",errors)
    print(f"Statistics complete: {len(values)} images, {len(boxes)} boxes, {len(errors)} validation errors",flush=True)

def characteristics(rows, config=None):
    c=config or load_config();ac=augmentation.load_config();lookup={r['source_id']:r for r in rows}
    records=[statistics_job((r,lookup[r['parent_source_id']],c,ac)) for r in rows]
    return pd.DataFrame(records),bbox_records(rows)


def recompute(output, rows=None, config=None, plan=None, compute_fid=True, projection=True, compute_statistics=True):
    """Explicit Inception/FID/PCA/t-SNE run, with the frozen preprocessing and sampling."""
    out=new_run_directory(output);out.mkdir(parents=True,exist_ok=True)
    c=dict(config or load_config());rows=load_benchmark() if rows is None else rows
    plan=make_plan(rows,c) if plan is None else plan
    plan_path=out/'sampling_plan.json'
    if plan_path.exists() and read(plan_path)!=plan:raise ValueError('Changed sampling plan; choose a new output')
    write_json(plan_path,plan)
    if compute_statistics:statistics(c,rows,out)
    features(c,rows,out)
    if compute_fid:fid(c,rows,out)
    if projection:tsne(c,rows,out)
    return out

GROUPS = ("Original Train", "Geometric", "Photometric", "Synthetic", "Manual")
