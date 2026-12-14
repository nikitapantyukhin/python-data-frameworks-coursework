"""Лексические показатели и настоящая PPL; по умолчанию читаются готовые оценки."""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import hashlib, importlib.metadata, json, math, re, time, unicodedata
import numpy as np
import pandas as pd
from scripts.common import ROOT, read, write_json, write_jsonl, read_jsonl, new_run_directory
from scripts.fastfood.prepare import stable_hash
from scripts.fastfood.augment import dedup_key
def analysis_text(text):
    """Только представление для метрик: Unicode и буквальные переносы строк."""
    return unicodedata.normalize("NFKC",text).replace("\\n","\n").replace("\\r","\r").strip()


def word_tokens(text):
    return re.findall(r"[^\W_]+(?:[-’'][^\W_]+)*",analysis_text(text).casefold().replace("ё","е"),re.UNICODE)


def mattr(tokens,window=100):
    if not tokens:
        return math.nan
    window = min(window,len(tokens))
    counter = Counter(tokens[:window])
    total,number = len(counter)/window,1
    for left,right in zip(tokens,tokens[window:]):
        counter[left] -= 1
        if counter[left]==0:
            del counter[left]
        counter[right] += 1
        total += len(counter)/window
        number += 1
    return total/number


def describe(values):
    values = np.asarray(list(values),dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {key:None for key in ("mean","median","std","q25","q75","min","max")} | {"n":0}
    return {"n":len(values),"mean":float(values.mean()),"median":float(np.median(values)),
            "std":float(values.std(ddof=1)) if len(values)>1 else 0.,
            "q25":float(np.quantile(values,.25)),"q75":float(np.quantile(values,.75)),
            "min":float(values.min()),"max":float(values.max())}


def lexical_statistics(frame,c):
    ordered = frame.sort_values("source_id").sample(frac=1,random_state=c["seed"])
    tokens = [t for text in ordered.text for t in word_tokens(text)]
    chars = frame.text.str.len()
    words = frame.text.map(lambda t:len(word_tokens(t)))
    return {"reviews":len(frame),"class_counts":{str(k):int(v) for k,v in frame.label.value_counts().sort_index().items()},
            "characters":describe(chars),"words":describe(words),"total_words":len(tokens),
            "unique_words":len(set(tokens)),"ttr":len(set(tokens))/max(len(tokens),1),
            "mattr":mattr(tokens,c["mattr_window"]),
            "exact_duplicates":int(frame.text.duplicated().sum()),
            "normalized_duplicates":int(frame.text.map(dedup_key).duplicated().sum())},tokens


def aligned_change(source,target):
    a,b = word_tokens(source),word_tokens(target)
    matcher = SequenceMatcher(None,a,b,autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return {"source_words":len(a),"synthetic_words":len(b),"aligned_unchanged_words":matched,
            "changed_words_longer_alignment":max(len(a),len(b))-matched,
            "word_change_fraction":1-matched/max(len(a),len(b),1),
            "character_change_fraction":1-SequenceMatcher(None,source,target,autojunk=False).ratio()}


def cluster_bootstrap(frame,value,seed,resamples=2000,denominator=None,exponentiate=False):
    """Выбирать parent_source_id с возвращением, включая ВСЕ его производные."""
    columns = ["parent_source_id",value] + ([denominator] if denominator else [])
    work = frame[columns].dropna().copy()
    if work.empty:
        return {"estimate":None,"low":None,"high":None,"clusters":0}
    groups = work.groupby("parent_source_id",sort=True)
    numerators = groups[value].sum().to_numpy(float)
    denominators = groups[denominator].sum().to_numpy(float) if denominator else groups.size().to_numpy(float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0,len(numerators),size=(resamples,len(numerators)))
    estimates = numerators[indices].sum(axis=1)/denominators[indices].sum(axis=1)
    estimate = numerators.sum()/denominators.sum()
    if exponentiate:
        estimates,estimate = np.exp(estimates),float(np.exp(estimate))
    return {"estimate":float(estimate),"low":float(np.quantile(estimates,.025)),
            "high":float(np.quantile(estimates,.975)),"clusters":len(numerators),"resamples":resamples}


def token_windows(token_ids,bos_id,max_length,stride):
    if not token_ids:
        return []
    if not 1<=stride<max_length:
        raise ValueError("Нужно 1 <= stride < max_length")
    sequence = [bos_id]+list(token_ids)
    end = min(max_length,len(sequence))
    result = [(sequence[:end],[-100]+sequence[1:end])]
    previous_end = end
    while previous_end<len(sequence):
        end = min(previous_end+stride,len(sequence))
        start = max(0,end-max_length)
        labels = [-100 if start+i<previous_end else token for i,token in enumerate(sequence[start:end])]
        result.append((sequence[start:end],labels))
        previous_end = end
    return result


def batch_nll(model,windows,pad_id,device="cpu"):
    import torch
    import torch.nn.functional as functional
    longest = max(len(ids) for ids,_ in windows)
    ids = torch.full((len(windows),longest),pad_id,dtype=torch.long,device=device)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids,-100)
    for i,(tokens,targets) in enumerate(windows):
        ids[i,:len(tokens)] = torch.tensor(tokens,device=device)
        attention[i,:len(tokens)] = 1
        labels[i,:len(tokens)] = torch.tensor(targets,device=device)
    with torch.inference_mode():
        logits = model(input_ids=ids,attention_mask=attention,use_cache=False).logits[:,:-1,:]
        targets = labels[:,1:]
        losses = functional.cross_entropy(logits.reshape(-1,logits.shape[-1]).float(),targets.reshape(-1),ignore_index=-100,reduction="none").reshape(targets.shape)
        valid = (targets!=-100)&attention[:,1:].bool()
        sums = (losses.double()*valid).sum(dim=1).cpu().tolist()
        counts = valid.sum(dim=1).cpu().tolist()
    return list(zip(sums,counts))


def perplexity_from_nll(nll_sum,token_count):
    if token_count<=0 or not math.isfinite(nll_sum) or nll_sum<0:
        return None
    try:
        return math.exp(nll_sum/token_count)
    except OverflowError:
        return None


def corpus_perplexity(frame):
    valid = frame.loc[frame.status.eq("ok") & frame.token_count.gt(0) & np.isfinite(frame.nll_sum) & frame.nll_sum.ge(0)]
    nll = float(valid.nll_sum.sum())
    count = int(valid.token_count.sum())
    return {"successful":len(valid),"errors":len(frame)-len(valid),"nll_sum":nll,
            "predicted_tokens":count,"corpus_ppl":perplexity_from_nll(nll,count),
            "review_ppl":describe(valid.ppl)}

def saved_perplexity():
    return pd.DataFrame([{ 'group':k,'n':v['successful'],'corpus_ppl':v['corpus_ppl'],
        'ci95_low':v['corpus_ppl_ci']['low'],'ci95_high':v['corpus_ppl_ci']['high']}
        for k,v in read(ROOT/'results/fastfood/synthetic_quality/perplexity.json').items()])

def perplexity_from_saved_nll():
    frame=pd.read_csv(ROOT/'results/fastfood/synthetic_quality/text_quality.csv')
    values=frame.groupby('dataset').apply(lambda part:np.exp(part.nll_sum.sum()/part.token_count.sum()),include_groups=False)
    synthetic=frame[frame.dataset.isin(['Synonym','LLM'])]
    values.loc['Synthetic']=np.exp(synthetic.nll_sum.sum()/synthetic.token_count.sum())
    return values

def score_texts(texts, model, tokenizer, window=1024, stride=512, bos_id=1, pad_id=0):
    # Explicit model argument prevents an accidental download or expensive inference.
    result=[]
    for text in texts:
        tokens=tokenizer.encode(analysis_text(text),add_special_tokens=False)
        if not tokens:
            raise ValueError('Непустой текст должен содержать предсказываемые токены')
        windows=list(token_windows(tokens,bos_id,window,stride))
        values=batch_nll(model,windows,pad_id)
        result.append(perplexity_from_nll(sum(v[0] for v in values),sum(v[1] for v in values)))
    return result

def load_config():
    return read(ROOT/'configs/fastfood_quality.json')

def vectorize(frame,c):
    from sklearn.feature_extraction.text import TfidfVectorizer
    train = frame.dataset.eq("Original Train").to_numpy()
    parameters = dict(c["word_tfidf"]); parameters["ngram_range"] = tuple(parameters["ngram_range"])
    word = TfidfVectorizer(tokenizer=word_tokens,token_pattern=None,lowercase=False,**parameters)
    word.fit(frame.loc[train,"text"])
    words = word.transform(frame.text)
    parameters = dict(c["char_tfidf"]); parameters["ngram_range"] = tuple(parameters["ngram_range"])
    char = TfidfVectorizer(analyzer="char_wb",preprocessor=lambda s:analysis_text(s).casefold().replace("ё","е"),**parameters)
    char.fit(frame.loc[train,"text"])
    chars = char.transform(frame.text)
    return word,char,words,chars

def pair_metrics(frame,word,char,words,chars):
    positions = {sid:i for i,sid in enumerate(frame.source_id)}
    rows = []
    vocabulary = {term for term in word.vocabulary_ if " " not in term}
    for i,r in frame.iterrows():
        if r.dataset not in ("Synonym","LLM"):
            continue
        j = positions[r.parent_source_id]
        parent = frame.iloc[j]
        record = {"source_id":r.source_id,"parent_source_id":r.parent_source_id,"dataset":r.dataset,"label":int(r.label),
                  "word_cosine":float(words[i].multiply(words[j]).sum()),
                  "char_cosine":float(chars[i].multiply(chars[j]).sum()),
                  "source_characters":len(parent.text),"synthetic_characters":len(r.text),
                  "character_delta":len(r.text)-len(parent.text)}
        record.update(aligned_change(parent.text,r.text))
        tokens = word_tokens(r.text)
        record["word_oov_fraction"] = sum(t not in vocabulary for t in tokens)/max(len(tokens),1)
        record["zero_word_vector"] = bool(words[i].nnz==0 or words[j].nnz==0)
        record["zero_char_vector"] = bool(chars[i].nnz==0 or chars[j].nnz==0)
        rows.append(record)
    return pd.DataFrame(rows)

from scripts.fastfood.augment import DATA, OUTPUT as SYNTHETIC, load_inputs, all_rows, read_jsonl
METHOD_GROUP={'synonym_replacement':'Synonym','llm_paraphrasing':'LLM'}

def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_benchmark(data=DATA,synthetic=SYNTHETIC):
    original,manual = load_inputs(data)
    train = original.loc[original.split.eq("train")].copy()
    rows = all_rows(synthetic)
    parents = train.set_index("source_id").to_dict("index")
    if train.source_id.duplicated().any():
        raise ValueError("Повторные train ID")
    records = []
    for group,frame in (("Original Train",train),("Manual",manual)):
        for r in frame.to_dict("records"):
            records.append({"source_id":r["source_id"],"parent_source_id":r["source_id"],
                            "text":r["text"],"label":int(r["label"]),"dataset":group})
    for r in rows:
        parent = parents.get(r["parent_source_id"])
        if parent is None or r["label"] != parent["label"] or r["group_id"] != parent["group_id"] or r["split"] != "train" or r["is_synthetic"] is not True:
            raise ValueError(f"Неверная связь с Original Train: {r['source_id']}")
        records.append({k:r[k] for k in ("source_id","parent_source_id","text","label")} | {"dataset":METHOD_GROUP[r["augmentation_method"]]})
    result = pd.DataFrame(records)
    if result.source_id.duplicated().any() or result.text.map(analysis_text).eq("").any():
        raise ValueError("Пустые отзывы или повторные ID")
    result["text_sha256"] = result.text.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
    return result


def cohort_frames(frame):
    result = {group:frame.loc[frame.dataset.eq(group)].copy() for group in GROUPS[:-1]}
    result["Synthetic"] = frame.loc[frame.dataset.isin(("Synonym","LLM"))].copy()
    original = result["Original Train"]
    for group in ("Synonym","LLM"):
        ids = set(result[group].parent_source_id)
        result[f"Parents {group} unique"] = original.loc[original.source_id.isin(ids)].copy()
    return result


def metrics(c,frame,out):
    out=new_run_directory(out);out.mkdir(parents=True,exist_ok=True)
    word,char,words,chars = vectorize(frame,c)
    pairs = pair_metrics(frame,word,char,words,chars)
    pairs.to_csv(out/"pair_metrics.csv",index=False)
    stats,tokens = {},{}
    for group,part in cohort_frames(frame).items():
        stats[group],tokens[group] = lexical_statistics(part,c)
    budget = min(c["equal_tokens"],min(map(len,tokens.values())))
    for group,stream in tokens.items():
        rng = np.random.default_rng(c["seed"])
        stream = np.asarray(stream,dtype=object)
        samples = [len(set(stream[rng.choice(len(stream),budget,replace=False)])) for _ in range(c["vocabulary_resamples"])]
        stats[group]["equal_token_budget"] = budget
        stats[group]["equal_token_vocabulary"] = describe(samples)
    summary = {}
    for group in ("Synonym","LLM","Synthetic"):
        part = pairs if group=="Synthetic" else pairs.loc[pairs.dataset.eq(group)]
        summary[group] = {"all":{key:describe(part[key]) for key in ("word_cosine","char_cosine","word_change_fraction","character_delta")},
                          "by_label":{str(label):{key:describe(p[key]) for key in ("word_cosine","char_cosine")} for label,p in part.groupby("label")},
                          "bootstrap":{key:cluster_bootstrap(part,key,c["seed"],c["bootstrap_resamples"]) for key in ("word_cosine","char_cosine","word_change_fraction","character_delta")},
                          "word_oov_fraction":describe(part.word_oov_fraction),"zero_word_vectors":int(part.zero_word_vector.sum())}
    write_json(out/"lexical_summary.json",stats)
    write_json(out/"similarity_summary.json",summary)
    write_json(out/"vectorizer_protocol.json",{"fit_on":"Original Train only","word_features":len(word.vocabulary_),"char_features":len(char.vocabulary_),
               "word_config":c["word_tfidf"],"char_config":c["char_tfidf"],"stop_words":None,"tokenizer":"word_tokens: Unicode alphanumerics, casefold, е/ё equivalent"})
    print("TF-IDF, парные изменения, лексическая статистика и bootstrap рассчитаны",flush=True)


def perplexity(c,frame,out):
    out=new_run_directory(out);out.mkdir(parents=True,exist_ok=True)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download
    torch.set_num_threads(c["torch_threads"])
    torch.manual_seed(c["seed"])
    signature = {k:c[k] for k in ("model_id","model_revision","max_length","stride")}
    signature.update(protocol="bos-all-text-tokens-no-eos-v1",preprocessing="analysis_text",dtype="float32")
    cache_key = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    cached = {r["source_id"]:r for r in read_jsonl(out/"perplexity_scores.jsonl")
              if r.get("cache_key")==cache_key and r.get("status")=="ok"}
    cached = {sid:r for sid,r in cached.items() if sid in set(frame.source_id) and r["text_sha256"]==frame.set_index("source_id").loc[sid,"text_sha256"]}
    if len(cached)==len(frame):
        print(f"Перплексия: использованы {len(cached)} сохранённых результатов",flush=True)
        return
    started = time.perf_counter()
    snapshot = snapshot_download(c["model_id"],revision=c["model_revision"],cache_dir=str(ROOT/c["model_cache"]),
                                 allow_patterns=["*.json","merges.txt","pytorch_model.bin","README.md"],token=False,
                                 local_files_only=c.get("local_files_only",True))
    tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,
                                               dtype=torch.float32,attn_implementation="sdpa").to("cpu").eval()
    if c["max_length"]>model.config.max_position_embeddings:
        raise ValueError("Окно превышает контекст модели")
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if bos is None or pad is None:
        raise ValueError("Нет токена начала/паддинга")
    protocol = dict(signature,cache_key=cache_key,device="cpu",model_parameters=sum(p.numel() for p in model.parameters()),
                    model_license=c["model_license"],model_source=f"https://huggingface.co/{c['model_id']}",
                    tokenizer_class=type(tokenizer).__name__,vocabulary_size=len(tokenizer),bos_token_id=bos,pad_token_id=pad,
                    context_positions=model.config.max_position_embeddings,padding="right, attention_mask=0, labels=-100",
                    predicted_tokens="Every text BPE token exactly once, including first conditioned on BOS; no EOS target",
                    versions={p:importlib.metadata.version(p) for p in ("torch","transformers","tokenizers","huggingface-hub")},
                    model_files_sha256={p.name:digest_file(p) for p in Path(snapshot).iterdir() if p.is_file()})
    write_json(out/"perplexity_protocol.json",protocol)
    pending = frame.loc[~frame.source_id.isin(cached)].to_dict("records")
    jobs,expected,accumulated,finished = [],{},{},{}
    for row in pending:
        sid = row["source_id"]
        try:
            tokens = tokenizer.encode(analysis_text(row["text"]),add_special_tokens=False)
            windows = token_windows(tokens,bos,c["max_length"],c["stride"])
            if not windows:
                raise ValueError("empty_text")
            expected[sid] = len(windows)
            accumulated[sid] = [0.,0,0,len(tokens)]
            jobs.extend((sid,window) for window in windows)
        except Exception as error:
            finished[sid] = dict(source_id=sid,text_sha256=row["text_sha256"],cache_key=cache_key,status="error",error=str(error))
    jobs.sort(key=lambda item:(len(item[1][0]),item[0]))
    hashes = frame.set_index("source_id").text_sha256.to_dict()
    cursor,batches = 0,0
    while cursor<len(jobs):
        end = cursor+1
        while end<len(jobs) and end-cursor<c["batch_size"] and max(len(jobs[end][1][0]),len(jobs[cursor][1][0]))*(end-cursor+1)<=c["max_batch_tokens"]:
            end += 1
        batch = jobs[cursor:end]
        try:
            values = batch_nll(model,[window for _,window in batch],pad)
        except Exception as error:
            # Сбой одной партии не превращается в выдуманную метрику.
            values = []
            for sid,window in batch:
                try:
                    values.append(batch_nll(model,[window],pad)[0])
                except Exception as item_error:
                    finished[sid] = dict(source_id=sid,text_sha256=hashes[sid],cache_key=cache_key,status="error",error=str(item_error))
                    values.append((math.nan,0))
        for (sid,_),(nll,count) in zip(batch,values):
            if sid in finished:
                continue
            sums = accumulated[sid]
            sums[0] += nll; sums[1] += count; sums[2] += 1
            if sums[2]==expected[sid]:
                if sums[1]!=sums[3]:
                    raise ValueError(f"Потеря/повтор токенов: {sid}: {sums}")
                value = perplexity_from_nll(sums[0],sums[1])
                finished[sid] = dict(source_id=sid,text_sha256=hashes[sid],cache_key=cache_key,
                                     status="ok" if value is not None else "error",
                                     nll_sum=sums[0],token_count=sums[1],windows=sums[2],ppl=value)
                if value is None:
                    finished[sid]["error"] = "nonfinite_or_invalid_perplexity"
        cursor=end; batches+=1
        if batches%5==0 or cursor==len(jobs):
            merged = dict(cached,**finished)
            write_jsonl(out/"perplexity_scores.jsonl",[merged[sid] for sid in sorted(merged)])
            print(f"Перплексия: {len(merged)}/{len(frame)} текстов; окон {cursor}/{len(jobs)}; {time.perf_counter()-started:.1f} с",flush=True)
    merged = dict(cached,**finished)
    write_jsonl(out/"perplexity_scores.jsonl",[merged[sid] for sid in sorted(merged)])
    protocol["last_run_seconds"] = time.perf_counter()-started
    write_json(out/"perplexity_protocol.json",protocol)


def tsne(c,frame,out):
    out=new_run_directory(out);out.mkdir(parents=True,exist_ok=True)
    from sklearn.decomposition import TruncatedSVD
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import normalize
    _,_,words,_ = vectorize(frame,c)
    train = frame.dataset.eq("Original Train").to_numpy()
    components = min(c["svd_components"],words.shape[1]-1,int(train.sum())-1)
    svd = TruncatedSVD(n_components=components,random_state=c["seed"])
    svd.fit(words[train])
    reduced = normalize(svd.transform(words))
    embedding = TSNE(n_components=2,random_state=c["seed"],n_jobs=2,**c["tsne"])
    coordinates = embedding.fit_transform(reduced)
    result = frame[["source_id","dataset","label"]].copy()
    result[["x","y"]] = coordinates
    result.to_csv(out/"tsne_coordinates.csv",index=False)
    write_json(out/"tsne_protocol.json",{"rows":len(result),"svd_fit_on":"Original Train only","svd_components":components,
               "svd_explained_variance_ratio":float(svd.explained_variance_ratio_.sum()),"seed":c["seed"],
               "tsne":c["tsne"],"sklearn_version":importlib.metadata.version("scikit-learn"),"kl_divergence":float(embedding.kl_divergence_)})
    print(f"Единая t-SNE для {len(result)} записей рассчитана",flush=True)


def summarize_perplexity(c,frame,pairs,out):
    out=new_run_directory(out)
    scores = pd.DataFrame(read_jsonl(out/"perplexity_scores.jsonl"))
    if scores.source_id.duplicated().any() or set(scores.source_id)!=set(frame.source_id):
        raise ValueError("Не все отзывы имеют единственный результат перплексии")
    merged = frame.merge(scores,on=["source_id","text_sha256"],validate="one_to_one")
    if len(merged)!=len(frame):
        raise ValueError("Хеши текстов и результатов не совпадают")
    summary = {}
    for group,part in cohort_frames(merged).items():
        summary[group] = corpus_perplexity(part)
        valid = part.loc[part.status.eq("ok")]
        summary[group]["corpus_ppl_ci"] = cluster_bootstrap(valid,"nll_sum",c["seed"],c["bootstrap_resamples"],"token_count",True)
    lookup = merged.set_index("source_id")
    result = pairs.copy()
    for column in ("ppl","nll_sum","token_count","status"):
        result[column] = result.source_id.map(lookup[column])
        result[f"parent_{column}"] = result.parent_source_id.map(lookup[column])
    result["ppl_delta"] = result.ppl-result.parent_ppl
    result["ppl_ratio"] = result.ppl/result.parent_ppl
    result["log_ppl_ratio"] = np.log(result.ppl_ratio)
    paired = {}
    for group in ("Synonym","LLM","Synthetic"):
        part = result if group=="Synthetic" else result.loc[result.dataset.eq(group)]
        part = part.loc[part.status.eq("ok")&part.parent_status.eq("ok")]
        paired[group] = {"pairs":len(part),"ppl_delta":describe(part.ppl_delta),"ppl_ratio":describe(part.ppl_ratio),
                         "log_ppl_ratio":describe(part.log_ppl_ratio),"source_ppl":describe(part.parent_ppl),
                         "source_corpus_ppl_weighted_per_derivative":perplexity_from_nll(float(part.parent_nll_sum.sum()),int(part.parent_token_count.sum())),
                         "synthetic_corpus_ppl_same_pairs":perplexity_from_nll(float(part.nll_sum.sum()),int(part.token_count.sum())),
                         "fraction_lower_ppl":float(part.ppl.lt(part.parent_ppl).mean()),
                         "geometric_mean_ppl_ratio_ci":cluster_bootstrap(part,"log_ppl_ratio",c["seed"],c["bootstrap_resamples"],exponentiate=True),
                         "mean_ppl_delta_ci":cluster_bootstrap(part,"ppl_delta",c["seed"],c["bootstrap_resamples"])}
    # Дополнительное сравнение на общих родителях исключает разные составы источников.
    common = result.groupby(["parent_source_id","dataset"])[["word_cosine","char_cosine","log_ppl_ratio","word_change_fraction"]].mean().unstack("dataset").dropna()
    common_summary = {"common_parents":len(common),"contrast":"LLM minus Synonym, per-parent averages"}
    for metric in ("word_cosine","char_cosine","log_ppl_ratio","word_change_fraction"):
        differences = (common[metric]["LLM"]-common[metric]["Synonym"]).rename("difference").reset_index()
        common_summary[metric] = cluster_bootstrap(differences,"difference",c["seed"],c["bootstrap_resamples"])
    write_json(out/"perplexity_summary.json",summary)
    write_json(out/"paired_perplexity_summary.json",paired)
    write_json(out/"common_parent_comparison.json",common_summary)
    result.to_csv(out/"pair_metrics_with_perplexity.csv",index=False)
    features = merged.drop(columns="text").copy()
    features["characters"] = frame.text.str.len().to_numpy()
    features["words"] = frame.text.map(lambda s:len(word_tokens(s))).to_numpy()
    features.to_csv(out/"per_review_metrics.csv",index=False)
    return merged,result,summary,paired

def recompute(output, frame=None, config=None, compute_ppl=True, projection=True):
    """Explicit quality run; uses the original ruGPT3, TF-IDF/SVD and t-SNE protocol."""
    out=new_run_directory(output);out.mkdir(parents=True,exist_ok=True)
    c=dict(config or load_config());frame=load_benchmark() if frame is None else frame.copy()
    if 'text_sha256' not in frame:
        frame['text_sha256']=frame.text.map(lambda text:hashlib.sha256(text.encode()).hexdigest())
    metrics(c,frame,out)
    if compute_ppl:
        perplexity(c,frame,out)
        summarize_perplexity(c,frame,pd.read_csv(out/'pair_metrics.csv'),out)
    if projection:tsne(c,frame,out)
    return out

GROUPS = ("Original Train", "Manual", "Synonym", "LLM", "Synthetic")
