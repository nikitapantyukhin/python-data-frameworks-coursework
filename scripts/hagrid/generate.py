"""Archived SD 1.5 / ControlNet OpenPose pilot, separate from the final mixed corpus.

``python -m scripts.hagrid.generate check`` inspects the saved pilot without loading
models. Generation requires the isolated versions in VERSIONS; the current training
environment is different. See docs/datasets.md. Existing v2 inputs block new trials.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import time

from PIL import Image, ImageOps
from scripts.common import ROOT, CLASSES, SEED, read, read_jsonl, require, sha256, write_json, new_run_directory
from scripts.metrics import bbox_iou_xywh

DEFAULT_OUTPUT = ROOT / '.local/repeats/hagrid_diffusion_trial'
MODELS = {
    'base': {'id': 'stable-diffusion-v1-5/stable-diffusion-v1-5',
             'revision': '451f4fe16113bff5a5d2269ed5ad43b0592e9a14', 'license': 'CreativeML OpenRAIL-M'},
    'controlnet': {'id': 'lllyasviel/control_v11p_sd15_openpose',
                   'revision': '9ae9f970358db89e211b87c915f9535c6686d5ba', 'license': 'CreativeML OpenRAIL-M'},
    'pose': {'id': 'lllyasviel/Annotators', 'revision': '982e7edaec38759d914a963c48c4726685de7d96',
             'files': ['body_pose_model.pth', 'hand_pose_model.pth'],
             'license': 'OpenPose preprocessor: CMU noncommercial research only; Hub card: other'},
}
VERSIONS = {'torch': '2.6.0', 'torchvision': '0.21.0', 'diffusers': '0.35.2',
            'transformers': '4.46.3', 'accelerate': '1.10.1', 'controlnet-aux': '0.0.10',
            'huggingface-hub': '0.34.4'}
GESTURES = {
    'like': 'thumbs up, thumb pointing upward, other fingers curled',
    'dislike': 'thumbs down, thumb pointing downward, other fingers curled',
    'palm': 'open palm facing camera, five fingers extended apart',
    'fist': 'closed fist, fingers curled, thumb resting across the fingers',
}
PEOPLE = ['woman with short hair', 'man with curly hair', 'woman with dark skin',
          'man with light skin', 'older woman', 'older man']
CLOTHES = ['blue cotton shirt', 'red sweater', 'green jacket', 'white T-shirt',
           'dark hoodie', 'beige cardigan', 'striped shirt']
BACKGROUNDS = ['in a park', 'in a bright kitchen', 'by a brick wall', 'in a library',
               'in an office', 'in a garden', 'by a cafe', 'in a living room']
LIGHTS = ['soft daylight', 'warm evening light', 'diffuse studio light', 'overcast daylight', 'cool indoor light']
NEGATIVE = 'blurry, illustration, deformed hands, extra fingers, missing fingers, extra arms, cropped hand, watermark, text'


class PoseNotFound(ValueError):
    """An unusable source condition is recorded separately from generated images."""


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def trial_directory(path):
    path = new_run_directory(path)
    parent = (ROOT / '.local/repeats').resolve()
    require(path != parent and path.is_relative_to(parent), 'Use a separate directory under .local/repeats/')
    return path


def artifact_path(folder, relative):
    path = (Path(folder) / relative).resolve()
    require(path.is_relative_to(Path(folder).resolve()), 'Artifact path escapes trial directory')
    return path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    write_json(temporary, value)
    temporary.replace(path)


def atomic_image(path, image):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    image.save(temporary, format='PNG')
    temporary.replace(path)


def prompt_for(label, index, seed):
    offset = int(fingerprint([seed, label])[:8], 16)
    return (f'photorealistic photo of an adult {PEOPLE[(index + offset) % len(PEOPLE)]}, '
            f'{CLOTHES[(index + offset) % len(CLOTHES)]}, '
            f'{BACKGROUNDS[(index + offset) % len(BACKGROUNDS)]}, '
            f'{LIGHTS[(index + offset) % len(LIGHTS)]}, {GESTURES[label]}, hand fully visible')


def select_sources(rows, per_class, seed):
    require(per_class > 0, 'per-class must be positive')
    ids = [r['source_id'] for r in rows]
    require(len(ids) == len(set(ids)), 'Duplicate catalog IDs')
    groups = {}
    for label in CLASSES:
        eligible = [r for r in rows if r['source'] == 'original' and r['split'] == 'train'
                    and r['label'] == label and r['labels'] == [label] and len(r['bboxes']) == 1]
        require(len(eligible) >= per_class, 'Not enough Original Train sources: ' + label)
        groups[label] = sorted(eligible, key=lambda r: fingerprint([seed, r['source_id']]))[:per_class]
    # Prefix of four always contains one source of every class.
    return [groups[label][i] for i in range(per_class) for label in CLASSES]


def prepare(output=DEFAULT_OUTPUT, per_class=20, seed=SEED, size=512, steps=25,
            guidance=7.5, control_scale=1., precision='fp16', offload='sequential'):
    require(not (ROOT/'.local/repeats/hagrid_v2/plan.json').exists(),
            'Legacy SD1.5 trial is frozen after HaGRID v2; use the versioned SDXL source plans')
    output = trial_directory(output)
    require(size in (384, 512) and steps > 0 and math.isfinite(guidance) and guidance > 1,
            'Use size 384/512, positive steps and finite guidance > 1')
    require(math.isfinite(control_scale) and control_scale > 0, 'Invalid ControlNet scale')
    require(precision in ('fp16', 'fp32') and offload in ('sequential', 'model'), 'Invalid memory configuration')
    catalog = ROOT / 'data/processed/experiments/hagrid/catalog.jsonl'
    selected = select_sources(read_jsonl(catalog), per_class, seed)
    config = {'seed': seed, 'size': size, 'steps': steps, 'guidance_scale': guidance,
              'controlnet_conditioning_scale': control_scale, 'precision': precision, 'offload': offload,
              'scheduler': 'DDIMScheduler', 'eta': 0., 'batch_size': 1, 'min_hand_points': 12}
    jobs = []
    for number, row in enumerate(selected):
        source = (ROOT / row['path']).resolve()
        require(source.is_relative_to((ROOT / 'data/raw/hagrid').resolve()), 'Source is not an Original HaGRID photograph')
        require(sha256(source) == row['sha256'], 'Source photograph changed: ' + row['source_id'])
        x, y, w, h = row['bboxes'][0]
        require(all(math.isfinite(v) for v in (x, y, w, h)) and x >= 0 and y >= 0 and w > 0 and h > 0
                and x + w <= 1 + 1e-8 and y + h <= 1 + 1e-8, 'Invalid source BBox')
        with Image.open(source) as image:
            oriented = ImageOps.exif_transpose(image)
            require(oriented.size == (row['width'], row['height']), 'Source EXIF coordinate mismatch')
        label = row['label']; prompt = prompt_for(label, number // 4, seed)
        sample_seed = int(fingerprint([seed, row['source_id']])[:8], 16)
        sample_id = 'hagrid_diffusion:' + fingerprint([row['source_id'], prompt, config, MODELS])[:20]
        stem = sample_id.split(':')[1]
        jobs.append({'source_id': sample_id, 'parent_source_id': row['source_id'], 'requested_label': label,
            'source': 'generative_trial', 'split': 'train', 'parent_split': 'train',
            'group_id': row['group_id'], 'cv_group_id': row['cv_group_id'], 'user_id': row.get('user_id'),
            'original_path': row['path'], 'source_image': f'sources/{stem}{source.suffix.lower()}',
            'source_sha256': row['sha256'], 'source_bbox_xywh': row['bboxes'][0],
            'source_size': [row['width'], row['height']], 'seed': sample_seed,
            'prompt': prompt, 'negative_prompt': NEGATIVE,
            'pose_image': f'poses/{stem}.png', 'pose_metadata': f'poses/{stem}.json',
            'image': f'images/{stem}.png', 'receipt': f'records/{stem}.json'})
    code = ['scripts/hagrid/generate.py', 'scripts/common.py', 'scripts/metrics.py']
    plan = {'schema_version': 1, 'purpose': 'unreviewed diffusion pilot; never a training dataset',
            'models': MODELS, 'config': config, 'per_class': per_class, 'environment_versions': dict(VERSIONS),
            'source_catalog_sha256': sha256(catalog), 'code_sha256': {p: sha256(ROOT / p) for p in code},
            'source_license': 'HaGRIDv2 CC BY-SA 4.0; retain source attribution and model terms', 'jobs': jobs}
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'plan.json').exists():
        require(read(output / 'plan.json') == plan, 'Trial configuration changed; choose another output directory')
    else:
        require(all(p.name == 'sources' for p in output.iterdir()), 'Output is not an empty/new trial')
    for job in jobs:
        target = artifact_path(output, job['source_image']); target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(sha256(target) == job['source_sha256'], 'Transferred source changed')
        else:
            temporary = target.with_name(target.name + '.tmp')
            shutil.copyfile(ROOT / job['original_path'], temporary)
            temporary.replace(target)
    atomic_json(output / 'plan.json', plan)
    return plan


def load_plan(output, check_code=True):
    output = trial_directory(output); plan = read(output / 'plan.json')
    require(plan['models'] == MODELS, 'Model revisions differ from implementation')
    require(plan.get('environment_versions', VERSIONS) == VERSIONS, 'Trial environment versions differ')
    if check_code:
        for path, digest in plan['code_sha256'].items():
            require((ROOT / path).is_file(), 'Archived trial input unavailable in this checkout: ' + path +
                    '; retain the original bundle to reproduce this historical pilot')
            require(sha256(ROOT / path) == digest, 'Trial code/dependencies changed: ' + path)
    require(len(plan['jobs']) == len({j['source_id'] for j in plan['jobs']}), 'Duplicate trial jobs')
    for job in plan['jobs']:
        require(job['split'] == job['parent_split'] == 'train', 'Held-out source in trial')
        require(sha256(artifact_path(output, job['source_image'])) == job['source_sha256'], 'Source copy changed')
    return output, plan


def letterbox(image, size):
    image = ImageOps.exif_transpose(image).convert('RGB')
    scale = size / max(image.size)
    width, height = (max(1, round(d * scale)) for d in image.size)
    x, y = (size - width) // 2, (size - height) // 2
    canvas = Image.new('RGB', (size, size), (128, 128, 128))
    canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
    return canvas, {'oriented_size': list(image.size), 'resized_size': [width, height],
                    'padding_xy': [x, y], 'canvas_size': size}


def box_on_canvas(box, transform):
    x, y, w, h = box; width, height = transform['resized_size']
    dx, dy = transform['padding_xy']; size = transform['canvas_size']
    return [(dx + x * width) / size, (dy + y * height) / size, w * width / size, h * height / size]


def hand_bbox(points, min_points=12, margin=.15):
    valid = [p for p in points if p is not None and len(p) == 2
             and all(math.isfinite(v) and 0 <= v <= 1 for v in p)]
    if len(valid) < min_points:
        return None
    left, top = min(p[0] for p in valid), min(p[1] for p in valid)
    right, bottom = max(p[0] for p in valid), max(p[1] for p in valid)
    if right <= left or bottom <= top:
        return None
    dx, dy = (right - left) * margin, (bottom - top) * margin
    x, y = max(0., left - dx), max(0., top - dy)
    return [x, y, min(1., right + dx) - x, min(1., bottom + dy) - y]


class OpenPose:
    """CPU body+hand detection; no face model and no CUDA allocations."""
    def __init__(self):
        from huggingface_hub import hf_hub_download
        from controlnet_aux.open_pose import OpenposeDetector
        from controlnet_aux.open_pose.body import Body
        from controlnet_aux.open_pose.hand import Hand
        model = MODELS['pose']
        paths = [hf_hub_download(model['id'], name, revision=model['revision']) for name in model['files']]
        self.detector = OpenposeDetector(Body(paths[0]).to('cpu'), Hand(paths[1]).to('cpu'), None)

    def detect(self, image, guide=None):
        import numpy as np
        pixels = np.asarray(image.convert('RGB'))
        poses = self.detector.detect_poses(pixels, include_hand=True, include_face=False)
        def pack(points):
            return [[float(p.x), float(p.y)] if p is not None and 0 <= p.x <= 1 and 0 <= p.y <= 1 else None
                    for p in (points or [])]
        hands = [pack(hand) for pose in poses for hand in (pose.left_hand, pose.right_hand) if hand]
        target = None; method = 'full_frame_openpose'
        if guide is not None:
            matches = [(bbox_iou_xywh(box, guide), points) for points in hands
                       if (box := hand_bbox(points)) is not None]
            if matches and max(matches, key=lambda pair: pair[0])[0] >= .1:
                target = max(matches, key=lambda pair: pair[0])[1]
            else:
                # Cropped HaGRID hands may have no detectable elbow/body. The crop
                # only locates a detector ROI; coordinates come from its pixels.
                x, y, w, h = guide
                left, top = max(0, int((x - .3*w)*image.width)), max(0, int((y - .3*h)*image.height))
                right, bottom = min(image.width, math.ceil((x + 1.3*w)*image.width)), min(image.height, math.ceil((y + 1.3*h)*image.height))
                require(right > left and bottom > top, 'Empty hand detector ROI')
                peaks = self.detector.hand_estimation(pixels[top:bottom, left:right, ::-1].copy())
                target = [[float(px + left)/image.width, float(py + top)/image.height]
                          if px > 0 and py > 0 else None for px, py in peaks]
                if hand_bbox(target) is not None:
                    hands.append(target)
                method = 'openpose_hand_on_guided_crop'
        metadata = {'body': [pack(p.body.keypoints) for p in poses], 'hands': hands,
                    'target_hand': target, 'target_hand_method': method}
        return poses, metadata

    def control(self, image, guide):
        from controlnet_aux.open_pose import draw_poses, util
        from controlnet_aux.open_pose.body import Keypoint
        poses, metadata = self.detect(image, guide)
        if metadata['target_hand'] is None or hand_bbox(metadata['target_hand']) is None:
            raise PoseNotFound('Target hand has fewer than 12 usable keypoints; no body-only generation')
        canvas = draw_poses(poses, image.height, image.width, draw_body=True, draw_hand=True, draw_face=False)
        if metadata['target_hand_method'] == 'openpose_hand_on_guided_crop':
            # controlnet-aux 0.0.10 draws missing hand points as (-1,-1), not None.
            canvas = util.draw_handpose(canvas, [Keypoint(x=p[0], y=p[1]) if p else Keypoint(x=-1, y=-1)
                                               for p in metadata['target_hand']])
        return Image.fromarray(canvas), metadata

    def proposals(self, image, control_metadata):
        # This guide is from the control skeleton, NOT the original source BBox.
        # Every candidate is re-estimated on the generated image pixels.
        guide = hand_bbox(control_metadata['target_hand'])
        _, metadata = self.detect(image, guide)
        proposals = []
        for points in metadata['hands']:
            box = hand_bbox(points)
            if box is None or any(bbox_iou_xywh(box, p['bbox']) > .75 for p in proposals):
                continue
            proposals.append({'bbox': box, 'label': None, 'keypoints': points,
                              'method': 'generated_image_openpose_keypoints_with_15_percent_margin',
                              'status': 'needs_human_gesture_and_bbox_review'})
        return proposals, metadata


def require_cuda():
    import torch
    require(torch.cuda.is_available(), 'CUDA NVIDIA required. No models have been loaded or downloaded.')
    return torch


class Backend:
    def __init__(self, config, torch):
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, DDIMScheduler
        self.torch = torch; self.config = config
        self.pose = OpenPose()  # CPU only, including post-generation detection.
        dtype = torch.float16 if config['precision'] == 'fp16' else torch.float32
        kwargs = {'torch_dtype': dtype, 'variant': 'fp16', 'use_safetensors': True, 'low_cpu_mem_usage': True}
        control = ControlNetModel.from_pretrained(MODELS['controlnet']['id'], revision=MODELS['controlnet']['revision'], **kwargs)
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            MODELS['base']['id'], revision=MODELS['base']['revision'], controlnet=control, **kwargs)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.enable_vae_slicing(); self.pipe.enable_vae_tiling()
        # Keep PyTorch SDPA; do not combine it with attention slicing/xFormers.
        if config['offload'] == 'sequential': self.pipe.enable_sequential_cpu_offload()
        else: self.pipe.enable_model_cpu_offload()
        require(self.pipe.safety_checker is not None, 'Expected original SD safety checker')

    def generate(self, job, pose_image):
        torch = self.torch; c = self.config
        for prompt in [job['prompt'], job['negative_prompt']]:
            require(len(self.pipe.tokenizer(prompt, truncation=False).input_ids) <= self.pipe.tokenizer.model_max_length,
                    'Prompt would be truncated by CLIP')
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
        with torch.inference_mode():
            result = self.pipe(prompt=job['prompt'], negative_prompt=job['negative_prompt'], image=pose_image,
                width=c['size'], height=c['size'], num_inference_steps=c['steps'], guidance_scale=c['guidance_scale'],
                controlnet_conditioning_scale=c['controlnet_conditioning_scale'], eta=c['eta'],
                num_images_per_prompt=1, generator=torch.Generator(device='cpu').manual_seed(job['seed']))
        torch.cuda.synchronize()
        telemetry = {'diffusion_seconds': time.perf_counter() - started,
                     'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                     'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                     'safety_filtered': bool(result.nsfw_content_detected and result.nsfw_content_detected[0])}
        return result.images[0], telemetry


def completed_receipt(output, job, plan_hash):
    path = artifact_path(output, job['receipt'])
    if not path.exists(): return None
    record = read(path)
    if record.get('status') != 'generated': return None
    require(record['plan_sha256'] == plan_hash, 'Receipt belongs to another plan')
    require(record['source_id'] == job['source_id'] and set(record['artifact_sha256']) ==
            {job['source_image'], job['pose_image'], job['pose_metadata'], job['image']}, 'Incomplete generation receipt')
    for relative, digest in record['artifact_sha256'].items():
        require(sha256(artifact_path(output, relative)) == digest, 'Completed artifact changed: ' + relative)
    return record


def generate_job(output, job, config, plan_hash, backend):
    """Receipt is the final commit marker; interrupted artifacts are regenerated."""
    completed = completed_receipt(output, job, plan_hash)
    if completed is not None: return completed
    started = time.perf_counter(); pose_started = started
    pose_path = artifact_path(output, job['pose_image']); metadata_path = artifact_path(output, job['pose_metadata'])
    if metadata_path.exists() and pose_path.exists():
        pose_data = read(metadata_path)
        require(pose_data['plan_sha256'] == plan_hash and pose_data['pose_sha256'] == sha256(pose_path), 'Pose cache changed')
    else:
        with Image.open(artifact_path(output, job['source_image'])) as source:
            canvas, transform = letterbox(source, config['size'])
        pose_image, metadata = backend.pose.control(canvas, box_on_canvas(job['source_bbox_xywh'], transform))
        atomic_image(pose_path, pose_image)
        pose_data = {'plan_sha256': plan_hash, 'transform': transform, 'pose': metadata, 'pose_sha256': sha256(pose_path)}
        atomic_json(metadata_path, pose_data)
    pose_seconds = time.perf_counter() - pose_started
    with Image.open(pose_path) as control:
        image, telemetry = backend.generate(job, control.convert('RGB'))
    require(image.size == (config['size'], config['size']), 'Unexpected generated image dimensions')
    atomic_image(artifact_path(output, job['image']), image)
    bbox_started = time.perf_counter(); warning = None
    try:
        proposals, output_pose = backend.pose.proposals(image, pose_data['pose'])
    except Exception as error:
        proposals, output_pose, warning = [], None, str(error)
    record = {**job, **telemetry, 'plan_sha256': plan_hash, 'status': 'generated',
              'annotation_status': 'needs_review', 'labels': [], 'bboxes': [],
              'quality_flags': ['nearly_uniform_or_black_image'] if all(hi-lo < 2 for lo,hi in image.convert('RGB').getextrema()) else [],
              'bbox_candidates': proposals, 'generated_pose': output_pose, 'bbox_warning': warning,
              'model_load_seconds': getattr(backend, 'load_seconds', None),
              'pose_seconds_this_attempt': pose_seconds, 'bbox_seconds': time.perf_counter() - bbox_started,
              'total_seconds_this_attempt': time.perf_counter() - started,
              'artifact_sha256': {p: sha256(artifact_path(output, p)) for p in
                                 [job['source_image'], job['pose_image'], job['pose_metadata'], job['image']]}}
    atomic_json(artifact_path(output, job['receipt']), record)
    return record


def environment(torch):
    versions = {}
    for name, expected in VERSIONS.items():
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError(f'Archived SD 1.5 environment requires {name}=={expected}; see docs/datasets.md') from error
        require(versions[name].split('+')[0] == expected,
                f'Archived SD 1.5 environment requires {name}=={expected}; see docs/datasets.md')
    try:
        driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    except (OSError, subprocess.SubprocessError): driver = None
    return {'versions': versions, 'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']},
            'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'gpu': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)),
            'driver': driver, 'reproducibility': 'fixed inputs/seeds/revisions; cross-platform bitwise equality not guaranteed'}


def status(output=DEFAULT_OUTPUT):
    # Read-only historical status verifies source/receipt hashes, not today's code.
    output, plan = load_plan(output, check_code=False); plan_hash = sha256(output / 'plan.json')
    records = [r for job in plan['jobs'] if (r := completed_receipt(output, job, plan_hash)) is not None]
    states = [read(path).get('status') for job in plan['jobs'] if (path := artifact_path(output, job['receipt'])).exists()]
    return {'planned': len(plan['jobs']), 'source_photographs': len(plan['jobs']), 'generated': len(records),
            'generated_by_class': dict(Counter(r['requested_label'] for r in records)),
            'human_approved': 0, 'safety_filtered': sum(r['safety_filtered'] for r in records),
            'quality_flagged': sum(bool(r['quality_flags']) for r in records),
            'blocked_pose': states.count('blocked_pose'), 'failed': states.count('failed'),
            'diffusion_seconds': sum(r['diffusion_seconds'] for r in records),
            'max_cuda_reserved_bytes': max((r['cuda_peak_reserved_bytes'] for r in records), default=None)}


def run(output=DEFAULT_OUTPUT, limit=None):
    require(not (ROOT/'.local/repeats/hagrid_v2/plan.json').exists(),
            'Legacy SD1.5 trial is frozen after HaGRID v2; validate the rebased SDXL source plan before generation')
    output, plan = load_plan(output); config = plan['config']; jobs = plan['jobs']
    limit = len(jobs) if limit is None else limit
    require(0 < limit <= len(jobs), 'Limit must be within the prepared plan')
    plan_hash = sha256(output / 'plan.json')
    pending = []
    for job in jobs[:limit]:
        if completed_receipt(output, job, plan_hash) is not None: continue
        path = artifact_path(output, job['receipt'])
        if path.exists() and read(path).get('status') == 'blocked_pose':
            require(read(path)['plan_sha256'] == plan_hash, 'Blocked receipt belongs to another plan')
            continue
        pending.append(job)
    if not pending: return status(output)
    torch = require_cuda()  # Before importing model loaders or touching HF cache.
    runtime = environment(torch)
    path = output / 'environment.json'
    if path.exists(): require(read(path) == runtime, 'Runtime changed; do not mix environments in one trial')
    else: atomic_json(path, runtime)
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False
    started = time.perf_counter(); backend = Backend(config, torch)
    load_seconds = time.perf_counter() - started
    backend.load_seconds = load_seconds
    for job in pending:
        try:
            record = generate_job(output, job, config, plan_hash, backend)
            print(json.dumps({'source_id': job['source_id'], 'class': job['requested_label'],
                              'seconds': record['diffusion_seconds'], 'model_load_seconds': load_seconds}), flush=True)
        except PoseNotFound as error:
            atomic_json(artifact_path(output, job['receipt']), {**job, 'status': 'blocked_pose',
                        'plan_sha256': plan_hash, 'error': str(error)})
            print(json.dumps({'source_id': job['source_id'], 'blocked_pose': str(error)}), flush=True)
        except Exception as error:
            atomic_json(artifact_path(output, job['receipt']), {'status': 'failed', 'source_id': job['source_id'],
                        'plan_sha256': plan_hash, 'error': str(error), 'models': plan['models']})
            raise  # Fail explicitly; never count a missing pose/OOM as an image.
    return status(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'check', 'run', 'status'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--per-class', type=int, default=20); parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--size', type=int, default=512); parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--guidance', type=float, default=7.5); parser.add_argument('--control-scale', type=float, default=1.)
    parser.add_argument('--precision', choices=['fp16', 'fp32'], default='fp16')
    parser.add_argument('--offload', choices=['sequential', 'model'], default='sequential')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        plan = prepare(args.output, args.per_class, args.seed, args.size, args.steps, args.guidance,
                       args.control_scale, args.precision, args.offload)
        result = {'planned': len(plan['jobs']), 'generated': 0, 'output': str(args.output), 'models_loaded': False}
    elif args.action == 'check':
        torch = require_cuda()
        # Exercise CUDA without models, downloads or diffusion.
        value = torch.ones(8, device='cuda', dtype=torch.float16)
        require(torch.isfinite(value * 2).all().item(), 'CUDA fp16 check failed')
        result = environment(torch)
    elif args.action == 'run': result = run(args.output, args.limit)
    else: result = status(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
