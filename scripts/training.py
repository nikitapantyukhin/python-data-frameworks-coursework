"""Общие фабрики моделей с нуля и фиксированный бюджет эпох."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import hashlib, importlib.metadata as metadata, json, os, random, time
import numpy as np
from scripts.common import ROOT, SEED, require, write_json, read
from scripts.metrics import text_metrics


def peak_ram_bytes():
    """Process-lifetime peak resident memory; preserve the Linux research measure."""
    if os.name != 'nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage',
                'PagefileUsage', 'PeakPagefileUsage')]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get_memory = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def protocol():
    text=read(ROOT/'configs/fastfood_training.json')
    detection=read(ROOT/'configs/main_experiment.json')
    return dict(text, hagrid={'yaml':detection['model'],'train':detection['train']})
def fit_representation(original_training_texts, settings=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    settings = dict(settings or protocol()["fastfood"]["tfidf"])
    settings["ngram_range"] = tuple(settings["ngram_range"])
    return TfidfVectorizer(**settings).fit(original_training_texts)


def fresh_text_model(n_features, seed=SEED, settings=None):
    """Initialize scikit-learn's own zero state without any training examples."""
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import SGDClassifier
    clf = SGDClassifier(random_state=seed, **dict(settings or protocol()["fastfood"]["sgd"]))
    # Allocate native estimator state with an artificial zero-feature sentinel,
    # then discard its coefficients/intercept and reset the optimizer clock.
    # New sklearn rejects all-zero sample weights. SGD (no averaging/momentum)
    # retains no additional learned optimizer state beyond these arrays and t_.
    clf.partial_fit(csr_matrix((1, n_features)), [0], classes=np.array([0, 1]))
    clf.coef_.fill(0)
    clf.intercept_.fill(0)
    clf.t_ = 1.0
    clf.n_iter_ = 0
    require(np.count_nonzero(clf.coef_) == np.count_nonzero(clf.intercept_) == 0, "nonzero text initialization")
    return clf


def text_state_hash(clf):
    h = hashlib.sha256()
    for value in (clf.coef_, clf.intercept_, clf.classes_, np.asarray([clf.t_])):
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def train_text_epochs(vectorizer, training_rows, evaluation_rows, output, seed=SEED, config=None):
    """Fresh CPU SGD, fixed representation, complete logs and last-epoch artifacts.

    Test is forbidden here, including as a logging-only evaluation. Production
    callers audit groups and original-only vectorizer provenance before entry.
    Each real run must use a fresh process for meaningful process-lifetime RSS.
    """
    import joblib
    cfg = config or protocol()
    require(all(r.get("split") != "test" for r in training_rows + evaluation_rows), "Test forbidden during training")
    require(all(r.get("split", "train") == "train" for r in training_rows), "non-Train training row")
    require(cfg["fastfood"]["sgd"]["loss"] == "log_loss", "expected logistic SGD")
    require(not cfg["fastfood"]["sgd"].get("average", False), "scratch-state reset requires average=False")
    output = Path(output)
    require(not (output / "history.json").exists(), "run already exists; choose a fresh output")
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    start = time.perf_counter()
    x = vectorizer.transform([r["text"] for r in training_rows])
    y = np.array([r["label"] for r in training_rows])
    ev = vectorizer.transform([r["text"] for r in evaluation_rows])
    labels = np.array([r["label"] for r in evaluation_rows])
    require(len(labels) > 0 and set(y) == {0, 1}, "empty evaluation or missing training class")
    transform_seconds = time.perf_counter() - start
    clf = fresh_text_model(x.shape[1], seed, cfg["fastfood"]["sgd"])
    initial = text_state_hash(clf)
    rng = np.random.default_rng(seed)
    batch_size = cfg["fastfood"]["batch_size"]
    require(batch_size > 0 and cfg["epochs"] > 0, "invalid training budget")
    state = {"status": "running", "seed": seed, "initial_state_sha256": initial,
             "configuration": cfg, "train_ids": [r["source_id"] for r in training_rows],
             "train_labels": y.tolist(),
             "group_ids": [r["cv_group_id"] for r in training_rows],
             "evaluation_ids": [r["source_id"] for r in evaluation_rows],
             "evaluation_group_ids": [r["cv_group_id"] for r in evaluation_rows],
             "evaluation_labels": labels.tolist(), "test_used": False,
             "transform_seconds": transform_seconds, "n_features": x.shape[1], "train_nnz": x.nnz,
             "epochs": [], "peak_ram_scope": "process_lifetime; one run per fresh process",
             "versions": {n: metadata.version(n) for n in ("scikit-learn", "numpy", "scipy", "joblib")},
             "peak_vram_bytes": 0}
    save_start = time.perf_counter()
    joblib.dump(clf, output / "initial_model.joblib")
    joblib.dump(vectorizer, output / "vectorizer.joblib")
    write_json(output / "configuration.json", cfg)
    state["initial_save_seconds"] = time.perf_counter() - save_start
    processed = batches = 0
    try:
        for epoch in range(1, cfg["epochs"] + 1):
            training_start = time.perf_counter()
            order = rng.permutation(len(y))
            for offset in range(0, len(order), batch_size):
                indices = order[offset:offset + batch_size]
                clf.partial_fit(x[indices], y[indices])
                processed += len(indices)
                batches += 1
            training_seconds = time.perf_counter() - training_start
            require(np.isfinite(clf.coef_).all() and np.isfinite(clf.intercept_).all(), "nonfinite parameters")
            evaluation_start = time.perf_counter()
            train_probabilities = clf.predict_proba(x)
            probabilities = clf.predict_proba(ev)
            train_metrics = text_metrics(y, train_probabilities)
            metrics = text_metrics(labels, probabilities)
            evaluation_seconds = time.perf_counter() - evaluation_start
            saving_start = time.perf_counter()
            np.savez_compressed(output / "predictions" / f"epoch_{epoch:03d}.npz",
                                probabilities=probabilities, predictions=np.argmax(probabilities, axis=1),
                                labels=labels, source_ids=np.array(state["evaluation_ids"]),
                                group_ids=np.array(state["evaluation_group_ids"]))
            entry = {"epoch": epoch, "processed_examples": processed, "batches": batches,
                     "optimizer_updates": int(clf.t_ - 1), "training_seconds": training_seconds,
                     "evaluation_seconds": evaluation_seconds, "train_metrics": train_metrics,
                     "metrics": metrics, "state_sha256": text_state_hash(clf),
                     "peak_ram_bytes": peak_ram_bytes()}
            state["epochs"].append(entry)
            state["peak_ram_bytes"] = entry["peak_ram_bytes"]
            entry["elapsed_seconds"] = time.perf_counter() - start
            write_json(output / "history.json", state)
            entry["saving_seconds"] = time.perf_counter() - saving_start
        save_start = time.perf_counter()
        joblib.dump(clf, output / "model.joblib")
        restored = joblib.load(output / "model.joblib")
        restored_vectorizer = joblib.load(output / "vectorizer.joblib")
        np.testing.assert_array_equal(restored.predict_proba(restored_vectorizer.transform(
            [r["text"] for r in evaluation_rows])), probabilities)
        require(text_state_hash(restored) == text_state_hash(clf) != initial, "unchanged/invalid checkpoint")
        state.update(status="completed", final_state_sha256=text_state_hash(clf),
                     save_load_verified=True, final_save_verify_seconds=time.perf_counter() - save_start,
                     total_seconds=time.perf_counter() - start,
                     final_metrics=state["epochs"][-1]["metrics"],
                     peak_ram_bytes=peak_ram_bytes())
        from scripts.experiments import sha256
        state["artifact_sha256"] = {name: sha256(output / name) for name in
                                    ("model.joblib", "initial_model.joblib", "vectorizer.joblib", "configuration.json")}
    except Exception as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}", total_seconds=time.perf_counter() - start)
        raise
    finally:
        write_json(output / "history.json", state)
    return clf


def seed_torch(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def torch_state_hash(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(str(value.shape).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def offline_weights():
    """Fail closed if Ultralytics tries to fetch a model/asset while in scope."""
    import torch
    import matplotlib
    import ultralytics.data.utils as data_utils
    import ultralytics.utils.downloads as downloads
    # Dataset checking otherwise downloads Arial even with plots=False. Use a
    # font shipped with the declared Matplotlib dependency, never a user cache.
    local_font = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    require(local_font.is_file(), "Matplotlib bundled font missing")
    def forbidden(*args, **kwargs):
        raise RuntimeError("External pretrained weights/downloads are forbidden for final models")
    with patch.object(data_utils, "check_font", return_value=local_font), patch.object(downloads, "safe_download", forbidden), patch.object(torch.hub, "download_url_to_file", forbidden), patch.object(torch.hub, "load_state_dict_from_url", forbidden):
        yield


def fresh_yolo(seed=SEED):
    # Import and initialize only from the package YAML. The nc=4 model below is
    # the architecture used by the detection trainer, not the YAML's COCO head.
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".local/ultralytics"))
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    seed_torch(seed)
    with offline_weights():
        yolo = YOLO("yolo26n.yaml", verbose=False)
        seed_torch(seed)
        yolo.model = DetectionModel(yolo.model.yaml, nc=4, verbose=False)
    require(not yolo.ckpt and yolo.ckpt_path is None, "pretrained checkpoint present")
    # YOLO26's fixed DFL projection (if present) is a mathematical transform,
    # not learned external weights. All learnable detector layers are unfrozen.
    return yolo


def yolo_train_kwargs(data, seed=SEED, config=None):
    cfg = config or protocol()
    result = dict(cfg["hagrid"]["train"])
    result.update(data=str(data), seed=seed, epochs=cfg["epochs"])
    require(result["pretrained"] is False and result["amp"] is False, "unsafe pretrained/AMP settings")
    return result


def attach_yolo_logging(yolo, output, expected_initial_hash=None, initialization_reference=None):
    """Actual trainer callbacks: observe its rebuilt nc=4 model and real steps.

    The trainer reconstructs the model during train(). Hash that initialized
    model before its first update. Caller persists and compares the hash across
    A–E of the same fold; a mismatch aborts before training.
    """
    import torch
    from ultralytics.utils.torch_utils import unwrap_model
    state = {"processed_examples": 0, "batches": 0, "optimizer_updates": 0, "epochs": []}
    start = time.perf_counter()
    def initialized(trainer):
        model = unwrap_model(trainer.model)
        digest = torch_state_hash(model)
        if expected_initial_hash is not None:
            require(digest == expected_initial_hash, "A–E initial weights differ")
        if initialization_reference is not None:
            reference = Path(initialization_reference)
            if reference.exists():
                require(json.loads(reference.read_text())["initial_state_sha256"] == digest, "A–E initial weights differ from shared fold reference")
            else:
                write_json(reference, {"initial_state_sha256": digest, "seed": trainer.args.seed})
        state.update(initial_state_sha256=digest, configuration=vars(trainer.args),
                     versions={"torch": torch.__version__, "ultralytics": __import__("ultralytics").__version__})
        # Count successful optimizer.step calls (AMP is disabled), including
        # warmup/accumulation behavior rather than estimating from epochs.
        def step_finished(optimizer, args, kwargs):
            state["optimizer_updates"] += 1
        trainer.optimizer.register_step_post_hook(step_finished)
        def forward(_module, args):
            if args and isinstance(args[0], dict) and "img" in args[0] and model.training:
                state["processed_examples"] += len(args[0]["img"])
        model.register_forward_pre_hook(forward)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    def batch_end(trainer):
        state["batches"] += 1
    def epoch_end(trainer):
        state["epochs"].append({"epoch": trainer.epoch + 1, "metrics": {k: float(v) for k, v in trainer.metrics.items()},
            "loss": {k: float(v) for k, v in trainer.label_loss_items(trainer.tloss, prefix="train").items()},
            "processed_examples": state["processed_examples"], "batches": state["batches"],
            "optimizer_updates": state["optimizer_updates"], "elapsed_seconds": time.perf_counter() - start})
        state["peak_ram_bytes"] = peak_ram_bytes()
        state["peak_vram_bytes"] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        write_json(Path(output) / "history.json", state)
    yolo.add_callback("on_pretrain_routine_end", initialized)
    yolo.add_callback("on_train_batch_end", batch_end)
    yolo.add_callback("on_fit_epoch_end", epoch_end)
    return state


def fixed_epoch_trainer():
    """Keep Ultralytics best.pt as an alias of the latest epoch, never CV-best.

    This small adapter is needed because the upstream default selects best.pt
    by external validation fitness even with early stopping disabled.
    """
    from ultralytics.models.yolo.detect import DetectionTrainer
    class FixedEpochTrainer(DetectionTrainer):
        def validate(self):
            metrics, _ = super().validate()
            self.best_fitness = float(self.epoch + 1)
            return metrics, self.best_fitness

        def final_eval(self):
            # Epoch evaluation is already logged. Avoid an extra validation
            # pass and callback presented as another training epoch.
            return None
    return FixedEpochTrainer
