"""Shared nuclei segmentation and counting pipeline for app, notebook, and batch evaluation."""

from pathlib import Path
import joblib
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import relabel_sequential, watershed

from preprocess import DEFAULT_PREPROCESS_CONFIG, segment_candidates


def _resolve_default_model_path() -> str:
    """Resolve nuclei_clf.joblib whether stored in ./models/ or alongside pipeline.py."""
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "models" / "nuclei_clf.joblib",
        base_dir / "nuclei_clf.joblib",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])


# Frozen configuration shared across clean (A) and altered (B) conditions.
FIXED_CONFIG = {
    **DEFAULT_PREPROCESS_CONFIG,
    "bg_sigma": 35.0,
    "sigma": 1.0,
    "threshold_scale": 0.55,
    "min_size": 15,
    "use_watershed": True,
    "dist_sigma": 1.0,
    "h_max": 1.0,
    "use_classifier": True,
    "model_path": _resolve_default_model_path(),
}

_CACHED_MODEL = None
_CACHED_MODEL_PATH = None


def _load_classifier(model_path: str):
    """Load and cache the trained scikit-learn RandomForestClassifier."""
    global _CACHED_MODEL, _CACHED_MODEL_PATH
    resolved = str(Path(model_path).resolve())
    if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == resolved:
        return _CACHED_MODEL

    clf = joblib.load(resolved)
    _CACHED_MODEL = clf
    _CACHED_MODEL_PATH = resolved
    return clf


def extract_clump_features(labels: np.ndarray):
    """Extract the 9 morphological features expected by models/nuclei_clf.joblib."""
    props = regionprops(labels)
    if not props:
        return np.empty((0, 9), dtype=np.float32), []

    features = []
    for p in props:
        area = float(p.area)
        perimeter = float(p.perimeter)
        solidity = float(p.solidity)
        eccentricity = float(p.eccentricity)
        extent = float(p.extent)
        major = float(getattr(p, "axis_major_length", getattr(p, "major_axis_length", 0.0)))
        minor = float(getattr(p, "axis_minor_length", getattr(p, "minor_axis_length", 0.0)))
        circularity = (4.0 * np.pi * area) / (perimeter ** 2 + 1e-6)
        aspect_ratio = major / (minor + 1e-6)
        features.append([
            area,
            perimeter,
            solidity,
            eccentricity,
            extent,
            major,
            minor,
            circularity,
            aspect_ratio,
        ])
    return np.asarray(features, dtype=np.float32), props


def _predict_selective_watershed(image: np.ndarray, cfg: dict) -> np.ndarray:
    """Split RF-predicted clumped nuclei (1) locally while keeping single nuclei (0) intact."""
    model_file = Path(cfg["model_path"])
    if not model_file.exists():
        fallback_local = Path(__file__).resolve().parent / model_file.name
        if fallback_local.exists():
            model_file = fallback_local
        else:
            return segment_candidates(image, cfg)

    clf = _load_classifier(str(model_file))

    # Step 1: Collect unsplit connected components first
    base_cfg = {**cfg, "use_watershed": False}
    cand_labels = segment_candidates(image, base_cfg)
    feats, props = extract_clump_features(cand_labels)
    if len(feats) == 0:
        return cand_labels.astype(np.uint16)

    # Step 2: Predict single (0) vs. clumped (1) components
    preds = clf.predict(feats)
    out = np.zeros(cand_labels.shape, dtype=np.int32)
    next_id = 1

    dist_sigma = float(cfg.get("dist_sigma", 1.0))
    h_val = float(cfg.get("h_max", 1.0))
    min_sz = int(cfg.get("min_size", 15))

    # Step 3: Apply padded local watershed only to predicted clumps
    for p, is_clump in zip(props, preds):
        view = out[p.slice]
        if int(is_clump) == 0:
            view[p.image] = next_id
            next_id += 1
        else:
            padded = np.pad(p.image, 1, mode="constant", constant_values=False)
            dist = ndi.distance_transform_edt(padded)
            dist_smooth = (
                ndi.gaussian_filter(dist, sigma=dist_sigma) if dist_sigma > 0 else dist
            )
            peaks = h_maxima(dist_smooth, h=h_val) & padded

            if not np.any(peaks):
                view[p.image] = next_id
                next_id += 1
            else:
                markers, _ = ndi.label(peaks)
                ws = watershed(-dist_smooth, markers, mask=padded)[1:-1, 1:-1]
                added = 0
                for sub_id in range(1, int(ws.max()) + 1):
                    sub_mask = ws == sub_id
                    if int(np.sum(sub_mask)) >= min_sz:
                        view[sub_mask] = next_id
                        next_id += 1
                        added += 1
                if added == 0:
                    view[p.image] = next_id
                    next_id += 1

    out, _, _ = relabel_sequential(out)
    return out.astype(np.uint16)


def predict(
    image: np.ndarray,
    sigma: float = None,
    threshold_scale: float = None,
    min_size: int = None,
    config: dict = None,
) -> np.ndarray:
    """Return a 2D integer instance-label mask matching the input shape (0 = background)."""
    cfg = dict(FIXED_CONFIG)
    if config is not None:
        cfg.update(config)

    if sigma is not None:
        cfg["sigma"] = float(sigma)
    if threshold_scale is not None:
        cfg["threshold_scale"] = float(threshold_scale)
    if min_size is not None:
        cfg["min_size"] = int(min_size)

    if not cfg.get("use_watershed", True):
        labels = segment_candidates(image, {**cfg, "use_watershed": False})
    elif cfg.get("use_classifier", False):
        labels = _predict_selective_watershed(image, cfg)
    else:
        labels = segment_candidates(image, {**cfg, "use_watershed": True})

    labels, _, _ = relabel_sequential(labels.astype(np.int32))
    return labels.astype(np.uint16)