"""Shared nuclei segmentation and counting pipeline for app, notebook, and batch evaluation."""

from pathlib import Path
import numpy as np
from skimage.segmentation import relabel_sequential
from preprocess import DEFAULT_PREPROCESS_CONFIG, segment_candidates

# Frozen configuration shared across clean (A) and altered (B) conditions
FIXED_CONFIG = {
    **DEFAULT_PREPROCESS_CONFIG,
    "sigma": 1.0,
    "threshold_scale": 1.0,
    "min_size": 30,
    "bg_sigma": 35.0,
    "h_max": 2.0,
    "use_classifier": False,  # Set to True once the scikit-learn classifier is integrated
    "model_path": str(Path(__file__).resolve().parent / "models" / "nuclei_clf.joblib"),
}


def predict(
    image: np.ndarray,
    sigma: float = None,
    threshold_scale: float = None,
    min_size: int = None,
    config: dict = None,
) -> np.ndarray:
    """Return a 2D integer instance-label mask matching the input shape.

    Background pixels are 0; each detected nucleus is assigned one positive integer ID.
    """
    cfg = dict(FIXED_CONFIG)
    if config is not None:
        cfg.update(config)

    # Allow interactive slider overrides from the Streamlit app
    if sigma is not None:
        cfg["sigma"] = float(sigma)
    if threshold_scale is not None:
        cfg["threshold_scale"] = float(threshold_scale)
    if min_size is not None:
        cfg["min_size"] = int(min_size)

    # Step 1: Classical preprocessing and candidate instance segmentation
    labels = segment_candidates(image, cfg)

    # Step 2: Candidate filtering via trained scikit-learn classifier
    if cfg.get("use_classifier", False):
        model_file = Path(cfg["model_path"])
        if model_file.exists():
            # Placeholder for teammate's feature extraction & classifier filtering step
            pass

    labels, _, _ = relabel_sequential(labels.astype(np.int32))
    return labels.astype(np.uint16)