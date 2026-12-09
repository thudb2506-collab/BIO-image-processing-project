import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects

FIXED_CONFIG = {
    "sigma": 0.0,
    "threshold_scale": 1.0,
    "min_size": 30,
    "use_classifier": True,
    "model_path": "models/nuclei_clf.joblib",
}

def predict(image: np.ndarray, config: dict = None) -> np.ndarray:
    """Nhận ảnh 2D uint16 (0-4095), trả về mask nhãn nguyên 2D cùng kích thước."""
    cfg = FIXED_CONFIG if config is None else {**FIXED_CONFIG, **config}

    # Step 1: preprocessing
    smoothed = (
        ndi.gaussian_filter(image.astype(float), cfg["sigma"])
        if cfg["sigma"] > 0
        else image.astype(float)
    )
    thresh = cfg["threshold_scale"] * threshold_otsu(smoothed)
    foreground = smoothed > thresh
    foreground = remove_small_objects(foreground, min_size=cfg["min_size"])
    labels, _ = ndi.label(foreground)

    # Step 2: classification 
    if cfg["use_classifier"]:
        pass  

    return labels.astype(np.uint16)