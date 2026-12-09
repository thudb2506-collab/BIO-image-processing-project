"""Classical image preprocessing and instance segmentation for BM058IU."""

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import h_maxima, remove_small_objects
from skimage.segmentation import relabel_sequential, watershed

DEFAULT_PREPROCESS_CONFIG = {
    "use_median": True,
    "median_size": 3,          
    "use_bg_correction": True,
    "bg_sigma": 35.0,          
    "sigma": 1.0,              
    "threshold_scale": 1.0,    
    "min_size": 30,            
    "fill_holes": True,        
    "use_watershed": True,
    "dist_sigma": 1.0,         
    "h_max": 2.0,              
}


def _clean_small_objects(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Remove connected components smaller than min_size pixels without deprecation warnings."""
    if min_size <= 0:
        return mask
    try:
        # scikit-image >= 0.26 removes objects with area <= max_size
        return remove_small_objects(mask, max_size=int(min_size) - 1)
    except TypeError:
        return remove_small_objects(mask, min_size=int(min_size))


def segment_candidates(image: np.ndarray, config: dict = None) -> np.ndarray:
    """Segment nuclei candidates from a 2D uint16 grayscale image.

    Returns:
        2D uint16 instance label mask (0 = background, 1..N = candidate nuclei).
    """
    if image.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {image.shape}")

    cfg = DEFAULT_PREPROCESS_CONFIG if config is None else {**DEFAULT_PREPROCESS_CONFIG, **config}
    work = image.astype(np.float32)

    
    if cfg["use_median"] and int(cfg["median_size"]) > 1:
        work = ndi.median_filter(work, size=int(cfg["median_size"]))

    
    if cfg["use_bg_correction"] and float(cfg["bg_sigma"]) > 0:
        background = ndi.gaussian_filter(work, sigma=float(cfg["bg_sigma"]))
        work = np.clip(work - background, 0.0, None)

    
    sigma = float(cfg["sigma"])
    smoothed = ndi.gaussian_filter(work, sigma=sigma) if sigma > 0 else work

    if float(smoothed.max() - smoothed.min()) < 1e-6:
        return np.zeros(image.shape, dtype=np.uint16)

    thresh = float(cfg["threshold_scale"]) * float(threshold_otsu(smoothed))
    foreground = smoothed > thresh

    
    if cfg["fill_holes"]:
        foreground = ndi.binary_fill_holes(foreground)
    foreground = _clean_small_objects(foreground, int(cfg["min_size"]))

    if not np.any(foreground):
        return np.zeros(image.shape, dtype=np.uint16)

    
    if cfg["use_watershed"]:
        distance = ndi.distance_transform_edt(foreground)
        dist_smooth = (
            ndi.gaussian_filter(distance, sigma=float(cfg["dist_sigma"]))
            if float(cfg["dist_sigma"]) > 0
            else distance
        )
        peaks = h_maxima(dist_smooth, h=float(cfg["h_max"]))

        
        cc_labels, n_cc = ndi.label(foreground)
        for cc_id in range(1, n_cc + 1):
            comp_mask = cc_labels == cc_id
            if not np.any(peaks & comp_mask):
                comp_dist = np.where(comp_mask, dist_smooth, -1.0)
                max_pos = np.unravel_index(np.argmax(comp_dist), comp_dist.shape)
                peaks[max_pos] = True

        markers, _ = ndi.label(peaks)
        labels = watershed(-dist_smooth, markers, mask=foreground)
        labels = _clean_small_objects(labels, int(cfg["min_size"]))
    else:
        labels, _ = ndi.label(foreground)

    labels, _, _ = relabel_sequential(labels.astype(np.int32))
    return labels.astype(np.uint16)