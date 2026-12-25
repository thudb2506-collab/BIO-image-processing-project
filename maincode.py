from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from skimage import filters, measure, morphology
import streamlit as st

from measure_function import measure as evaluate_masks
from pipeline import FIXED_CONFIG, predict as pipeline_predict

# ==============================================================================
# 1. DEFAULT PARAMETERS (SYNCED 100% WITH newpipeline.py IN PHASE 2)
# ==============================================================================
DEFAULT_PARAMS: dict[str, float | int] = {
    "sigma": float(FIXED_CONFIG["sigma"]),
    "threshold_scale": float(FIXED_CONFIG["threshold_scale"]),
    "min_size": int(FIXED_CONFIG["min_size"]),
}

USE_FINAL_PIPELINE = True


# ==============================================================================
# 2. PINK THEME & UNIFIED HELLO KITTY ACTION CARD
# ==============================================================================
def inject_pink_theme() -> None:
    """Apply a hard-locked soft-pink light theme consistent across all browsers."""
    st.markdown(
        """
        <style>
        :root, html, body, .stApp {
            color-scheme: light !important;
            --primary-color: #ff6aa6;
            --background-color: #fff6f9;
            --secondary-background-color: #fff0f6;
            --text-color: #3a1524;
        }
        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: linear-gradient(180deg, #fff6f9 0%, #ffe6f0 100%) !important;
            color: #3a1524 !important;
        }
        header, [data-testid="stHeader"], .stAppHeader {
            background: transparent !important;
            color: #3a1524 !important;
        }
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg,
        [data-testid="stToolbar"] {
            color: #3a1524 !important;
        }
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div:first-child {
            background-color: #ffd9e8 !important;
            color: #3a1524 !important;
            border-right: 1px solid #f5a9c7 !important;
        }
        /* Lock text color across browsers regardless of browser dark/light mode */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
        .stApp p, .stApp label, .stApp li,
        [data-testid="stMarkdownContainer"],
        [data-testid="stCaptionContainer"],
        [data-testid="stWidgetLabel"],
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {
            color: #3a1524 !important;
        }
        .stApp code {
            background-color: #ffe4ef !important;
            color: #7a1c47 !important;
        }
        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            background-color: #ff6aa6 !important;
            color: #ffffff !important;
            border: 1px solid #df4685 !important;
            border-radius: 12px;
            font-weight: 600;
        }
        .stButton > button *, .stDownloadButton > button * {
            color: #ffffff !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: #f04b8e !important;
            color: #ffffff !important;
            border-color: #c4306e !important;
        }
        .stButton > button:disabled, .stDownloadButton > button:disabled {
            background-color: #f3b8d0 !important;
            color: #ffffff !important;
            border-color: #e69bb9 !important;
            opacity: 0.78 !important;
        }
        /* Metrics */
        [data-testid="stMetric"] {
            background-color: #fff0f6 !important;
            border: 1px solid #f3b8d0 !important;
            padding: 12px;
            border-radius: 12px;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] *,
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] *,
        [data-testid="stMetricDelta"] {
            color: #3a1524 !important;
        }
        /* Tabs */
        [data-testid="stTabs"] button[role="tab"] {
            color: #6b2d46 !important;
            background-color: transparent !important;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #c4306e !important;
            font-weight: 700;
        }
        [data-testid="stTabs"] button[role="tab"] * {
            color: inherit !important;
        }
        /* File uploader */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #fff0f6 !important;
            border: 1px dashed #f08cb6 !important;
            color: #3a1524 !important;
        }
        [data-testid="stFileUploaderDropzone"] *,
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploader"] small {
            color: #3a1524 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #ff6aa6 !important;
            color: #ffffff !important;
            border: 1px solid #df4685 !important;
        }
        [data-testid="stFileUploaderDropzone"] button * {
            color: #ffffff !important;
        }
        /* Inputs & Sliders */
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-baseweb="input"],
        [data-baseweb="base-input"] {
            background-color: #ffffff !important;
            color: #3a1524 !important;
            -webkit-text-fill-color: #3a1524 !important;
        }
        [data-testid="stNumberInput"] button {
            background-color: #ffe6f0 !important;
            color: #3a1524 !important;
        }
        [data-testid="stSlider"] [data-testid="stThumbValue"],
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"] {
            color: #3a1524 !important;
        }
        /* Alerts & JSON viewer */
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div {
            color: #3a1524 !important;
        }
        [data-testid="stJson"] {
            background-color: #fff0f6 !important;
            border: 1px solid #f3b8d0 !important;
            border-radius: 10px;
            padding: 8px;
        }
        /* Hello Kitty unified action card */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.hk-unified-marker) {
            background: #fff0f6 !important;
            border: 2px solid #ff7eb3 !important;
            border-radius: 18px !important;
            padding: 14px 18px !important;
            max-width: 420px;
            box-shadow: 0 4px 12px rgba(255, 105, 165, 0.22);
            margin-top: 6px;
            margin-bottom: 10px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.hk-unified-marker) .stButton > button {
            width: 100%;
            margin-top: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def find_hello_kitty_image(base_dir: Path) -> Path | None:
    """Locate hello_kitty.jpg (or .jpeg/.png/.webp) in the same folder as this script."""
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = base_dir / f"hello_kitty{ext}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def render_hello_kitty_action_button(
    img_path: Path | None,
    label: str = "Run segmentation & counting",
    disabled: bool = False,
    width_px: int = 110,
) -> bool:
    """Render Hello Kitty artwork and the single action button inside one card."""
    with st.container(border=True):
        st.markdown('<div class="hk-unified-marker"></div>', unsafe_allow_html=True)

        if img_path is not None and img_path.exists() and img_path.is_file():
            encoded = base64.b64encode(img_path.read_bytes()).decode("utf-8")
            ext = img_path.suffix.lower().lstrip(".") or "jpeg"
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
            data_uri = f"data:image/{mime};base64,{encoded}"
            opacity_style = "opacity:0.45;" if disabled else ""
            st.markdown(
                f"""
                <div style="display:flex;flex-direction:column;align-items:center;{opacity_style}">
                    <img src="{data_uri}" width="{width_px}" style="border-radius:12px;" alt="Hello Kitty" />
                </div>
                """,
                unsafe_allow_html=True,
            )

        btn_text = (
            f"🎀 {label} (Upload TIFF first)"
            if disabled
            else f"🎀 {label}"
        )
        return st.button(
            btn_text,
            type="primary",
            disabled=disabled,
            key="run_single_segmentation_btn",
        )


# ==============================================================================
# 3. IMAGE LOADING, DISPLAY & OVERLAY UTILITIES
# ==============================================================================
def load_2d_image(source: Any) -> np.ndarray:
    """Load a 2D image (preserves uint16 values for TIFF/PNG label files)."""
    if hasattr(source, "read"):
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        pil_img = Image.open(io.BytesIO(raw_bytes))
    else:
        pil_img = Image.open(source)

    arr = np.array(pil_img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def count_instance_ids(label_mask: np.ndarray) -> int:
    """Count positive instance IDs in a label mask (0 = background)."""
    arr = np.asarray(label_mask)
    if arr.size == 0:
        return 0
    uniq = np.unique(arr)
    return int(np.sum(uniq > 0))


def to_display_uint8(img_2d: np.ndarray) -> np.ndarray:
    """Normalize any 2D array (e.g., uint16 0..4095) to uint8 0..255 for display."""
    arr = np.asarray(img_2d, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax <= vmin:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - vmin) / (vmax - vmin) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def mask_to_color_rgb(label_mask: np.ndarray) -> np.ndarray:
    """Convert an integer label mask (0 = background, >0 = nuclei) to RGB."""
    mask = np.asarray(label_mask, dtype=np.int32)
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    pos = mask > 0
    if not np.any(pos):
        return rgb

    ids = mask[pos]
    r = ((ids * 73 + 67) % 205) + 50
    g = ((ids * 151 + 113) % 205) + 50
    b = ((ids * 211 + 29) % 205) + 50
    rgb[pos] = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return rgb


def create_numbered_overlay(
    image_2d: np.ndarray,
    label_mask: np.ndarray,
    alpha: float = 0.35,
) -> np.ndarray:
    """Overlay colored nuclei regions with numbered IDs (1..N) at each centroid."""
    base_rgb = np.stack([to_display_uint8(image_2d)] * 3, axis=-1)
    mask_rgb = mask_to_color_rgb(label_mask)
    pos = label_mask > 0

    blended = base_rgb.astype(np.float32)
    blended[pos] = (1.0 - alpha) * base_rgb[pos] + alpha * mask_rgb[pos]
    overlay_pil = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(overlay_pil)
    font = ImageFont.load_default()

    regions = measure.regionprops(label_mask.astype(np.int32))
    for idx, prop in enumerate(regions, start=1):
        cy, cx = prop.centroid
        text = str(idx)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = max(0.0, min(cx - tw / 2.0, overlay_pil.width - tw))
        ty = max(0.0, min(cy - th / 2.0, overlay_pil.height - th))

        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            draw.text((tx + dx, ty + dy), text, fill=(0, 0, 0), font=font)
        draw.text((tx, ty), text, fill=(255, 255, 0), font=font)

    return np.array(overlay_pil)


def mask_to_download_bytes(label_mask: np.ndarray, fmt: str = "PNG") -> bytes:
    """Export integer label mask bytes without losing object IDs."""
    mask = np.asarray(label_mask)
    max_val = int(mask.max()) if mask.size > 0 else 0
    out_arr = mask.astype(np.uint8) if max_val < 256 else mask.astype(np.uint16)

    pil_img = Image.fromarray(out_arr)
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return buf.getvalue()


# ==============================================================================
# 4. SEGMENTATION PIPELINE (PHASE 2: newpipeline.py + Selective Watershed RF)
# ==============================================================================
def resolve_classifier_status() -> tuple[bool, Path]:
    """Verify whether nuclei_clf.joblib exists in expected pipeline locations."""
    cfg_path = Path(FIXED_CONFIG.get("model_path", "nuclei_clf.joblib"))
    base_dir = Path(__file__).resolve().parent
    candidates = [
        cfg_path,
        base_dir / "models" / "nuclei_clf.joblib",
        base_dir / "nuclei_clf.joblib",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return True, cand
    return False, candidates[-1]


def baseline_segment(
    image_2d: np.ndarray,
    sigma: float = 0.0,
    threshold_scale: float = 1.0,
    min_size: int = 30,
) -> tuple[np.ndarray, int]:
    """Fallback baseline pipeline: smooth -> scaled Otsu threshold -> remove small objects -> label."""
    img = np.asarray(image_2d, dtype=np.float32)
    smoothed = filters.gaussian(img, sigma=sigma, preserve_range=True) if sigma > 0 else img

    try:
        otsu_val = float(filters.threshold_otsu(smoothed))
    except ValueError:
        otsu_val = float(np.mean(smoothed))

    binary = smoothed > (otsu_val * float(threshold_scale))
    try:
        cleaned = morphology.remove_small_objects(binary, max_size=max(0, int(min_size) - 1))
    except TypeError:
        cleaned = morphology.remove_small_objects(binary, min_size=int(min_size))
    labeled = measure.label(cleaned, connectivity=2).astype(np.int32)
    return labeled, int(labeled.max())


def predict_with_pipeline(
    image_2d: np.ndarray,
    params: dict[str, float | int],
) -> tuple[np.ndarray, int]:
    """Shared inference entry point for single-image and batch evaluation."""
    if USE_FINAL_PIPELINE:
        labeled = pipeline_predict(
            image_2d,
            sigma=float(params["sigma"]),
            threshold_scale=float(params["threshold_scale"]),
            min_size=int(params["min_size"]),
        ).astype(np.int32)
        return labeled, int(labeled.max())

    return baseline_segment(
        image_2d=image_2d,
        sigma=float(params["sigma"]),
        threshold_scale=float(params["threshold_scale"]),
        min_size=int(params["min_size"]),
    )


# ==============================================================================
# 5. BATCH EVALUATION (DATASET/{train,validation}/images/{A,B} + labels/)
# ==============================================================================
def discover_public_images(folder_path: Path) -> list[Path]:
    """Find all input .tif/.tiff files recursively inside folder_path (excluding labels/masks)."""
    if not folder_path.exists() or not folder_path.is_dir():
        return []
    excluded_parts = {"label", "labels", "mask", "masks", "gt", "ground_truth"}
    all_tifs = sorted(list(folder_path.rglob("*.tif")) + list(folder_path.rglob("*.tiff")))
    input_tifs = [
        p
        for p in all_tifs
        if not any(part.lower() in excluded_parts for part in p.parts)
        and not p.stem.lower().endswith(("_mask", "_label"))
    ]
    return input_tifs if input_tifs else all_tifs


def infer_split_and_condition(path: Path) -> tuple[str, str]:
    """Infer split ('train'/'val'/'unknown') and condition ('A'/'B'/'unknown')."""
    parts_lower = [p.lower() for p in path.parts]
    if "train" in parts_lower or "training" in parts_lower:
        split = "train"
    elif "validation" in parts_lower or "val" in parts_lower:
        split = "val"
    else:
        split = "unknown"

    stem_lower = path.stem.lower()
    if (
        "a" in parts_lower
        or "cond_a" in parts_lower
        or "clean" in parts_lower
        or stem_lower.endswith(("_a", "-a"))
    ):
        condition = "A"
    elif (
        "b" in parts_lower
        or "cond_b" in parts_lower
        or "altered" in parts_lower
        or stem_lower.endswith(("_b", "-b"))
    ):
        condition = "B"
    else:
        condition = "unknown"

    return split, condition


def find_matching_gt_mask(image_path: Path, dataset_root: Path) -> Path | None:
    """Locate GT label mask matching Dataset/{train,validation}/labels/{stem}.png."""
    stem = image_path.stem
    parts_lower = [p.lower() for p in image_path.parts]
    candidate_dirs: list[Path] = []

    for idx, part in enumerate(parts_lower):
        if part in {"train", "validation", "val"}:
            split_root = Path(*image_path.parts[: idx + 1])
            candidate_dirs.extend([split_root / "labels", split_root / "masks"])

    parent = image_path.parent
    candidate_dirs.extend([
        parent.parent.parent / "labels",
        parent.parent / "labels",
        parent.parent / "masks",
        parent / "labels",
        dataset_root.parent / "labels",
        dataset_root / "labels",
        dataset_root / "masks",
    ])

    seen: set[Path] = set()
    for d in candidate_dirs:
        resolved = d.resolve() if d.exists() else d
        if resolved in seen or not d.exists() or not d.is_dir():
            continue
        seen.add(resolved)
        for ext in (".png", ".tif", ".tiff"):
            for name in (f"{stem}{ext}", f"{stem}_mask{ext}", f"{stem}_label{ext}"):
                cand = d / name
                if cand.exists() and cand.is_file():
                    return cand
    return None


def summarize_batch_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Build sum/mean/std/median summary grouped by split and condition."""
    if df.empty:
        return pd.DataFrame()

    group_cols = [c for c in ["split", "condition"] if c in df.columns]
    grouped = df.groupby(group_cols, dropna=False)
    summary = grouped.agg(
        n_images=("filename", "count"),
        pred_count_sum=("predicted_count", "sum"),
        pred_count_mean=("predicted_count", "mean"),
        pred_count_std=("predicted_count", "std"),
    )

    if "gt_count" in df.columns and df["gt_count"].notna().any():
        summary["gt_count_sum"] = grouped["gt_count"].sum()
    if "abs_count_error" in df.columns and df["abs_count_error"].notna().any():
        summary["abs_count_error_sum"] = grouped["abs_count_error"].sum()
    if "signed_count_error" in df.columns and df["signed_count_error"].notna().any():
        summary["signed_count_error_sum"] = grouped["signed_count_error"].sum()

    for metric in ["gt_count", "abs_count_error", "object_f1", "foreground_dice"]:
        if metric in df.columns and df[metric].notna().any():
            summary[f"{metric}_mean"] = grouped[metric].mean()
            summary[f"{metric}_std"] = grouped[metric].std()
            summary[f"{metric}_median"] = grouped[metric].median()

    out = summary.reset_index()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(4)
    return out


def run_batch_evaluation(
    image_paths: list[Path],
    dataset_root: Path,
    params: dict[str, float | int],
) -> pd.DataFrame:
    """Run segmentation, counting, and optional GT evaluation across all images."""
    records: list[dict[str, Any]] = []
    total = len(image_paths)
    progress = st.progress(0, text="Running batch evaluation...")

    for idx, path in enumerate(image_paths, start=1):
        arr = load_2d_image(path)
        pred_mask, count = predict_with_pipeline(arr, params)
        split, condition = infer_split_and_condition(path)

        try:
            rel_path = str(path.relative_to(dataset_root))
        except ValueError:
            rel_path = str(path)

        row: dict[str, Any] = {
            "filename": path.name,
            "relative_path": rel_path,
            "split": split,
            "condition": condition,
            "shape": f"{arr.shape[0]}x{arr.shape[1]}",
            "dtype": str(arr.dtype),
            "predicted_count": int(count),
            "sigma": float(params["sigma"]),
            "threshold_scale": float(params["threshold_scale"]),
            "min_size": int(params["min_size"]),
        }

        gt_path = find_matching_gt_mask(path, dataset_root)
        if gt_path is not None:
            gt_mask = load_2d_image(gt_path)
            if gt_mask.shape == pred_mask.shape:
                _, count_err, obj_f1, dice = evaluate_masks(gt_mask, pred_mask)
                gt_count = count_instance_ids(gt_mask)
                row["gt_file"] = gt_path.name
                row["gt_count"] = gt_count
                row["signed_count_error"] = int(count) - int(gt_count)
                row["abs_count_error"] = int(count_err)
                row["object_f1"] = round(float(obj_f1), 4)
                row["foreground_dice"] = round(float(dice), 4)

        records.append(row)
        progress.progress(idx / max(total, 1), text=f"Processed {idx}/{total}: {path.name}")

    progress.empty()
    return pd.DataFrame(records)


# ==============================================================================
# 6. STREAMLIT APP MAIN
# ==============================================================================
def init_session_state() -> None:
    st.session_state.setdefault("single_result", None)
    st.session_state.setdefault("single_params_used", None)
    st.session_state.setdefault("batch_df", None)
    st.session_state.setdefault("batch_params_used", None)
    st.session_state.setdefault("param_sigma", float(DEFAULT_PARAMS["sigma"]))
    st.session_state.setdefault("param_threshold_scale", float(DEFAULT_PARAMS["threshold_scale"]))
    st.session_state.setdefault("param_min_size", int(DEFAULT_PARAMS["min_size"]))


def reset_params_callback() -> None:
    """Update slider session_state keys before widget instantiation on rerun."""
    st.session_state["param_sigma"] = float(DEFAULT_PARAMS["sigma"])
    st.session_state["param_threshold_scale"] = float(DEFAULT_PARAMS["threshold_scale"])
    st.session_state["param_min_size"] = int(DEFAULT_PARAMS["min_size"])


def main() -> None:
    st.set_page_config(page_title="BM058IU - Nuclei Segmentation & Counting", layout="wide")
    inject_pink_theme()
    init_session_state()

    st.title("BM058IU Final Project – Nuclei Segmentation & Counting")
    st.caption(
        "Current mode: "
        + (
            "**Final Pipeline (`newpipeline.py` – Bg Correction + Otsu + Selective RF Watershed)**"
            if USE_FINAL_PIPELINE
            else "**Temporary Baseline (Phase 1)**"
        )
    )

    # --- Sidebar: Pipeline Parameters (Synced with FIXED_CONFIG) ---
    st.sidebar.header("Segmentation Parameters")
    sigma = st.sidebar.slider(
        "Sigma (Gaussian smoothing)",
        min_value=0.0,
        max_value=5.0,
        step=0.1,
        key="param_sigma",
    )
    threshold_scale = st.sidebar.slider(
        "Threshold multiplier",
        min_value=0.3,
        max_value=2.5,
        step=0.05,
        key="param_threshold_scale",
    )
    min_size = st.sidebar.slider(
        "Minimum area (pixels)",
        min_value=1,
        max_value=500,
        step=1,
        key="param_min_size",
    )

    st.sidebar.button(
        "Reset to Frozen Pipeline Defaults",
        on_click=reset_params_callback,
        key="reset_params_btn",
    )

    rf_ok, rf_path = resolve_classifier_status()
    if rf_ok:
        st.sidebar.success(f"RF model loaded: `{rf_path.name}`")
    else:
        st.sidebar.warning("RF model not found; falling back to candidate segmentation.")

    current_params: dict[str, float | int] = {
        "sigma": round(float(sigma), 4),
        "threshold_scale": round(float(threshold_scale), 4),
        "min_size": int(min_size),
    }

    single_outdated = (
        st.session_state["single_result"] is not None
        and st.session_state["single_params_used"] != current_params
    )
    batch_outdated = (
        st.session_state["batch_df"] is not None
        and st.session_state["batch_params_used"] != current_params
    )

    if single_outdated or batch_outdated:
        st.warning(
            "⚠️ **Outdated scores:** Slider parameters have changed since the last run. "
            "Please re-run segmentation or batch evaluation to update counts, masks, and CSV exports."
        )

    st.sidebar.markdown("---")
    st.sidebar.json(current_params)

    tab_single, tab_batch = st.tabs(
        ["1. Single Image Analysis (TIFF)", "2. Batch Evaluation (160 Public Images)"]
    )

    # --------------------------------------------------------------------------
    # TAB 1: SINGLE IMAGE ANALYSIS
    # --------------------------------------------------------------------------
    with tab_single:
        col_up1, col_up2 = st.columns([2, 1])
        with col_up1:
            uploaded_tiff = st.file_uploader(
                "Upload input image (.tif / .tiff, 2D uint16)",
                type=["tif", "tiff"],
                key="tiff_uploader",
            )
        with col_up2:
            uploaded_gt = st.file_uploader(
                "Optional reference mask (.png / .tif)",
                type=["png", "tif", "tiff"],
                key="gt_uploader",
            )

        hk_img_path = find_hello_kitty_image(Path(__file__).parent)
        run_single_btn = render_hello_kitty_action_button(
            img_path=hk_img_path,
            label="Run segmentation & counting",
            disabled=(uploaded_tiff is None),
            width_px=110,
        )

        if uploaded_tiff is not None and run_single_btn:
            img_2d = load_2d_image(uploaded_tiff)
            gt_2d = load_2d_image(uploaded_gt) if uploaded_gt is not None else None
            pred_mask, pred_count = predict_with_pipeline(img_2d, current_params)
            overlay_rgb = create_numbered_overlay(img_2d, pred_mask)

            metrics_dict = None
            if gt_2d is not None and gt_2d.shape == pred_mask.shape:
                _, count_err, obj_f1, dice = evaluate_masks(gt_2d, pred_mask)
                metrics_dict = {
                    "gt_count": count_instance_ids(gt_2d),
                    "abs_count_error": int(count_err),
                    "object_f1": float(obj_f1),
                    "dice": float(dice),
                }

            st.session_state["single_result"] = {
                "filename": uploaded_tiff.name,
                "image": img_2d,
                "gt": gt_2d,
                "mask": pred_mask,
                "count": pred_count,
                "overlay": overlay_rgb,
                "metrics": metrics_dict,
            }
            st.session_state["single_params_used"] = dict(current_params)
            st.rerun()

        res = st.session_state["single_result"]
        if res is not None:
            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Nuclei Count", int(res["count"]))
            m2.metric("Image Shape (H x W)", f"{res['image'].shape[0]} x {res['image'].shape[1]}")
            m3.metric("Data Type", str(res["image"].dtype))

            if res.get("metrics") is not None:
                mt = res["metrics"]
                gm1, gm2, gm3, gm4 = st.columns(4)
                gm1.metric("Reference (GT) Count", mt["gt_count"])
                gm2.metric("Absolute Count Error", mt["abs_count_error"])
                gm3.metric("Object F1 (IoU ≥ 0.5)", f"{mt['object_f1']:.4f}")
                gm4.metric("Foreground Dice", f"{mt['dice']:.4f}")

            dl_col1, dl_col2 = st.columns([1, 3])
            with dl_col1:
                st.download_button(
                    label="Download Mask (PNG)",
                    data=mask_to_download_bytes(res["mask"], fmt="PNG"),
                    file_name=f"{Path(res['filename']).stem}_mask.png",
                    mime="image/png",
                )
            with dl_col2:
                st.download_button(
                    label="Download Mask (TIFF)",
                    data=mask_to_download_bytes(res["mask"], fmt="TIFF"),
                    file_name=f"{Path(res['filename']).stem}_mask.tif",
                    mime="image/tiff",
                )

            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("Input Image")
                st.image(to_display_uint8(res["image"]), width="stretch", clamp=True)
            with c2:
                if res["gt"] is not None:
                    st.subheader("Reference Mask (GT)")
                    st.caption(f"GT objects: {count_instance_ids(res['gt'])}")
                    st.image(mask_to_color_rgb(res["gt"]), width="stretch")
                else:
                    st.subheader("Predicted Label Mask")
                    st.image(mask_to_color_rgb(res["mask"]), width="stretch")
            with c3:
                st.subheader("Numbered Overlay")
                st.image(res["overlay"], width="stretch")

            if res["gt"] is not None:
                st.subheader("Predicted Label Mask")
                st.image(mask_to_color_rgb(res["mask"]), width=360)

            st.markdown("---")
            st.subheader("Selected Pixel Inspector")
            img_h, img_w = res["image"].shape
            px_col1, px_col2, px_col3, px_col4 = st.columns([1, 1, 1, 1])

            with px_col1:
                sel_x = st.number_input(
                    "X coordinate (column)",
                    min_value=0,
                    max_value=max(0, img_w - 1),
                    value=min(img_w // 2, max(0, img_w - 1)),
                    step=1,
                    key="pixel_inspect_x",
                )
            with px_col2:
                sel_y = st.number_input(
                    "Y coordinate (row)",
                    min_value=0,
                    max_value=max(0, img_h - 1),
                    value=min(img_h // 2, max(0, img_h - 1)),
                    step=1,
                    key="pixel_inspect_y",
                )

            raw_val = res["image"][int(sel_y), int(sel_x)]
            mask_id = int(res["mask"][int(sel_y), int(sel_x)])

            with px_col3:
                st.metric("Raw Intensity", f"{raw_val}")
            with px_col4:
                st.metric(
                    "Predicted Mask Label",
                    f"Nucleus #{mask_id}" if mask_id > 0 else "0 (Background)",
                )

    # --------------------------------------------------------------------------
    # TAB 2: BATCH EVALUATION (160 PUBLIC IMAGES)
    # --------------------------------------------------------------------------
    with tab_batch:
        st.write(
            "Enter the folder path containing public images (e.g., `Dataset/train/images` or "
            "`Dataset/validation/images`) to run batch predictions and export CSV files."
        )
        folder_input = st.text_input(
            "Public dataset folder path",
            value="Dataset/validation/images",
        )
        folder_path = Path(folder_input.strip())
        found_files = discover_public_images(folder_path)
        st.info(f"Found **{len(found_files)}** `.tif/.tiff` files in `{folder_path}`.")

        run_batch_btn = st.button(
            "Run Batch Evaluation",
            type="primary",
            disabled=(len(found_files) == 0),
        )

        if run_batch_btn and len(found_files) > 0:
            df_out = run_batch_evaluation(found_files, folder_path, current_params)
            st.session_state["batch_df"] = df_out
            st.session_state["batch_params_used"] = dict(current_params)
            st.rerun()

        batch_df = st.session_state["batch_df"]
        if batch_df is not None:
            st.markdown("---")
            total_pred = int(batch_df["predicted_count"].sum())
            has_gt = "gt_count" in batch_df.columns and batch_df["gt_count"].notna().any()

            if has_gt:
                total_gt = int(batch_df["gt_count"].fillna(0).sum())
                total_abs_err = int(batch_df["abs_count_error"].fillna(0).sum())
                total_signed_err = (
                    int(batch_df["signed_count_error"].fillna(0).sum())
                    if "signed_count_error" in batch_df.columns
                    else total_pred - total_gt
                )

                r1c1, r1c2, r1c3, r1c4 = st.columns(4)
                r1c1.metric("Evaluated Images", len(batch_df))
                r1c2.metric("Total Reference (GT) Nuclei", total_gt)
                r1c3.metric("Total Predicted Nuclei", total_pred)
                r1c4.metric("Total Abs. Count Error", total_abs_err)

                has_metrics = "object_f1" in batch_df.columns and batch_df["object_f1"].notna().any()
                if has_metrics:
                    r2c1, r2c2, r2c3 = st.columns(3)
                    r2c1.metric("Total Signed Count Error", f"{total_signed_err:+d}")
                    r2c2.metric("Mean Object F1", f"{batch_df['object_f1'].mean():.4f}")
                    r2c3.metric("Mean Foreground Dice", f"{batch_df['foreground_dice'].mean():.4f}")
                else:
                    st.metric("Total Signed Count Error", f"{total_signed_err:+d}")
            else:
                b1, b2 = st.columns(2)
                b1.metric("Evaluated Images", len(batch_df))
                b2.metric("Total Predicted Nuclei", total_pred)

            summary_df = summarize_batch_dataframe(batch_df)
            dl_b1, dl_b2 = st.columns(2)
            with dl_b1:
                st.download_button(
                    label="Download Per-Image CSV",
                    data=batch_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                )
            with dl_b2:
                st.download_button(
                    label="Download Summary CSV",
                    data=summary_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="batch_summary.csv",
                    mime="text/csv",
                )

            if not summary_df.empty:
                st.subheader("Summary by Split & Condition")
                st.dataframe(summary_df, width="stretch")

            st.subheader("Per-Image Results")
            st.dataframe(batch_df, width="stretch")


if __name__ == "__main__":
    main()
