"""Parameter tuning on train set, validation ablation study (Task 2), and report figure export."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import label2rgb
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects

# Add project root to sys.path so preprocess.py and measure_function.py can be imported
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from measure_function import measure
from preprocess import DEFAULT_PREPROCESS_CONFIG, segment_candidates

DATA = ROOT / "Dataset"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def predict_baseline_orig(
    image: np.ndarray, sigma: float = 0.0, threshold_scale: float = 1.0, min_size: int = 30
) -> np.ndarray:
    """Exact reproduction of the supplied course baseline."""
    smoothed = ndi.gaussian_filter(image.astype(float), sigma) if sigma > 0 else image
    threshold = threshold_scale * threshold_otsu(smoothed)
    foreground = smoothed > threshold
    try:
        foreground = remove_small_objects(foreground, max_size=min_size - 1)
    except TypeError:
        foreground = remove_small_objects(foreground, min_size=min_size)
    labels, _ = ndi.label(foreground)
    return labels.astype(np.uint16)


def evaluate_split(split: str, predict_fn, method_name: str) -> pd.DataFrame:
    """Evaluate a segmentation function across all scenes in both conditions (A and B)."""
    records = []
    label_paths = sorted((DATA / split / "labels").glob("*.png"))
    for label_path in label_paths:
        case = label_path.stem
        reference = np.asarray(Image.open(label_path))
        ref_count = int(np.count_nonzero(np.unique(reference)))
        for cond in ("A", "B"):
            img_path = DATA / split / "images" / cond / f"{case}.tif"
            image = tifffile.imread(img_path)
            pred = predict_fn(image)
            pred_count, count_err, obj_f1, dice = measure(reference, pred)
            records.append(
                {
                    "Method": method_name,
                    "Split": split,
                    "Condition": cond,
                    "Scene": case,
                    "Reference_count": ref_count,
                    "Predicted_count": pred_count,
                    "Abs_count_error": count_err,
                    "Object_F1": obj_f1,
                    "Foreground_Dice": dice,
                }
            )
    return pd.DataFrame(records)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the six evaluation metrics required by the BM058IU rubric."""
    summary = df.groupby(["Method", "Split", "Condition"], as_index=False).agg(
        Images=("Scene", "count"),
        Total_reference_count=("Reference_count", "sum"),
        Total_predicted_count=("Predicted_count", "sum"),
        Summed_abs_count_error=("Abs_count_error", "sum"),
        Mean_object_F1=("Object_F1", "mean"),
        Mean_foreground_Dice=("Foreground_Dice", "mean"),
    )
    return summary


def tune_on_train() -> dict:
    """Grid-search key preprocessing hyperparameters on Dataset/train only."""
    print("=== 1. Tuning preprocessing parameters on Dataset/train (A & B) ===")
    best_score = -1.0
    best_cfg = dict(DEFAULT_PREPROCESS_CONFIG)

    # Use the first 20 training scenes for fast grid search
    train_labels = sorted((DATA / "train" / "labels").glob("*.png"))[:20]

    for bg_sigma in [25.0, 35.0, 45.0]:
        for threshold_scale in [0.9, 1.0, 1.1]:
            for h_max in [1.5, 2.0, 2.5]:
                cfg = {
                    **DEFAULT_PREPROCESS_CONFIG,
                    "bg_sigma": bg_sigma,
                    "threshold_scale": threshold_scale,
                    "h_max": h_max,
                }
                f1_list = []
                for lp in train_labels:
                    ref = np.asarray(Image.open(lp))
                    for cond in ("A", "B"):
                        img = tifffile.imread(DATA / "train" / "images" / cond / f"{lp.stem}.tif")
                        pred = segment_candidates(img, cfg)
                        _, _, f1, _ = measure(ref, pred)
                        f1_list.append(f1)
                mean_f1 = float(np.mean(f1_list))
                print(
                    f"bg_sigma={bg_sigma:4.1f}, threshold_scale={threshold_scale:3.1f}, "
                    f"h_max={h_max:3.1f} -> Mean Object F1 = {mean_f1:.4f}"
                )
                if mean_f1 > best_score:
                    best_score = mean_f1
                    best_cfg = cfg

    print(f"\nBest Train Config (Mean Object F1 = {best_score:.4f}): {best_cfg}\n")
    return best_cfg


def save_report_figures(best_cfg: dict, val_full_df: pd.DataFrame) -> None:
    """Export 300-dpi visual comparisons for the four-page conference report."""
    # Figure 1: Step-by-step ablation on Condition B (altered illumination & noise)
    sample_case = "va01"
    img_b = tifffile.imread(DATA / "validation" / "images" / "B" / f"{sample_case}.tif")
    ref = np.asarray(Image.open(DATA / "validation" / "labels" / f"{sample_case}.png"))
    base_b = predict_baseline_orig(img_b)
    no_ws_b = segment_candidates(img_b, {**best_cfg, "use_watershed": False})
    full_b = segment_candidates(img_b, {**best_cfg, "use_watershed": True})

    disp_b = np.clip(img_b.astype(np.float32) / max(float(np.percentile(img_b, 99.5)), 1.0), 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=300)
    axes[0].imshow(disp_b, cmap="gray")
    axes[0].set_title(f"(a) Altered Input B ({sample_case})")
    axes[1].imshow(label2rgb(base_b, bg_label=0, bg_color=(0, 0, 0)))
    axes[1].set_title(f"(b) Baseline (F1={measure(ref, base_b)[2]:.3f})")
    axes[2].imshow(label2rgb(no_ws_b, bg_label=0, bg_color=(0, 0, 0)))
    axes[2].set_title(f"(c) +Median & BG Corr (F1={measure(ref, no_ws_b)[2]:.3f})")
    axes[3].imshow(label2rgb(full_b, bg_label=0, bg_color=(0, 0, 0)))
    axes[3].set_title(f"(d) +Watershed (F1={measure(ref, full_b)[2]:.3f})")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_preprocess_ablation.png", dpi=300)
    plt.close(fig)

    # Figure 2: Best vs. worst validation scene under Condition B for error analysis
    val_b = val_full_df[val_full_df["Condition"] == "B"].sort_values("Object_F1")
    worst_case = val_b.iloc[0]["Scene"]
    best_case = val_b.iloc[-1]["Scene"]

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=300)
    for row, (case_id, tag) in enumerate([(best_case, "Success"), (worst_case, "Remaining Error")]):
        im = tifffile.imread(DATA / "validation" / "images" / "B" / f"{case_id}.tif")
        rf = np.asarray(Image.open(DATA / "validation" / "labels" / f"{case_id}.png"))
        pr = segment_candidates(im, best_cfg)
        disp = np.clip(im.astype(np.float32) / max(float(np.percentile(im, 99.5)), 1.0), 0, 1)
        _, err, f1, _ = measure(rf, pr)

        axes[row, 0].imshow(disp, cmap="gray")
        axes[row, 0].set_title(f"{tag} ({case_id} - Condition B): Input")
        axes[row, 1].imshow(label2rgb(rf, bg_label=0, bg_color=(0, 0, 0)))
        axes[row, 1].set_title(f"Reference ({np.count_nonzero(np.unique(rf))} nuclei)")
        axes[row, 2].imshow(label2rgb(pr, bg_label=0, bg_color=(0, 0, 0)))
        axes[row, 2].set_title(f"Predicted ({pr.max()} | F1={f1:.3f}, Err={err})")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_preprocess_success_failure.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    best_cfg = tune_on_train()

    print("=== 2. Evaluating on Dataset/validation (20 A + 20 B) ===")
    df_base = evaluate_split("validation", predict_baseline_orig, "1_Baseline")
    df_nows = evaluate_split(
        "validation",
        lambda im: segment_candidates(im, {**best_cfg, "use_watershed": False}),
        "2_Preprocess_NoWatershed",
    )
    df_full = evaluate_split(
        "validation",
        lambda im: segment_candidates(im, {**best_cfg, "use_watershed": True}),
        "3_Preprocess_Full",
    )

    all_val = pd.concat([df_base, df_nows, df_full], ignore_index=True)
    summary = summarize_results(all_val)

    print(summary.to_string(index=False))
    all_val.to_csv(RESULTS_DIR / "preprocess_validation_per_image.csv", index=False)
    summary.to_csv(RESULTS_DIR / "preprocess_validation_summary.csv", index=False)

    save_report_figures(best_cfg, df_full)
    print("\nSaved CSV tables and 300-dpi report figures to results/ directory.")