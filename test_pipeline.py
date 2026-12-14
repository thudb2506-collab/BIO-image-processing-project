"""Automated sanity checks for BM058IU pipeline and preprocessing requirements."""

from pathlib import Path
import numpy as np
import tifffile
from PIL import Image

from measure_function import measure
from pipeline import FIXED_CONFIG, predict

DATA = Path(__file__).resolve().parent / "Dataset"


def check_mask_contract(image: np.ndarray, mask: np.ndarray, tag: str) -> None:
    """Verify output mask strictly satisfies rubric and measure_function.py rules."""
    assert isinstance(mask, np.ndarray), f"[{tag}] Output must be a numpy ndarray."
    assert mask.ndim == 2, f"[{tag}] Expected 2D mask, got {mask.ndim}D."
    assert mask.shape == image.shape, f"[{tag}] Shape mismatch: {mask.shape} != {image.shape}."
    assert np.issubdtype(mask.dtype, np.integer), f"[{tag}] Mask dtype must be integer, got {mask.dtype}."
    assert int(mask.min()) >= 0, f"[{tag}] Mask contains negative values (min={mask.min()})."


def main() -> None:
    print("Running BM058IU pipeline verification...")
    print(f"Active FIXED_CONFIG: {FIXED_CONFIG}\n")

    # 1. Check Clean (A) and Altered (B) validation scenes with the exact same predict(image) call
    val_labels = sorted((DATA / "validation" / "labels").glob("*.png"))
    assert len(val_labels) == 20, f"Expected 20 validation scenes, found {len(val_labels)}."

    sample_case = val_labels[0].stem
    ref = np.asarray(Image.open(val_labels[0]))

    for cond in ("A", "B"):
        img = tifffile.imread(DATA / "validation" / "images" / cond / f"{sample_case}.tif")
        pred = predict(img)
        check_mask_contract(img, pred, f"{sample_case}-{cond}")

        # Verify unchanged measure_function.py runs without ValueError
        pred_count, err, f1, dice = measure(ref, pred)
        assert 0.0 <= f1 <= 1.0 and 0.0 <= dice <= 1.0, f"[{cond}] Scores out of [0, 1] range."
        print(
            f"[PASS] {sample_case} Condition {cond}: "
            f"count={pred_count}, abs_err={err}, F1={f1:.4f}, Dice={dice:.4f}"
        )

    # 2. Check reproducibility (same image -> identical output mask)
    img_b = tifffile.imread(DATA / "validation" / "images" / "B" / f"{sample_case}.tif")
    pred_1 = predict(img_b)
    pred_2 = predict(img_b)
    assert np.array_equal(pred_1, pred_2), "Pipeline is not deterministic!"
    print("[PASS] Deterministic output verified (reproducible fixed settings).")

    # 3. Check unseen synthetic images & edge cases (no filename or reference dependency)
    blank = np.zeros((256, 256), dtype=np.uint16)
    pred_blank = predict(blank)
    check_mask_contract(blank, pred_blank, "blank")
    assert int(pred_blank.max()) == 0, "Blank image should predict 0 nuclei."
    print("[PASS] Edge case (blank all-zero image) handled safely.")

    # Synthetic image with a single bright circular nucleus (unseen dimensions)
    yy, xx = np.ogrid[:128, :128]
    synth = np.full((128, 128), 100, dtype=np.uint16)
    synth[(yy - 64) ** 2 + (xx - 64) ** 2 <= 10 ** 2] = 2500
    pred_synth = predict(synth)
    check_mask_contract(synth, pred_synth, "synthetic-unseen")
    assert int(pred_synth.max()) == 1, f"Expected 1 synthetic nucleus, got {pred_synth.max()}."
    print("[PASS] Unseen synthetic image predicted without manual edits or filename lookup.")

    print("\nALL TECHNICAL CHECKS PASSED!")


if __name__ == "__main__":
    main()