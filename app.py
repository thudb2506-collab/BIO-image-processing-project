"""Small Streamlit example for the public synthetic nuclei dataset.

Run from the final-project folder:
    python -m streamlit run BM058IU_Project_Baseline_App.py
"""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from measure_function import measure
import streamlit as st
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.color import label2rgb
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects


DATA = Path(__file__).resolve().parent / "Dataset"


def predict_baseline(image, sigma=0.0, threshold_scale=1.0, min_size=30):
    """Return an instance-label mask, object count, and applied threshold."""
    # Smooth in floating point to preserve fractional intensities.
    # With sigma=0, use the original array to reproduce the original baseline.
    smoothed = ndi.gaussian_filter(image.astype(float), sigma) if sigma > 0 else image
    # Otsu is calculated for each image; the multiplier stays fixed across images.
    threshold = threshold_scale * threshold_otsu(smoothed)
    foreground = smoothed > threshold  # Select bright nucleus pixels.
    # Remove connected regions with fewer than min_size pixels.
    foreground = remove_small_objects(foreground, min_size=min_size)
    labels, count = ndi.label(foreground)  # 0 = background; positive IDs = objects.
    return labels.astype(np.uint16), int(count), float(threshold)


def numbered_overlay(display, labels):
    """Colour each predicted nucleus on the input and write its ID at its centre."""
    overlay = label2rgb(labels, image=display, bg_label=0, alpha=0.40)
    picture = Image.fromarray((overlay * 255).astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    for obj in regionprops(labels):
        row, col = obj.centroid
        draw.text((col - 6, row - 6), str(obj.label), fill=(255, 255, 255))
    return picture


st.title("Nuclei segmentation baseline")
st.write("A small example of the input and output format for the final project.")
st.caption("Select a public scene to inspect predictions and reference scores.")

split = st.selectbox("Dataset split", ["train", "validation"])
cases = sorted(path.stem for path in (DATA / split / "labels").glob("*.png"))
case = st.selectbox("Scene", cases)
condition = st.selectbox("Sample image condition (A: clean, B: altered)", ["A", "B"])
uploaded = st.file_uploader("Or upload a grayscale TIFF", type=["tif", "tiff"])
sigma = st.slider("Gaussian smoothing sigma (pixels)", 0.0, 3.0, 0.0, 0.25)
threshold_scale = st.slider("Threshold multiplier (times Otsu)", 0.5, 1.5, 1.0, 0.05)
min_size = st.slider("Minimum object size (pixels)", 0, 150, 30, 5)

if uploaded is None:
    path = DATA / split / "images" / condition / f"{case}.tif"
    image = tifffile.imread(path)
    st.caption(f"Sample: {path.relative_to(DATA)}")
else:
    image = tifffile.imread(uploaded)
    st.caption(f"Uploaded: {uploaded.name}")

if image.ndim != 2:
    st.error("Please upload a single-channel, two-dimensional TIFF image.")
    st.stop()

labels, count, threshold = predict_baseline(image, sigma, threshold_scale, min_size)
display = np.clip(image.astype(np.float32) / max(float(np.percentile(image, 99.5)), 1.0), 0, 1)
coloured = label2rgb(labels, bg_label=0, bg_color=(0, 0, 0))
overlay = numbered_overlay(display, labels)

st.metric("Predicted nucleus count", count)
st.caption(f"Applied threshold: {threshold:.1f} ({threshold_scale:.2f} times Otsu) in stored TIFF intensity units. Display scaling does not change the TIFF or the prediction.")

left, middle, right = st.columns(3)
left.image(display, caption="Input TIFF (display scaled)", clamp=True, width="stretch")
middle.image(coloured, caption="Instance-label mask (colours show different IDs)", clamp=True, width="stretch")
right.image(overlay, caption="Numbered overlay on the input", width="stretch")

png = BytesIO()
Image.fromarray(labels).save(png, format="PNG")
st.download_button(
    "Download instance-label PNG",
    png.getvalue(),
    file_name="baseline_instance_labels.png",
    mime="image/png",
)
st.caption("This is a starting baseline: touching nuclei may be merged into one ID, and faint nuclei may be missed.")


st.subheader("Selected image scores")
if uploaded is None:
    # The clean and altered versions share the same reference label mask.
    reference = np.asarray(Image.open(DATA / split / "labels" / f"{case}.png"))
    _, count_error, object_f1, dice = measure(reference, labels)
    st.dataframe(pd.DataFrame([{
        "Scene": case, "Condition": condition,
        "Reference count": np.count_nonzero(np.unique(reference)),
        "Predicted count": count, "Count error": count_error,
        "Object F1": object_f1, "Foreground Dice": dice,
    }]), hide_index=True)
else:
    st.info("An uploaded image needs a matching reference mask to calculate scores. Only its predictions are shown here.")

st.subheader("Public dataset evaluation")
st.write("Evaluate all 80 public scenes in both conditions (160 images). The same smoothing sigma, threshold multiplier, and minimum object size are used for every image.")
if st.button("Evaluate all public images"):
    records = []
    progress = st.progress(0)
    for dataset_split in ("train", "validation"):
        for label_path in sorted((DATA / dataset_split / "labels").glob("*.png")):
            reference = np.asarray(Image.open(label_path))
            for image_condition in ("A", "B"):
                image_path = DATA / dataset_split / "images" / image_condition / f"{label_path.stem}.tif"
                current = tifffile.imread(image_path)
                prediction, _, _ = predict_baseline(current, sigma, threshold_scale, min_size)
                predicted_count, error, f1, dice = measure(reference, prediction)
                records.append({
                    "Split": dataset_split, "Condition": image_condition,
                    "Scene": label_path.stem,
                    "Reference count": int(np.count_nonzero(np.unique(reference))),
                    "Predicted count": predicted_count,
                    "Sigma": sigma, "Threshold multiplier": threshold_scale, "Minimum area": min_size,
                    "Count error": error, "Object F1": f1, "Foreground Dice": dice,
                })
                progress.progress(len(records) / 160)
    # Keep the settings with the scores so later slider changes cannot mislabel them.
    st.session_state["dataset_evaluation_with_reference_counts"] = ((sigma, threshold_scale, min_size), pd.DataFrame(records))

if "dataset_evaluation_with_reference_counts" in st.session_state:
    evaluated_settings, results = st.session_state["dataset_evaluation_with_reference_counts"]
    st.caption(f"Evaluated settings: sigma={evaluated_settings[0]}, threshold multiplier={evaluated_settings[1]}, minimum area={evaluated_settings[2]} pixels.")
    if evaluated_settings != (sigma, threshold_scale, min_size):
        st.warning("The settings have changed. Run evaluation again to update these scores.")
    summary = results.groupby(["Split", "Condition"], as_index=False).agg(
        Images=("Scene", "count"),
        **{"Total reference count": ("Reference count", "sum"),
           "Total predicted count": ("Predicted count", "sum"),
           "Total absolute count error": ("Count error", "sum"),
           "Mean object F1": ("Object F1", "mean"),
           "Mean foreground Dice": ("Foreground Dice", "mean")})
    st.dataframe(summary, hide_index=True)
    st.caption("Counts are totals within each split and condition. Total absolute count error sums the errors of individual images; overcounts and undercounts do not cancel. F1 and Dice are mean image scores.")
    with st.expander("Scores for every image"):
        st.dataframe(results, hide_index=True)
    st.download_button("Download image scores (CSV)", results.to_csv(index=False),
                       "baseline_public_scores.csv", "text/csv")
