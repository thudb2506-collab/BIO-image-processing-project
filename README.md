# 2D Microscopy Nuclei Segmentation and Counting

**Course:** BM058IU – Biomedical Image Processing  
**Institution:** Department of Biomedical Engineering, International University – VNU-HCM  

A classical image-processing and machine-learning pipeline for automated 2D nuclei segmentation and counting across both clean (**Condition A**) and degraded (**Condition B**: uneven illumination + speck noise) fluorescence microscopy images, wrapped in an interactive Streamlit web application.

---

## 1. Project Overview & Constraints

* **Input:** 16-bit grayscale (`uint16`) 2D microscopy images (`520 × 696` px, intensity range `0–4095`).
* **Dataset Split:**
  * **Training:** 60 scenes (120 images; 5,193 reference nuclei per condition).
  * **Validation:** 20 scenes (40 images; 1,787 reference nuclei per condition).
  * **Evaluation:** Evaluated with the unmodified `measure_function.py` across 6 metrics (`Image Count`, `Total Ref Count`, `Total Pred Count`, `Summed Abs Count Error`, `Mean Object F1 @ IoU >= 0.5`, and `Mean Foreground Dice`).
* **Core Design Rules:**
  * Strictly classical image processing (`scikit-image`, `scipy`) paired with a `scikit-learn` Random Forest classifier—**no deep learning or pretrained neural networks**.
  * A **single frozen configuration (`FIXED_CONFIG`)** is applied identically to both Condition A and Condition B with no condition-specific branches or filename heuristics.

---

## 2. Repository Structure

```text
BIO-image-processing-project/
├── .streamlit/
│   └── config.toml                # Locks consistent light UI theme across browsers
├── Dataset/                       # Public train and validation microscopy images & masks
├── maincode.py                    # Streamlit web application (Single-image & Batch evaluation)
├── pipeline.py                    # End-to-end predict(image) pipeline & RF-gated selective watershed
├── preprocess.py                  # Classical preprocessing and unsplit candidate extraction
├── train nuclei_clf.joblib.py     # Training script for the Random Forest clump classifier
├── nuclei_clf.joblib              # Pretrained scikit-learn Random Forest model
├── measure_function.py            # Official evaluation metrics module
├── hello_kitty.png                # UI graphic asset for the Streamlit app
└── README.md
```

---

## 3. Methodology

The inference pipeline (`predict(image)` in `pipeline.py`) operates in two stages under `FIXED_CONFIG`:

### Stage 1: Classical Preprocessing & Candidate Extraction (`preprocess.py`)
1. Cast `uint16` input to `float32` to avoid unsigned underflow during subtraction.
2. Apply a **3 × 3 median filter** to remove isolated speck noise (Condition B) while preserving nuclear boundaries.
3. Estimate slow illumination drift using a wide Gaussian blur (`bg_sigma = 35.0`), subtract it from the median-filtered image, and clip negative values to `0`.
4. Apply light Gaussian smoothing (`sigma = 1.0`), safeguard blank images (`max - min < 1e-6`), and binarize with scaled Otsu thresholding (`threshold_scale = 0.55`).
5. Fill enclosed dark holes (`binary_fill_holes`), discard fragments smaller than `min_size = 15` pixels, and label connected components without watershed splitting.

### Stage 2: Random Forest Clump Detection & Selective Local Watershed (`pipeline.py`)
1. Extract **9 purely morphological features** per candidate region via `skimage.measure.regionprops`:
   * `area`, `perimeter`, `solidity`, `eccentricity`, `extent`, `axis_major_length`, `axis_minor_length`, `circularity` $= 4\pi A / (P^2 + 10^{-6})$, and `aspect_ratio` $= L_{\text{maj}} / (L_{\text{min}} + 10^{-6})$.
   * *Intensity features are deliberately excluded so illumination shifts in Condition B cannot bias classification.*
2. A **Random Forest classifier** (`n_estimators=150`, `max_depth=12`, `min_samples_leaf=3`, `class_weight="balanced"`, `random_state=42`) trained on 8,917 unsplit training components (7,729 single nuclei [86.7%] vs. 1,188 merged clumps [13.3%]; 5-fold CV `F1 = 0.9937`) predicts whether each region is a single nucleus (`0`) or a merged clump (`1`).
3. **Selective Splitting:**
   * Predicted single nuclei (`0`) are copied directly to the output mask without watershed.
   * Predicted clumps (`1`) are cropped with a 1-pixel zero-padding border, transformed via smoothed Euclidean Distance Transform (`dist_sigma = 1.0`), seeded with `h_maxima(h = 1.0)`, and split by local marker-controlled watershed. Sub-regions `< 15` px are discarded, with a fallback preserving the original component if no valid marker survives.

### Frozen Configuration (`FIXED_CONFIG`)

| Parameter | Value | Role |
| :--- | :---: | :--- |
| `median_size` | `3` | Suppresses isolated speck noise without shrinking nuclei |
| `bg_sigma` | `35.0` | Models uneven background illumination larger than nuclei |
| `sigma` | `1.0` | Light Gaussian smoothing prior to Otsu thresholding |
| `threshold_scale` | `0.55` | Recovers dim nuclei after background subtraction |
| `fill_holes` | `True` | Closes dark internal cavities before distance transform |
| `min_size` | `15` | Retains small nuclei while filtering tiny fragments |
| `use_watershed` | `True` | Enables local marker-controlled splitting on merged clumps |
| `dist_sigma` | `1.0` | Smooths distance map to prevent spurious local maxima |
| `h_max` | `1.0` | Balances clump separation against over-splitting |
| `use_classifier` | `True` | Gates local watershed using `nuclei_clf.joblib` |

---

## 4. Validation Results & Ablation Study

Evaluated on the full public validation split (**20 Condition A** + **20 Condition B** scenes; **Total Reference = 1,787** nuclei per condition):

| Pipeline Configuration | Cond. A Pred | Cond. A Abs Err | Cond. A Mean F1 | Cond. A Mean Dice | Cond. B Pred | Cond. B Abs Err | Cond. B Mean F1 | Cond. B Mean Dice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Supplied Baseline (`k=1.0`, `min_size=30`) | 1,559 | 228 | 0.8493 | 0.9305 | 1,441 | 346 | 0.7733 | 0.8507 |
| Preprocessing Only (`WS=Off`, `k=0.55`) | 1,564 | 223 | 0.8901 | 0.9559 | 1,505 | 282 | 0.8287 | 0.9236 |
| Blind Watershed (`h=1.0`, `CLF=Off`) | 1,757 | 30 | 0.9841 | 0.9559 | 1,722 | 65 | 0.9447 | 0.9236 |
| Selective Watershed (`h=2.0`, `CLF=On`) | 1,708 | 79 | 0.9658 | 0.9559 | 1,666 | 121 | 0.9182 | 0.9236 |
| **Final Selective Watershed (`h=1.0`, `CLF=On`)** | **1,757** | **30** | **0.9841** | **0.9559** | **1,721** | **66** | **0.9454** | **0.9236** |

**Key Takeaways:**
* Compared with the supplied baseline, the final pipeline cuts summed absolute count error by **86.8%** on Condition A (`228 → 30`) and **80.9%** on Condition B (`346 → 66`), lifting Mean F1 to **0.9841 (A)** and **0.9454 (B)**.
* Enabling marker-controlled watershed drives the primary F1 jump (`+0.0940` on A; `+0.1167` on B). Because `dist_sigma = 1.0` and `h_max = 1.0` already suppress most over-splitting on single nuclei, gating with the Random Forest yields a modest validation margin (`+0.0007` F1 on B, tied on A) while avoiding watershed computation on ~86.7% of candidate objects and guarding irregular single nuclei on unseen noisy scenes.
* **Known Limitations:** Remaining errors are exclusively undercounts (`Ref - Pred == Summed Abs Err`), caused by extremely faint nuclei missed at thresholding or tightly fused clumps that form only a single peak at `h_max = 1.0`.

---

## 5. Installation & Usage

### Prerequisites
Python 3.10–3.12 is recommended. Install the required dependencies (`scikit-learn==1.6.1` is pinned for compatibility with `nuclei_clf.joblib`):

```bash
pip install numpy pandas scipy scikit-image scikit-learn==1.6.1 joblib tifffile pillow streamlit
```

### Run the Streamlit Application
From the repository root directory:

```bash
python -m streamlit run maincode.py
```

The application provides:
* **Single Image Inspection:** Upload a `.tif`/`.tiff` image (and optional ground-truth mask), run segmentation under `FIXED_CONFIG` or interactive test sliders, inspect numbered overlays, and export predicted label masks (`.png` / `.tiff`).
* **Batch Evaluation:** Point to a dataset folder (e.g., `Dataset/validation/images`) to run batch inference and export evaluation CSV reports.

### Programmatic Inference
```python
import tifffile
from pipeline import predict

image = tifffile.imread("Dataset/validation/images/example.tif")
label_mask = predict(image)  # returns 2D uint16 instance label mask
```

### Retraining the Clump Classifier
To regenerate `nuclei_clf.joblib` from the public training split:

```bash
python "train nuclei_clf.joblib.py"
```

---

## 6. Contributors

* **Đặng Bảo Thư_BEBEIU24081** ([@thudb2506-collab](https://github.com/thudb2506-collab))
* **Lê Hoàng Tuyết Linh_BEBEIU24043** ([@lhtlinhBME](https://github.com/lhtlinhBME))
* **Vũ Mai Lâm_BEBEIU24041** ([@mlam2006](https://github.com/mlam2006))

---

## 7. References

1. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-9, no. 1, pp. 62–66, 1979.
2. L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.
3. J. Cheng and J. C. Rajapakse, "Segmentation of clustered nuclei with shape markers and marking function," *IEEE Trans. Biomed. Eng.*, vol. 56, no. 3, pp. 741–748, 2009.
4. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
5. S. van der Walt et al., "scikit-image: Image processing in Python," *PeerJ*, vol. 2, e453, 2014.
