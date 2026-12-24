BM058IU nuclei project: synthetic image data

This is a new, fully synthetic dataset. It is separate from the earlier BBBC006 pilot. Each nucleus was drawn with its own integer instance ID before the images were altered. The reference_count column in manifest.csv is the number of positive IDs in the matching label PNG, so the two agree exactly by construction. The images are for developing and comparing image-processing methods; they are not clinical microscopy data.

Folder layout
  train/images/A and B, train/labels
  validation/images/A and B, validation/labels

There are 60 training scenes and 20 validation scenes. Each case has two 520 x 696 grayscale uint16 TIFF files (stored values 0 to 4095) and one uint8 PNG label mask. A is the clean synthetic image; B is the same scene after combined image degradation. Compare the pair to infer what changed. The same label mask applies to both conditions. In the mask, 0 means background and each positive value identifies one nucleus. The manifest gives the exact instance count for each public case. Train and validation scenes are independently generated. Another 20 test scenes and their labels are held by the instructor.

Example, run from the Dataset folder:
  import tifffile
  import numpy as np
  from PIL import Image
  image = tifffile.imread('train/images/A/tr01.tif')
  labels = np.asarray(Image.open('train/labels/tr01.png'))
  print(image.shape, image.dtype, image.min(), image.max())
  print(np.count_nonzero(np.unique(labels)))

Use train to fit a model and validation to choose parameters. Do not convert the stored TIFF to 8-bit for analysis; display scaling in a plot is separate from changing pixel values. Do not train on validation labels. The baseline notebook in the parent folder, BM058IU_Project_Dataset_and_Baseline.ipynb, imports measure() from measure_function.py and shows the baseline validation scores. The same function will score the test scenes.

Scores and leaderboard rank are for feedback only and carry no marks.
