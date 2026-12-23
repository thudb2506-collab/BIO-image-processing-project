"""Shared course evaluator. Keep unchanged when reporting validation scores.

measure(reference, predicted) takes two 2D instance-label arrays:
0 = background; each positive integer identifies one nucleus.
Returns: predicted count, absolute count error, object F1, foreground Dice.
Official assessment uses the instructor's independently retained evaluator.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import relabel_sequential

def measure(reference, predicted):
    # Course scorer: the same function scores the private test scenes.
    reference, predicted = np.asarray(reference), np.asarray(predicted)
    if predicted.shape != reference.shape:
        raise ValueError(f'Mask shape {predicted.shape} differs from reference {reference.shape}')
    if not np.issubdtype(predicted.dtype, np.integer) or predicted.min() < 0:
        raise ValueError('The mask must hold non-negative integer IDs (0 = background)')
    # Renumber IDs as 1, 2, 3, ... so gaps in the numbering do not change the score.
    reference = relabel_sequential(reference.astype(np.int64))[0]
    predicted = relabel_sequential(predicted.astype(np.int64))[0]

    # Compare individual IDs with one-to-one IoU matches.
    n_ref, n_pred = int(reference.max()), int(predicted.max())
    intersections = np.bincount(
        (reference * (n_pred + 1) + predicted).ravel(),
        minlength=(n_ref + 1) * (n_pred + 1),
    ).reshape(n_ref + 1, n_pred + 1)
    ref_area = intersections.sum(axis=1)[1:, None]
    pred_area = intersections.sum(axis=0)[None, 1:]
    overlap = intersections[1:, 1:]
    union = ref_area + pred_area - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap, dtype=float), where=union > 0)

    if n_ref and n_pred:
        # Eligible matches have IoU >= 0.5; maximize their number.
        eligible = iou >= 0.5
        score = eligible.astype(float) + iou * 1e-4
        rows, cols = linear_sum_assignment(score, maximize=True)
        true_positives = int(eligible[rows, cols].sum())
    else:
        true_positives = 0
    object_f1 = 2 * true_positives / (n_ref + n_pred) if n_ref + n_pred else 1.0

    ref_fg, pred_fg = reference > 0, predicted > 0
    total_fg = int(ref_fg.sum() + pred_fg.sum())
    dice = 2 * int(np.logical_and(ref_fg, pred_fg).sum()) / total_fg if total_fg else 1.0
    return n_pred, abs(n_pred - n_ref), object_f1, dice
