"""Score predicted YOLO boxes against ground truth (class-agnostic, no confidences needed).

Matching: all GT/pred pairs with IoU >= threshold are matched greedily, highest IoU first, one-to-one.
    TP = matched preds, FP = unmatched preds, FN = unmatched GT
    precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = harmonic mean, mean IoU = average IoU of the TP matches
The prediction files have no confidence scores, so mAP can't be computed; these are single-operating-point metrics.
"""
import os

IOU_THRESH = 0.5


def read_boxes(path):
    """YOLO lines 'cls cx cy w h [conf]' (normalized) -> list of (cx, cy, w, h). Missing file = no boxes."""
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [tuple(float(v) for v in p[1:5]) for p in (line.split() for line in f) if len(p) >= 5]


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(gt, pred, thresh=IOU_THRESH):
    """Return (tp, fp, fn, list of matched IoUs)."""
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, ious = set(), set(), []
    for v, i, j in pairs:
        if v < thresh:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i), used_p.add(j), ious.append(v)
    return len(ious), len(pred) - len(ious), len(gt) - len(ious), ious


def summarize(tp, fp, fn, ious):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r, 'f1': f1,
            'mean_iou': sum(ious) / len(ious) if ious else 0.0}
