"""Evaluation: inference, image scores, metrics (AUROC, PRO) and the threshold.

We never use the test set to tune anything: the threshold only comes from
the good validation images.
"""

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, label as connected_components
from scipy.stats import norm
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support, roc_auc_score


# Inference: reconstruction, anomaly map, image score

@torch.no_grad()
def predict(models, model_type, images_uint8, device, batch_size=16, keep_recons=True):
    """Runs a trained system on images (N, H, W, 3) uint8.

    Returns
      recons : float32 (N, H, W, 3) between 0 and 1, or None if keep_recons=False
               (when we only need the anomaly maps we skip the copy from GPU to RAM)
      amaps  : float32 (N, H, W) anomaly map per pixel
               'ae'    -> squared reconstruction error, mean over RGB
               'draem' -> defect probability given by the U-Net
    """
    models.eval()     # BatchNorm uses its saved statistics, so each image is scored on its own
    recons, amaps = [], []
    for i in range(0, len(images_uint8), batch_size):
        x = torch.from_numpy(images_uint8[i:i + batch_size]).permute(0, 3, 1, 2).float().div(255.0).to(device)
        recon = models['recon'](x)
        if model_type == 'ae':
            amap = ((x - recon) ** 2).mean(dim=1)
        else:
            amap = torch.sigmoid(models['disc'](torch.cat([x, recon], dim=1)))[:, 0]
        if keep_recons:
            recons.append(recon.permute(0, 2, 3, 1).cpu().numpy())
        amaps.append(amap.cpu().numpy())
    return (np.concatenate(recons) if keep_recons else None), np.concatenate(amaps)


def image_scores(amaps, sigma):
    """Image score = max of the anomaly map after a gaussian blur.
    We blur first because the max of the raw map can come from one noisy pixel.
    After the blur, only a whole region of high values gives a high score."""
    return np.array([gaussian_filter(m, sigma=sigma).max() for m in amaps])


# Metrics: AUROC (image + pixel) and PRO

def compute_pro(amaps, masks, fpr_limit=0.3, n_thresholds=300):
    """PRO (Per-Region Overlap): area under the PRO vs FPR curve up to `fpr_limit`,
    divided by `fpr_limit` so a perfect detector gets 1.

    For a threshold t (pixels with a score > t are predicted as defect):
      FPR(t) = share of good pixels predicted as defect
      PRO(t) = for each real defect region (connected component), the share of it
               that is detected, then the mean over all regions.
    We use PRO on top of pixel AUROC because pixel AUROC mostly depends on the big
    defects (they have more pixels). In PRO each region counts the same, so missing
    a small defect costs as much as missing a big one.

    The scores are sorted once and each threshold is then a binary search
    (no loop over thresholds x images).
    """
    masks = masks > 0.5
    neg_sorted = np.sort(amaps[~masks])                        # scores of all the good pixels
    region_sorted = []                                         # sorted scores of each defect region
    for amap, mask in zip(amaps, masks):
        labeled, n_regions = connected_components(mask)
        for r in range(1, n_regions + 1):
            region_sorted.append(np.sort(amap[labeled == r]))
    if len(region_sorted) == 0 or len(neg_sorted) == 0:
        return float('nan')

    # thresholds = quantiles of the good pixel scores, so we get FPRs evenly spread between 0 and fpr_limit
    target_fpr = np.linspace(0.0, fpr_limit, n_thresholds)
    idx = np.clip(np.ceil((1.0 - target_fpr) * len(neg_sorted)).astype(int) - 1, 0, len(neg_sorted) - 1)
    thresholds = neg_sorted[idx]

    fpr = 1.0 - np.searchsorted(neg_sorted, thresholds, side='right') / len(neg_sorted)
    pro = np.mean([1.0 - np.searchsorted(r, thresholds, side='right') / len(r) for r in region_sorted], axis=0)

    # integrate on a regular FPR grid. If some scores are equal, several thresholds can give the
    # same FPR, so we keep the best PRO for each FPR. After the last FPR we can reach, the curve
    # stays flat (PRO only goes up with FPR, so this never gives a too high value).
    fpr_unique = np.unique(fpr)
    pro_unique = np.array([pro[fpr == f].max() for f in fpr_unique])
    grid = np.linspace(0.0, fpr_limit, 1001)
    curve = np.interp(grid, fpr_unique, pro_unique)
    area = np.sum((curve[1:] + curve[:-1]) / 2.0 * np.diff(grid))
    return float(area / fpr_limit)


def best_f1(labels, scores):
    """Best F1 over all thresholds, picked using the test labels.
    It's an optimistic upper bound, not a fair result."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1.max())


# Full evaluation of one trained system on one category

def operating_threshold(val_scores, model_type, percentile, method):
    """Threshold on the image score, from the good validation images. We aim for
    (100 - percentile)% false alarms on good images.

    'empirical': the raw percentile of the validation scores. With only 22-28 images the
                 99th percentile is basically the biggest score. We can't estimate a 1% tail
                 with so few images, and one strange image decides the threshold.
    'gaussian' : we fit a normal distribution on the transformed scores and take its percentile,
                 so all the validation images count. The transform depends on the score:
                 logit for DRAEM-lite (probabilities between 0 and 1), log for the AE (squared
                 errors > 0), so the threshold always stays in the right range.
    """
    s = np.asarray(val_scores, dtype=np.float64)
    if method == 'empirical':
        return float(np.percentile(s, percentile))
    if method != 'gaussian':
        raise ValueError(f"unknown threshold_method: {method}")
    if model_type == 'draem':
        p = np.clip(s, 1e-6, 1 - 1e-6)
        t, inverse = np.log(p / (1 - p)), (lambda v: 1.0 / (1.0 + np.exp(-v)))
    else:
        t, inverse = np.log(np.maximum(s, 1e-12)), np.exp
    z = norm.ppf(percentile / 100.0)                 # 2.33 for the 99th percentile
    return float(inverse(t.mean() + z * t.std(ddof=1)))


def evaluate_run(models, model_type, cat_data, cfg, device):
    """Computes all the metrics on the test set. The threshold comes from the good
    validation images (we never tune anything on the test set).

    cat_data: the dict from load_category() for one category.
    Returns (metrics dict, outputs dict with the arrays for the figures).
    """
    sigma = cfg['map_smoothing_sigma']
    percentile = cfg['threshold_percentile']

    # 1. threshold from the validation images only
    _, val_amaps = predict(models, model_type, cat_data['val_images'], device, keep_recons=False)
    val_scores = image_scores(val_amaps, sigma)
    threshold = operating_threshold(val_scores, model_type, percentile, cfg['threshold_method'])

    # 2. predictions on the test set
    recons, amaps = predict(models, model_type, cat_data['test_images'], device)
    scores = image_scores(amaps, sigma)
    labels, masks = cat_data['test_labels'], cat_data['test_masks']
    preds = (scores > threshold).astype(int)

    # 3. metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary', zero_division=0)
    metrics = {
        'image_auroc': float(roc_auc_score(labels, scores)),
        'pixel_auroc': float(roc_auc_score(masks.ravel() > 0.5, amaps.ravel())),
        'pro':         compute_pro(amaps, masks, cfg['pro_fpr_limit']),
        'threshold':   threshold,
        'threshold_empirical': operating_threshold(val_scores, model_type, percentile, 'empirical'),  # for comparison
        'precision':   float(precision),
        'recall':      float(recall),
        'f1':          float(f1),
        'best_f1_test_optimistic': best_f1(labels, scores),
        'false_alarms_on_good': int(((preds == 1) & (labels == 0)).sum()),
        'n_good':      int((labels == 0).sum()),
        'n_defective': int((labels == 1).sum()),
    }
    outputs = {'recons': recons, 'amaps': amaps, 'scores': scores, 'preds': preds,
               'threshold': threshold, 'val_scores': val_scores}
    return metrics, outputs


def per_defect_type_table(cat_data, outputs):
    """Detection rate for each defect type with the validation threshold (to see which defects we miss)."""
    types = np.array(cat_data['test_types'])
    rows = []
    for t in sorted(set(types)):
        sel = types == t
        flagged = int(outputs['preds'][sel].sum())
        rows.append({'defect type': t, 'images': int(sel.sum()), 'flagged as defective': flagged,
                     'rate': flagged / sel.sum(), 'mean score': float(outputs['scores'][sel].mean())})
    return pd.DataFrame(rows)
