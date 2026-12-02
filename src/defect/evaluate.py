"""Evaluation (Section 6): inference, image scores, metrics (AUROC, PRO), validation threshold.

The test set is never used for tuning: the operating threshold comes from the
held-out VALIDATION normals only.
"""

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, label as connected_components
from scipy.stats import norm
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support, roc_auc_score


# ---------------------------------------------------------------------------
# Inference: reconstruction, anomaly map, image-level score
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(models, model_type, images_uint8, device, batch_size=16, keep_recons=True):
    """Run a trained system on images (N, H, W, 3) uint8.

    Returns
      recons : float32 (N, H, W, 3) in [0, 1]; None if keep_recons=False
               (callers that only need the anomaly maps skip the GPU -> RAM copy)
      amaps  : float32 (N, H, W) pixel-wise anomaly map
               'ae'    -> squared reconstruction error, averaged over RGB
               'draem' -> defect probability from the discriminative network
    """
    models.eval()     # BatchNorm uses its running statistics: each image is scored independently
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
    """Image-level anomaly score = max of the Gaussian-smoothed anomaly map.
    WHY smooth first: the max of the raw map reacts to a single noisy pixel;
    after smoothing, only a REGION of high values gives a high score."""
    return np.array([gaussian_filter(m, sigma=sigma).max() for m in amaps])


# ---------------------------------------------------------------------------
# Metrics: AUROC (image + pixel) and PRO
# ---------------------------------------------------------------------------

def compute_pro(amaps, masks, fpr_limit=0.3, n_thresholds=300):
    """PRO: Per-Region Overlap, area under the PRO-vs-FPR curve up to `fpr_limit`,
    divided by `fpr_limit` so that a perfect detector scores 1.

    For a threshold t (pixels with score > t are predicted defective):
      FPR(t) = fraction of defect-free pixels predicted defective
      PRO(t) = mean over ground-truth defect REGIONS (connected components)
               of the fraction of the region that is detected.
    WHY PRO in addition to pixel AUROC: pixel AUROC is dominated by large
    defects (they have more pixels). PRO gives every region the same weight,
    so missing a small defect costs as much as missing a big one.

    Implementation: scores are sorted once, then every threshold is a binary
    search (no loop over thresholds x images).
    """
    masks = masks > 0.5
    neg_sorted = np.sort(amaps[~masks])                        # scores of all defect-free pixels
    region_sorted = []                                         # sorted scores of every defect region
    for amap, mask in zip(amaps, masks):
        labeled, n_regions = connected_components(mask)
        for r in range(1, n_regions + 1):
            region_sorted.append(np.sort(amap[labeled == r]))
    if len(region_sorted) == 0 or len(neg_sorted) == 0:
        return float('nan')

    # Thresholds = quantiles of the defect-free scores, i.e. an even grid of target FPRs in [0, fpr_limit]
    target_fpr = np.linspace(0.0, fpr_limit, n_thresholds)
    idx = np.clip(np.ceil((1.0 - target_fpr) * len(neg_sorted)).astype(int) - 1, 0, len(neg_sorted) - 1)
    thresholds = neg_sorted[idx]

    fpr = 1.0 - np.searchsorted(neg_sorted, thresholds, side='right') / len(neg_sorted)
    pro = np.mean([1.0 - np.searchsorted(r, thresholds, side='right') / len(r) for r in region_sorted], axis=0)

    # Integrate on a regular FPR grid. Tied scores can make several thresholds share one FPR:
    # keep the best PRO for each FPR. Beyond the last reachable FPR the curve is held flat
    # (PRO can only increase with FPR, so this never over-estimates).
    fpr_unique = np.unique(fpr)
    pro_unique = np.array([pro[fpr == f].max() for f in fpr_unique])
    grid = np.linspace(0.0, fpr_limit, 1001)
    curve = np.interp(grid, fpr_unique, pro_unique)
    area = np.sum((curve[1:] + curve[:-1]) / 2.0 * np.diff(grid))
    return float(area / fpr_limit)


def best_f1(labels, scores):
    """Best F1 over ALL thresholds, chosen on the test labels themselves:
    an optimistic upper bound, not an honest operating point."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1.max())


# ---------------------------------------------------------------------------
# Full evaluation of one trained system on one category
# ---------------------------------------------------------------------------

def operating_threshold(val_scores, model_type, percentile, method):
    """Image-score threshold from the validation normals, aiming at a false-alarm rate of
    (100 - percentile)% on normal images.

    'empirical': the raw percentile of the validation scores. With only 22-28 images the
                 99th percentile is essentially the single largest score: a 1% tail cannot be
                 estimated from so few samples, and one unusual image sets the threshold.
    'gaussian' : fit a normal distribution to the TRANSFORMED scores and take ITS percentile,
                 so every validation image contributes. The transform respects each score's
                 range: logit for DRAEM-lite probabilities in (0, 1), log for the AE's squared
                 errors (> 0); the threshold therefore stays inside the valid range.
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
    """Compute all metrics on the TEST set, with the operating threshold taken
    from the held-out VALIDATION normals (the test set is never used for tuning).

    cat_data: the dict returned by load_category() for one category.
    Returns (metrics dict, outputs dict with the arrays needed for figures).
    """
    sigma = cfg['map_smoothing_sigma']
    percentile = cfg['threshold_percentile']

    # 1. Threshold from validation normals only
    _, val_amaps = predict(models, model_type, cat_data['val_images'], device, keep_recons=False)
    val_scores = image_scores(val_amaps, sigma)
    threshold = operating_threshold(val_scores, model_type, percentile, cfg['threshold_method'])

    # 2. Test predictions
    recons, amaps = predict(models, model_type, cat_data['test_images'], device)
    scores = image_scores(amaps, sigma)
    labels, masks = cat_data['test_labels'], cat_data['test_masks']
    preds = (scores > threshold).astype(int)

    # 3. Metrics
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
    """Detection rate per defect type at the validation threshold (which defects do we miss?)."""
    types = np.array(cat_data['test_types'])
    rows = []
    for t in sorted(set(types)):
        sel = types == t
        flagged = int(outputs['preds'][sel].sum())
        rows.append({'defect type': t, 'images': int(sel.sum()), 'flagged as defective': flagged,
                     'rate': flagged / sel.sum(), 'mean score': float(outputs['scores'][sel].mean())})
    return pd.DataFrame(rows)
