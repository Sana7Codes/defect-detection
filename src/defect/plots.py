"""Figures (Sections 6.4 and 7): predictions, failures, score histograms."""

import os

import matplotlib.pyplot as plt
import numpy as np


def finish_figure(fig, save_name=None, show=True, fig_dir=None):
    """Tidy the layout, optionally save the figure to `fig_dir` (on Drive),
    optionally display it, then close it so long runs do not pile up open figures."""
    fig.tight_layout()
    if save_name:
        if fig_dir is None:
            raise ValueError("finish_figure: pass fig_dir=cfg['fig_dir'] to save a figure")
        fig.savefig(os.path.join(fig_dir, save_name), dpi=80)
    if show:
        plt.show()
    plt.close(fig)


def show_predictions(cat_data, outputs, indices, title, save_name=None, show=True, fig_dir=None):
    """One row per test image. The anomaly-map colour scale is SHARED by all
    rows of the figure, so a normal image really looks 'cold'."""
    if len(indices) == 0:
        return
    vmax = max(float(np.percentile(outputs['amaps'], 99.9)), 1e-8)
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 3 * len(indices)), squeeze=False)
    for row, i in enumerate(indices):
        verdict = 'DEFECTIVE' if outputs['preds'][i] else 'normal'
        truth = cat_data['test_types'][i]
        axes[row, 0].imshow(cat_data['test_images'][i])
        axes[row, 0].set_title(f"input: {truth}")
        axes[row, 1].imshow(np.clip(outputs['recons'][i], 0, 1))
        axes[row, 1].set_title('reconstruction')
        axes[row, 2].imshow(outputs['amaps'][i], cmap='jet', vmin=0, vmax=vmax)
        axes[row, 2].set_title(f"anomaly map: {outputs['scores'][i]:.3g} -> {verdict}", fontsize=10)
        axes[row, 3].imshow(cat_data['test_masks'][i], cmap='gray', vmin=0, vmax=1)
        axes[row, 3].set_title('ground truth')
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle(f"{title} (threshold {outputs['threshold']:.3g})", fontsize=14)
    finish_figure(fig, save_name, show, fig_dir)


def pick_examples(cat_data, n_per_type=1, seed=0):
    """A representative sample: one random image per test class (every defect type and 'good')."""
    rng = np.random.RandomState(seed)
    types = np.array(cat_data['test_types'])
    picks = []
    for t in sorted(set(types)):
        picks += list(rng.choice(np.where(types == t)[0], min(n_per_type, int((types == t).sum())), replace=False))
    return picks


def pick_failures(cat_data, outputs, n=3):
    """Worst mistakes at the validation threshold.
    false negatives: defective images with the LOWEST scores below the threshold
    false positives: good images with the HIGHEST scores above the threshold"""
    labels, scores, preds = cat_data['test_labels'], outputs['scores'], outputs['preds']
    fn = np.where((labels == 1) & (preds == 0))[0]
    fp = np.where((labels == 0) & (preds == 1))[0]
    fn = fn[np.argsort(scores[fn])][:n]
    fp = fp[np.argsort(-scores[fp])][:n]
    return list(fn), list(fp)


def show_score_histogram(cat_data, outputs, title, save_name=None, show=True, fig_dir=None):
    """Distribution of image-level scores: validation normals, test good, test defective."""
    labels, scores = cat_data['test_labels'], outputs['scores']
    fig, ax = plt.subplots(figsize=(7, 3))
    # The range covers every plotted value AND the threshold line, so nothing falls outside the bins.
    values = np.concatenate([scores, outputs['val_scores'], [outputs['threshold']]])
    bins = np.linspace(values.min(), values.max(), 40)
    ax.hist(outputs['val_scores'], bins, alpha=0.5, label='validation (good)')
    ax.hist(scores[labels == 0], bins, alpha=0.5, label='test good')
    ax.hist(scores[labels == 1], bins, alpha=0.5, label='test defective')
    ax.axvline(outputs['threshold'], color='k', linestyle='--', label='threshold (val)')
    ax.set_xlabel('image-level anomaly score'); ax.set_ylabel('images'); ax.set_title(title); ax.legend()
    finish_figure(fig, save_name, show, fig_dir)
