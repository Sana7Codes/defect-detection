"""Figures: samples, predictions, mistakes and score histograms."""

import os

import matplotlib.pyplot as plt
import numpy as np


def finish_figure(fig, save_name=None, show=True, fig_dir=None):
    """Fixes the layout, saves the figure in `fig_dir` (on Drive) if we give a name,
    shows it if show=True, then closes it so we don't keep lots of open figures in long runs."""
    fig.tight_layout()
    if save_name:
        if fig_dir is None:
            raise ValueError("finish_figure: pass fig_dir=cfg['fig_dir'] to save a figure")
        fig.savefig(os.path.join(fig_dir, save_name), dpi=80)
    if show:
        plt.show()
    plt.close(fig)


def show_samples(cat_data, category, n=4, seed=0):
    """Good train images (row 1), defective test images (row 2) and their masks (row 3)."""
    rng = np.random.RandomState(seed)
    defect_idx = np.where(cat_data['test_labels'] == 1)[0]
    pick_train = rng.choice(len(cat_data['train_images']), n, replace=False)
    pick_test  = rng.choice(defect_idx, n, replace=False)

    fig, axes = plt.subplots(3, n, figsize=(3 * n, 9))
    for j in range(n):
        axes[0, j].imshow(cat_data['train_images'][pick_train[j]])
        axes[0, j].set_title('train (good)')
        i = pick_test[j]
        axes[1, j].imshow(cat_data['test_images'][i])
        axes[1, j].set_title(f"test: {cat_data['test_types'][i]}")
        axes[2, j].imshow(cat_data['test_masks'][i], cmap='gray')
        axes[2, j].set_title('ground truth')
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle(category, fontsize=16)
    finish_figure(fig)


def show_predictions(cat_data, outputs, indices, title, save_name=None, show=True, fig_dir=None):
    """One row per test image. All the rows use the same color scale for the anomaly map,
    so a good image really looks "cold" (blue)."""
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
    """One random image per test class (each defect type and 'good')."""
    rng = np.random.RandomState(seed)
    types = np.array(cat_data['test_types'])
    picks = []
    for t in sorted(set(types)):
        picks += list(rng.choice(np.where(types == t)[0], min(n_per_type, int((types == t).sum())), replace=False))
    return picks


def pick_failures(cat_data, outputs, n=3):
    """The worst mistakes with the validation threshold.
    false negatives: defective images with the lowest scores (under the threshold)
    false positives: good images with the highest scores (over the threshold)"""
    labels, scores, preds = cat_data['test_labels'], outputs['scores'], outputs['preds']
    fn = np.where((labels == 1) & (preds == 0))[0]
    fp = np.where((labels == 0) & (preds == 1))[0]
    fn = fn[np.argsort(scores[fn])][:n]
    fp = fp[np.argsort(-scores[fp])][:n]
    return list(fn), list(fp)


def show_score_histogram(cat_data, outputs, title, save_name=None, show=True, fig_dir=None):
    """Histogram of the image scores: validation (good), test good, test defective."""
    labels, scores = cat_data['test_labels'], outputs['scores']
    fig, ax = plt.subplots(figsize=(7, 3))
    # the range includes all the values and the threshold, so nothing falls outside the bins
    values = np.concatenate([scores, outputs['val_scores'], [outputs['threshold']]])
    bins = np.linspace(values.min(), values.max(), 40)
    ax.hist(outputs['val_scores'], bins, alpha=0.5, label='validation (good)')
    ax.hist(scores[labels == 0], bins, alpha=0.5, label='test good')
    ax.hist(scores[labels == 1], bins, alpha=0.5, label='test defective')
    ax.axvline(outputs['threshold'], color='k', linestyle='--', label='threshold (val)')
    ax.set_xlabel('image-level anomaly score'); ax.set_ylabel('images'); ax.set_title(title); ax.legend()
    finish_figure(fig, save_name, show, fig_dir)
