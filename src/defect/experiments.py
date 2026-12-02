"""Experiments and results: the plan, running a run (train + evaluate + save), tables and curves."""

import gc
import hashlib
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import Markdown, display

from .evaluate import evaluate_run, per_defect_type_table
from .plots import finish_figure, pick_examples, pick_failures, show_predictions, show_score_histogram
from .train import ckpt_path, run_name, train_run, training_config


# Experiment plan

def planned_runs(cfg, run_groups, bottleneck_categories):
    """List of the runs (dicts) in order of priority, for the groups turned on in `run_groups`."""
    runs = []

    def add(group, model, category, loss, bottleneck=None):
        if run_groups[group]:
            runs.append({'group': group, 'model_type': model, 'category': category,
                         'loss_kind': loss, 'bottleneck': bottleneck or cfg['bottleneck']})

    for cat in cfg['categories']:
        add('core', 'ae', cat, 'mse')
        add('core', 'draem', cat, 'mse')
    for cat in cfg['categories']:
        add('ssim', 'draem', cat, 'ssim')
    for cat in cfg['categories']:
        add('combined', 'draem', cat, 'mse+ssim')
    for cat in bottleneck_categories:
        for b in (128, 512):
            if b != cfg['bottleneck']:
                add('bottleneck', 'draem', cat, 'mse', b)
    return runs


# Results file on Drive

EVAL_KEYS = ('map_smoothing_sigma', 'threshold_percentile', 'threshold_method', 'pro_fpr_limit')
EVAL_CODE_VERSION = 2   # change it when the evaluation code changes the results (2: INTER_AREA masks, gaussian threshold)


def results_csv(cfg):
    return os.path.join(cfg['results_dir'], 'results.csv')


def results_config_id(cfg):
    """Short id made from all the settings behind a result (training + evaluation).
    Results computed with another config or older code have another id, so the
    tables and the demo can skip them instead of showing them as up to date."""
    settings = {**training_config(cfg, cfg['epochs']), **{k: cfg[k] for k in EVAL_KEYS},
                'eval_code_version': EVAL_CODE_VERSION}
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


def save_result(row, cfg):
    """Adds the row of this run to results.csv on Drive (or replaces it if it's already there)."""
    path = results_csv(cfg)
    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(df):
        df = df[df['run'] != row['run']]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)


# Run one experiment: train (or continue), evaluate, save metrics + figures

def run_experiment(group, model_type, category, loss_kind, bottleneck, *,
                   cfg, data, texture_paths, device, histories=None, show=True):
    """Trains (or loads) one system, evaluates it and saves its results and figures.
    `histories` (optional dict) keeps the losses of each epoch for the training curves."""
    name = run_name(model_type, category, loss_kind, bottleneck)
    models, history = train_run(model_type, category, cfg, data, texture_paths, device,
                                loss_kind=loss_kind, bottleneck=bottleneck)
    if histories is not None:
        histories[name] = history
    cat_data = data[category]
    metrics, outputs = evaluate_run(models, model_type, cat_data, cfg, device)

    row = {'run': name, 'group': group, 'model': model_type, 'category': category,
           'loss': loss_kind, 'bottleneck': bottleneck, 'epochs': len(history['loss']),
           'config_id': results_config_id(cfg), **metrics}
    save_result(row, cfg)
    print(f"  image AUROC {metrics['image_auroc']:.3f} | pixel AUROC {metrics['pixel_auroc']:.3f} | "
          f"PRO {metrics['pro']:.3f} | at val threshold: P {metrics['precision']:.2f} R {metrics['recall']:.2f} "
          f"F1 {metrics['f1']:.2f} | best F1 on test (optimistic) {metrics['best_f1_test_optimistic']:.2f}")

    # figures are always saved on Drive, and only shown if show=True
    fig_dir = cfg['fig_dir']
    show_predictions(cat_data, outputs, pick_examples(cat_data),
                     f"{name}: one example per test class", f"pred_{name}.png", show, fig_dir)
    fn, fp = pick_failures(cat_data, outputs)     # show_predictions does nothing if the list is empty
    show_predictions(cat_data, outputs, fn, f"{name}: missed defects (false negatives)",
                     f"fail_fn_{name}.png", show, fig_dir)
    show_predictions(cat_data, outputs, fp, f"{name}: false alarms on good images",
                     f"fail_fp_{name}.png", show, fig_dir)
    show_score_histogram(cat_data, outputs, f"{name}: image-level scores", f"hist_{name}.png", show, fig_dir)
    if show:
        display(per_defect_type_table(cat_data, outputs).round(3))

    del models, outputs
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return row


# Results tables

def md_table(df, float_cols):
    """DataFrame to markdown table (no extra library). Missing values are shown as '—'."""
    lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, row in df.iterrows():
        cells = ['—' if pd.isna(row[c]) else f"{row[c]:.3f}" if c in float_cols else str(row[c])
                 for c in df.columns]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def show_results_tables(cfg):
    """Shows the results of all the runs computed with the current settings."""
    results = pd.read_csv(results_csv(cfg))
    # only keep the rows computed with the current settings and evaluation code (see results_config_id)
    current_id = results_config_id(cfg)
    current = (results['config_id'] == current_id) if 'config_id' in results else pd.Series(False, index=results.index)
    if (~current).any():
        print(f"Not shown: {(~current).sum()} row(s) computed with other settings or older code: "
              f"{', '.join(results.loc[~current, 'run'])}. Re-run them in 7.2 to include them.")
    results = results[current].copy()
    assert len(results), 'No results for the current settings yet: run 7.2 first.'
    results['system'] = results.apply(
        lambda r: ('Baseline AE' if r['model'] == 'ae' else 'DRAEM-lite') + f" ({r['loss']}, b{r['bottleneck']})", axis=1)
    order = {c: i for i, c in enumerate(cfg['categories'])}
    results = results.sort_values(by=['category', 'model', 'loss', 'bottleneck'],
                                  key=lambda s: s.map(order) if s.name == 'category' else s)

    metric_cols = ['image_auroc', 'pixel_auroc', 'pro', 'precision', 'recall', 'f1', 'best_f1_test_optimistic']
    display(Markdown("### All runs\n"
                     "precision / recall / F1 use the threshold from the validation normals. "
                     "`best_f1_test_optimistic` picks the threshold on the test set: an upper bound, not a fair result.\n\n"
                     + md_table(results[['category', 'system', 'epochs'] + metric_cols], metric_cols)))

    # one small table per metric: rows = systems, columns = categories, + the mean.
    # We only show the mean for systems that ran on all the categories, because comparing
    # the mean of one category with the mean of three doesn't make sense.
    for metric in ['image_auroc', 'pixel_auroc', 'pro']:
        pivot = results.pivot_table(index='system', columns='category', values=metric)
        pivot = pivot.reindex(columns=[c for c in cfg['categories'] if c in pivot.columns])
        complete = pivot.notna().all(axis=1) & (len(pivot.columns) == len(cfg['categories']))
        pivot['mean'] = pivot.mean(axis=1).where(complete)
        pivot = pivot.reset_index()
        display(Markdown(f"### {metric}\n\n" + md_table(pivot, set(pivot.columns) - {'system'})))
    return results


# Training curves

def plot_training_curves(runs, title, cfg, histories=None):
    """Loss curves of all the runs: from `histories` (this session), or else from the checkpoints on Drive."""
    histories = histories or {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
    for r in runs:
        name = run_name(**r)
        history = histories.get(name)          # filled by run_experiment during this session
        if history is None:                    # if not, we read it from the checkpoint on Drive
            path = ckpt_path(cfg['ckpt_dir'], name)
            if not os.path.exists(path):
                continue
            history = torch.load(path, map_location='cpu')['history']
        axes[0].plot(history['rec'], label=name)
        if r['model_type'] == 'draem':
            axes[1].plot(history['seg'], label=name)
    axes[0].set_title('reconstruction loss'); axes[1].set_title('segmentation (focal) loss')
    for ax in axes:
        ax.set_xlabel('epoch'); ax.set_yscale('log'); ax.legend(fontsize=7)
    fig.suptitle(title)
    finish_figure(fig, 'training_curves.png', fig_dir=cfg['fig_dir'])
