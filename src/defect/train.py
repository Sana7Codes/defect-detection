"""Training: data loader, one epoch, training loop that can resume, number of epochs.

- One optimizer for both networks: Adam on all the parameters, we backprop the sum of the losses once.
- The lr is multiplied by lr_gamma at 80% and again at 90% of the epochs (like DRAEM).
- Mixed precision (AMP) on the GPU, GradScaler stops small gradients from becoming 0.
- If Colab disconnects we don't lose everything: a checkpoint is saved on Drive every `ckpt_every` epochs.
- All the runs train for the same number of epochs: we measure it once and save it on Drive.

Each function gets what it needs as arguments (cfg, device, images, textures),
nothing here uses a variable from the notebook.
"""

import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

from .losses import focal_loss, reconstruction_loss
from .models import build_models
from .synth import FakeDefectGenerator, TrainDataset
from .utils import seed_worker, set_seed


def amp_enabled(cfg, device):
    """Mixed precision is only useful on the GPU."""
    return bool(cfg['use_amp'] and device.type == 'cuda')


# Data loader and one training epoch

def make_train_loader(train_images, model_type, seed, cfg, texture_paths, device):
    """Shuffled loader on the good train images of one category.
    DRAEM-lite gets the fake defect generator, the baseline AE only sees clean images."""
    augmenter = FakeDefectGenerator(texture_paths, cfg) if model_type == 'draem' else None
    dataset = TrainDataset(train_images, augmenter)
    g = torch.Generator()
    g.manual_seed(seed)
    workers = cfg['num_workers']
    return DataLoader(
        dataset, batch_size=cfg['batch_size'], shuffle=True,
        drop_last=True,                       # a last batch of 1-2 images would mess up the BatchNorm statistics
        num_workers=workers, worker_init_fn=seed_worker, generator=g,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(workers > 0),     # keep the workers between epochs (the epochs are short)
        # 'fork' on Linux (Colab): the workers start as copies of this process, it's fast
        multiprocessing_context=('fork' if workers > 0 and sys.platform == 'linux' else None),
    )


def compute_losses(models, batch, model_type, loss_kind, cfg, device):
    """Forward pass + losses for one batch. Returns (total loss, dict of floats).

    The networks run in float16 on the T4 (autocast) but the losses are computed
    in float32, because SSIM (variances, divisions) is not stable in float16.
    """
    use_amp = amp_enabled(cfg, device)
    clean = batch['clean'].to(device, non_blocking=True)

    if model_type == 'ae':
        # baseline: rebuild the clean image from itself
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            recon = models['recon'](clean)
        loss = reconstruction_loss(recon.float(), clean, loss_kind)
        return loss, {'loss': loss.item(), 'rec': loss.item(), 'seg': 0.0}

    # DRAEM-lite: corrupted image -> clean reconstruction -> defect mask
    corrupted = batch['corrupted'].to(device, non_blocking=True)
    mask = batch['mask'].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        recon = models['recon'](corrupted)
        # no .detach(): like in DRAEM, the segmentation loss also trains the reconstruction net
        logits = models['disc'](torch.cat([corrupted, recon], dim=1))
    loss_rec = reconstruction_loss(recon.float(), clean, loss_kind)
    loss_seg = focal_loss(logits.float(), mask, gamma=cfg['focal_gamma'], alpha=cfg['focal_alpha'])
    loss = loss_rec + loss_seg
    return loss, {'loss': loss.item(), 'rec': loss_rec.item(), 'seg': loss_seg.item()}


def train_one_epoch(models, loader, optimizer, scaler, model_type, loss_kind, cfg, device):
    """One pass over the training set. Returns the mean of each loss."""
    models.train()
    sums, n_batches = {'loss': 0.0, 'rec': 0.0, 'seg': 0.0}, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, parts = compute_losses(models, batch, model_type, loss_kind, cfg, device)
        scaler.scale(loss).backward()     # GradScaler does nothing when AMP is off
        scaler.step(optimizer)
        scaler.update()
        for k in sums:
            sums[k] += parts[k]
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in sums.items()}


# Checkpoints

def run_name(model_type, category, loss_kind, bottleneck, **_):
    """Unique name of one experiment (also used as the file name).
    Extra keys are ignored, so we can call run_name(**r) with a run from planned_runs()."""
    return f"{model_type}_{category}_{loss_kind.replace('+', '-')}_b{bottleneck}"


def ckpt_path(ckpt_dir, name):
    return os.path.join(ckpt_dir, name + '.pt')


def lr_at_epoch(epoch, epochs, cfg):
    """Step schedule (like DRAEM): lr x gamma at 80% and at 90% of training."""
    n_passed = sum(epoch >= int(m * epochs) for m in cfg['lr_milestones'])
    return cfg['lr'] * cfg['lr_gamma'] ** n_passed


# The settings that change a trained model. Model type, category, loss and bottleneck are
# already in the run name, the rest is here.
TRAIN_KEYS = ('img_size', 'val_fraction', 'batch_size', 'anomaly_prob', 'perlin_scale_min',
              'perlin_scale_max', 'perlin_threshold', 'beta_range', 'recon_base', 'disc_base',
              'lr', 'lr_milestones', 'lr_gamma', 'use_amp', 'focal_gamma', 'focal_alpha', 'seed')


def training_config(cfg, epochs):
    """The current values of TRAIN_KEYS + the number of epochs, in plain JSON types
    (tuples become lists), so a saved config and the current one can be compared."""
    return json.loads(json.dumps({**{k: cfg[k] for k in TRAIN_KEYS}, 'epochs': epochs}))


def save_checkpoint(path, models, optimizer, scaler, epoch, epochs, history, spec, cfg):
    """We write to a temp file first and then rename it. That way, if Colab disconnects
    in the middle of the save, we never end up with a broken checkpoint on Drive."""
    state = {'models': models.state_dict(), 'optimizer': optimizer.state_dict(),
             'scaler': scaler.state_dict(), 'epoch': epoch, 'epochs': epochs,
             'history': history, 'spec': spec, 'train_config': training_config(cfg, epochs)}
    torch.save(state, path + '.tmp')
    os.replace(path + '.tmp', path)


def check_checkpoint(state, cfg, epochs, name, path):
    """Stops if the checkpoint was trained with other settings. Otherwise its results would be
    shown as the results of the current config (or it would resume with the wrong lr schedule).
    Old checkpoints saved before this check have no config, so we only compare their epochs."""
    saved = state.get('train_config', {'epochs': state['epochs']})
    current = training_config(cfg, epochs)
    diff = {k: (saved[k], current[k]) for k in saved if saved[k] != current.get(k)}
    if diff:
        details = ', '.join(f"{k}: checkpoint {a!r} vs config {b!r}" for k, (a, b) in diff.items())
        raise RuntimeError(f"[{name}] the checkpoint was trained with other settings ({details}). "
                           f"Restore those cfg values, or delete {path} to retrain.")


# Training loop (can resume)

def make_training_state(model_type, cfg, device, bottleneck=None):
    """New networks + optimizer + AMP scaler (used by the training and by the timing)."""
    models = build_models(model_type, recon_base=cfg['recon_base'],
                          bottleneck=bottleneck or cfg['bottleneck'],
                          disc_base=cfg['disc_base']).to(device)
    optimizer = torch.optim.Adam(models.parameters(), lr=cfg['lr'])
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled(cfg, device))
    return models, optimizer, scaler


def train_run(model_type, category, cfg, data, texture_paths, device,
              loss_kind='mse', bottleneck=None, epochs=None, log_every=10):
    """Trains one system on one category. If there is a checkpoint, it continues from it.

    data: the dict {category: load_category(...)} from the notebook.
    Returns (models in eval mode, history with the losses of each epoch).
    """
    bottleneck = bottleneck or cfg['bottleneck']
    epochs = epochs or cfg['epochs']
    assert epochs, "cfg['epochs'] is not set: run the epoch-budget step first."
    name = run_name(model_type, category, loss_kind, bottleneck)
    path = ckpt_path(cfg['ckpt_dir'], name)
    spec = {'model_type': model_type, 'category': category, 'loss_kind': loss_kind, 'bottleneck': bottleneck}

    # we set the seed before building the networks, so the starting weights only depend
    # on cfg['seed'] and not on what ran before in the session
    set_seed(cfg['seed'])
    models, optimizer, scaler = make_training_state(model_type, cfg, device, bottleneck)
    history = {'loss': [], 'rec': [], 'seg': []}
    start_epoch = 0

    if os.path.exists(path):
        state = torch.load(path, map_location=device)
        check_checkpoint(state, cfg, epochs, name, path)
        models.load_state_dict(state['models'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history, start_epoch = state['history'], state['epoch']
        if start_epoch >= epochs:
            print(f"[{name}] already trained ({start_epoch} epochs): loaded from checkpoint")
            return models.eval(), history
        print(f"[{name}] resuming from epoch {start_epoch}/{epochs}")
    else:
        print(f"[{name}] training from scratch for {epochs} epochs")

    # new seed for the fake defects and the batch order. It depends on the start epoch so a
    # resumed run doesn't get the same defects again (so it's not exactly the same as a run
    # that was never stopped, and a new run is very close but not 100% identical, see set_seed)
    set_seed(cfg['seed'] + start_epoch)
    loader = make_train_loader(data[category]['train_images'], model_type, cfg['seed'] + start_epoch,
                               cfg, texture_paths, device)

    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        for group in optimizer.param_groups:
            group['lr'] = lr_at_epoch(epoch, epochs, cfg)
        means = train_one_epoch(models, loader, optimizer, scaler, model_type, loss_kind, cfg, device)
        for k in history:
            history[k].append(means[k])

        done = epoch + 1
        if done % cfg['ckpt_every'] == 0 or done == epochs:
            save_checkpoint(path, models, optimizer, scaler, done, epochs, history, spec, cfg)
        if done % log_every == 0 or done == epochs or epoch == start_epoch:
            per_epoch = (time.time() - t_start) / (done - start_epoch)
            print(f"  epoch {done:>3}/{epochs} | loss {means['loss']:.4f} (rec {means['rec']:.4f}, seg {means['seg']:.4f}) | "
                  f"lr {optimizer.param_groups[0]['lr']:.0e} | {per_epoch:.1f}s/epoch | "
                  f"remaining ~{per_epoch * (epochs - done) / 60:.0f} min")
    return models.eval(), history


def load_run(model_type, category, cfg, device, loss_kind='mse', bottleneck=None):
    """Loads a trained system from its checkpoint (for the demo). Returns the models in eval mode."""
    bottleneck = bottleneck or cfg['bottleneck']
    name = run_name(model_type, category, loss_kind, bottleneck)
    path = ckpt_path(cfg['ckpt_dir'], name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No checkpoint at {path}: train this configuration first.")
    state = torch.load(path, map_location=device)
    check_checkpoint(state, cfg, cfg['epochs'], name, path)
    if state['epoch'] < state['epochs']:
        raise RuntimeError(f"[{name}] training stopped at epoch {state['epoch']}/{state['epochs']}: "
                           f"finish it in Section 7 first.")
    models, _, _ = make_training_state(model_type, cfg, device, bottleneck)
    models.load_state_dict(state['models'])
    return models.eval()


# Number of epochs: we measure the time of one epoch, then choose the number of epochs

def measure_epoch_time(model_type, cfg, data, texture_paths, device,
                       category='pill', loss_kind='mse+ssim', n_epochs=2):
    """Seconds per epoch with a temporary model (nothing is saved).
    The 1st epoch is a warm-up (workers starting, cuDNN), we return the time of the last one.
    'mse+ssim' is the slowest loss, so this is an upper bound."""
    models, optimizer, scaler = make_training_state(model_type, cfg, device)
    loader = make_train_loader(data[category]['train_images'], model_type, 0, cfg, texture_paths, device)
    for _ in range(n_epochs):
        t0 = time.time()
        train_one_epoch(models, loader, optimizer, scaler, model_type, loss_kind, cfg, device)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.time() - t0
    return elapsed


def choose_epochs(cfg, data, texture_paths, device):
    """Returns the number of epochs used by all the runs (the notebook puts it in cfg['epochs']).

    First we use a value set by hand in cfg, then the one saved on Drive (results/epochs.json),
    and if there is none we measure it. We only save a GPU measurement, a CPU timing
    should never be kept. Deleting the file makes it measure again.
    """
    epochs_file = os.path.join(cfg['results_dir'], 'epochs.json')

    if cfg['epochs'] is not None:
        print(f"Epochs fixed by hand in the config: {cfg['epochs']}")
        return cfg['epochs']
    if os.path.exists(epochs_file):
        with open(epochs_file) as f:
            epochs = json.load(f)['epochs']
        print(f"Epochs loaded from {epochs_file}: {epochs}")
        return epochs

    if device.type != 'cuda':
        print("WARNING: running on CPU. The timing below is not representative of a T4;\n"
              "         switch the runtime to GPU before choosing the epoch budget.")
    t_ae = measure_epoch_time('ae', cfg, data, texture_paths, device)
    t_draem = measure_epoch_time('draem', cfg, data, texture_paths, device)
    print(f"Time per epoch on 'pill': baseline AE {t_ae:.1f}s | DRAEM-lite {t_draem:.1f}s")
    # biggest multiple of 50 that fits in the time budget, between 50 and 400
    fit = int(cfg['minutes_per_run'] * 60 / t_draem)
    epochs = int(min(400, max(50, fit // 50 * 50)))
    for e in (50, 100, 200, 300, 400):
        print(f"  {e:>3} epochs -> DRAEM-lite run ~{e * t_draem / 60:.0f} min, AE run ~{e * t_ae / 60:.0f} min"
              + ("   <- chosen" if e == epochs else ""))
    print(f"Chosen: {epochs} epochs per run (budget {cfg['minutes_per_run']} min per DRAEM-lite run)")
    if device.type == 'cuda':
        with open(epochs_file, 'w') as f:
            json.dump({'epochs': epochs, 't_epoch_ae': t_ae, 't_epoch_draem': t_draem,
                       'device': torch.cuda.get_device_name(0)}, f)
        print(f"Saved to {epochs_file} (delete this file to measure again)")
    return epochs
