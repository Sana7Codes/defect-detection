"""Training (Section 5): data loader, one epoch, resumable training loop, epoch budget.

- One optimiser, both networks: Adam over all parameters, the summed loss is backpropagated once.
- Step schedule: lr x lr_gamma at 80% and again at 90% of the epochs (DRAEM).
- Mixed precision (AMP) on the GPU; GradScaler keeps small gradients from underflowing.
- Survives disconnects: a checkpoint is written to Drive every `ckpt_every` epochs.
- Same budget for every run: the epoch count is measured once and saved to Drive.

Every function receives what it needs as arguments (cfg, device, images, textures):
nothing here reads a notebook global.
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
    """Mixed precision only makes sense on GPU."""
    return bool(cfg['use_amp'] and device.type == 'cuda')


# ---------------------------------------------------------------------------
# Data loader and one training epoch
# ---------------------------------------------------------------------------

def make_train_loader(train_images, model_type, seed, cfg, texture_paths, device):
    """Shuffled loader over the normal TRAIN images of one category.
    DRAEM-lite gets the fake-defect generator; the baseline AE sees clean images only."""
    augmenter = FakeDefectGenerator(texture_paths, cfg) if model_type == 'draem' else None
    dataset = TrainDataset(train_images, augmenter)
    g = torch.Generator()
    g.manual_seed(seed)
    workers = cfg['num_workers']
    return DataLoader(
        dataset, batch_size=cfg['batch_size'], shuffle=True,
        drop_last=True,                       # a last batch of 1-2 images would give noisy BatchNorm statistics
        num_workers=workers, worker_init_fn=seed_worker, generator=g,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(workers > 0),     # keep workers alive between epochs (epochs are short)
        # 'fork' on Linux (Colab): workers start as copies of this process, which is fast.
        multiprocessing_context=('fork' if workers > 0 and sys.platform == 'linux' else None),
    )


def compute_losses(models, batch, model_type, loss_kind, cfg, device):
    """Forward pass + losses for one batch. Returns (total loss tensor, dict of floats).

    Networks run under autocast (float16 on the T4); the LOSSES are computed
    in float32, because SSIM (variances, divisions) is not numerically safe in float16.
    """
    use_amp = amp_enabled(cfg, device)
    clean = batch['clean'].to(device, non_blocking=True)

    if model_type == 'ae':
        # Baseline: reconstruct the clean image from itself
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            recon = models['recon'](clean)
        loss = reconstruction_loss(recon.float(), clean, loss_kind)
        return loss, {'loss': loss.item(), 'rec': loss.item(), 'seg': 0.0}

    # DRAEM-lite: corrupted image -> clean reconstruction -> defect mask
    corrupted = batch['corrupted'].to(device, non_blocking=True)
    mask = batch['mask'].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        recon = models['recon'](corrupted)
        # No .detach(): as in DRAEM, the segmentation loss also flows back into the reconstruction net
        logits = models['disc'](torch.cat([corrupted, recon], dim=1))
    loss_rec = reconstruction_loss(recon.float(), clean, loss_kind)
    loss_seg = focal_loss(logits.float(), mask, gamma=cfg['focal_gamma'], alpha=cfg['focal_alpha'])
    loss = loss_rec + loss_seg
    return loss, {'loss': loss.item(), 'rec': loss_rec.item(), 'seg': loss_seg.item()}


def train_one_epoch(models, loader, optimizer, scaler, model_type, loss_kind, cfg, device):
    """One pass over the training set. Returns the mean of each loss term."""
    models.train()
    sums, n_batches = {'loss': 0.0, 'rec': 0.0, 'seg': 0.0}, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, parts = compute_losses(models, batch, model_type, loss_kind, cfg, device)
        scaler.scale(loss).backward()     # GradScaler is a no-op when AMP is disabled
        scaler.step(optimizer)
        scaler.update()
        for k in sums:
            sums[k] += parts[k]
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in sums.items()}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def run_name(model_type, category, loss_kind, bottleneck, **_):
    """Unique, file-system-safe identifier of one experiment.
    Extra keys are ignored, so a run dict from planned_runs() can be passed as run_name(**r)."""
    return f"{model_type}_{category}_{loss_kind.replace('+', '-')}_b{bottleneck}"


def ckpt_path(ckpt_dir, name):
    return os.path.join(ckpt_dir, name + '.pt')


def lr_at_epoch(epoch, epochs, cfg):
    """Step schedule (as in DRAEM): lr x gamma at 80% and at 90% of training."""
    n_passed = sum(epoch >= int(m * epochs) for m in cfg['lr_milestones'])
    return cfg['lr'] * cfg['lr_gamma'] ** n_passed


# Settings that determine a trained model. Model type, category, loss and bottleneck are
# already in the run name; everything else that changes training is listed here.
TRAIN_KEYS = ('img_size', 'val_fraction', 'batch_size', 'anomaly_prob', 'perlin_scale_min',
              'perlin_scale_max', 'perlin_threshold', 'beta_range', 'recon_base', 'disc_base',
              'lr', 'lr_milestones', 'lr_gamma', 'use_amp', 'focal_gamma', 'focal_alpha', 'seed')


def training_config(cfg, epochs):
    """The current values of TRAIN_KEYS plus the epoch budget, as plain JSON types
    (tuples become lists), so a saved config and the current one compare equal."""
    return json.loads(json.dumps({**{k: cfg[k] for k in TRAIN_KEYS}, 'epochs': epochs}))


def save_checkpoint(path, models, optimizer, scaler, epoch, epochs, history, spec, cfg):
    """Write to a temp file first, then rename: a disconnect in the middle of
    the write can never leave a half-written (corrupt) checkpoint on Drive."""
    state = {'models': models.state_dict(), 'optimizer': optimizer.state_dict(),
             'scaler': scaler.state_dict(), 'epoch': epoch, 'epochs': epochs,
             'history': history, 'spec': spec, 'train_config': training_config(cfg, epochs)}
    torch.save(state, path + '.tmp')
    os.replace(path + '.tmp', path)


def check_checkpoint(state, cfg, epochs, name, path):
    """Refuse to reuse a checkpoint trained with different settings: it would be reported
    as this configuration's result (or resumed with a mismatched lr schedule).
    Checkpoints written before this check existed carry no config: only their epochs are compared."""
    saved = state.get('train_config', {'epochs': state['epochs']})
    current = training_config(cfg, epochs)
    diff = {k: (saved[k], current[k]) for k in saved if saved[k] != current.get(k)}
    if diff:
        details = ', '.join(f"{k}: checkpoint {a!r} vs config {b!r}" for k, (a, b) in diff.items())
        raise RuntimeError(f"[{name}] the checkpoint was trained with other settings ({details}). "
                           f"Restore those cfg values, or delete {path} to retrain.")


# ---------------------------------------------------------------------------
# Resumable training loop
# ---------------------------------------------------------------------------

def make_training_state(model_type, cfg, device, bottleneck=None):
    """Fresh networks + optimizer + AMP scaler (shared by training and the timing step)."""
    models = build_models(model_type, recon_base=cfg['recon_base'],
                          bottleneck=bottleneck or cfg['bottleneck'],
                          disc_base=cfg['disc_base']).to(device)
    optimizer = torch.optim.Adam(models.parameters(), lr=cfg['lr'])
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled(cfg, device))
    return models, optimizer, scaler


def train_run(model_type, category, cfg, data, texture_paths, device,
              loss_kind='mse', bottleneck=None, epochs=None, log_every=10):
    """Train one system on one category; resume automatically if a checkpoint exists.

    data: the dict {category: load_category(...)} built in the notebook.
    Returns (models in eval mode, history dict of per-epoch losses).
    """
    bottleneck = bottleneck or cfg['bottleneck']
    epochs = epochs or cfg['epochs']
    assert epochs, "cfg['epochs'] is not set: run the epoch-budget step first."
    name = run_name(model_type, category, loss_kind, bottleneck)
    path = ckpt_path(cfg['ckpt_dir'], name)
    spec = {'model_type': model_type, 'category': category, 'loss_kind': loss_kind, 'bottleneck': bottleneck}

    # Seed BEFORE building the networks, so a fresh run's initial weights depend only on
    # cfg['seed'], not on which cells happened to run earlier in the session.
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

    # Re-seed for the fake defects and the batch order. The seed depends on the start epoch, so
    # a resumed run does not replay the defects it already saw (it is therefore not bit-identical
    # to an uninterrupted run; a fresh run repeats closely, though not bit-for-bit, see set_seed).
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
    """Load a trained system from its checkpoint (used by the demo). Returns models in eval mode."""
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


# ---------------------------------------------------------------------------
# Epoch budget: measure the time per epoch, then fix the number of epochs
# ---------------------------------------------------------------------------

def measure_epoch_time(model_type, cfg, data, texture_paths, device,
                       category='pill', loss_kind='mse+ssim', n_epochs=2):
    """Seconds per epoch for a throw-away model (nothing is saved).
    The 1st epoch is a warm-up (worker start-up, cuDNN); the last one is reported.
    'mse+ssim' is the most expensive loss, so the estimate is an upper bound."""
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
    """Return the epoch budget shared by every run (the notebook stores it in cfg['epochs']).

    Order of precedence: a value fixed by hand in cfg -> the decision saved on Drive
    (results/epochs.json) -> a new measurement. Only a GPU measurement is saved, because a
    CPU timing must never become the permanent decision. Delete the file to measure again.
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
    # Largest multiple of 50 that fits the per-run budget, kept within [50, 400].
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
