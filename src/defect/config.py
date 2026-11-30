"""All paths and hyperparameters of the project, in one place."""


def make_config(drive_root='/content/drive/MyDrive/defect_detection'):
    """Return a NEW config dict. Build it once in the notebook, then pass it around."""
    return {
        # ---------- paths ----------
        'drive_root':  drive_root,
        'mvtec_drive': f'{drive_root}/data',      # <category>.tar.xz archives on Drive
        'mvtec_root':  '/content/mvtec',          # extracted copy on fast LOCAL disk
        'dtd_drive':   f'{drive_root}/dtd',       # cached DTD archive on Drive
        'dtd_local':   '/content/dtd',            # extracted copy on fast local disk
        'ckpt_dir':    f'{drive_root}/checkpoints',
        'results_dir': f'{drive_root}/results',
        'fig_dir':     f'{drive_root}/results/figures',

        # ---------- data ----------
        'categories':   ['pill', 'capsule', 'carpet'],
        'img_size':     256,
        'val_fraction': 0.10,   # 10% of normal TRAIN images held out for thresholding
        'batch_size':   8,      # same as the DRAEM paper; fits a T4 with AMP
        'num_workers':  2,      # Colab VMs have 2 CPU cores

        # ---------- fake defect generator ----------
        'anomaly_prob':     0.5,         # fraction of training images that get a fake defect
        'perlin_scale_min': 0,           # Perlin grid resolution = 2**k cells, k in [min, max)
        'perlin_scale_max': 6,
        'perlin_threshold': 0.5,         # noise > threshold -> defect pixel
        'beta_range':       (0.0, 0.8),  # opacity of the original image inside the defect (DRAEM)

        # ---------- models ----------
        'recon_base':  32,    # channels of the first conv block (reconstruction net / baseline AE)
        'bottleneck':  256,   # channels at the 16x16 bottleneck (experiment 4: 128 / 256 / 512)
        'disc_base':   32,    # channels of the first conv block (discriminative U-Net)

        # ---------- training ----------
        'lr':              1e-4,
        'epochs':          None,        # None = decided AFTER measuring time per epoch (Section 5)
        'minutes_per_run': 20,          # GPU time budget for ONE DRAEM-lite run (sets the epochs)
        'lr_milestones':   (0.8, 0.9),  # lr *= lr_gamma at 80% and 90% of training (DRAEM)
        'lr_gamma':        0.2,
        'ckpt_every':      5,           # save a checkpoint to Drive every N epochs
        'use_amp':         True,        # mixed precision: faster on the T4, less memory
        'focal_gamma':     2.0,
        'focal_alpha':     None,        # optional weight of the defect class (None = unweighted, as DRAEM)

        # ---------- evaluation ----------
        'map_smoothing_sigma':  4,           # Gaussian smoothing of anomaly maps before taking the max
        'threshold_percentile': 99,          # threshold from VALIDATION scores (~1% false alarms)
        'threshold_method':     'gaussian',  # 'gaussian' = percentile of a normal fit; 'empirical' = raw percentile
        'pro_fpr_limit':        0.3,

        'seed': 42,
    }