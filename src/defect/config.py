"""All the paths and hyperparameters of the project."""


def make_config(drive_root='/content/drive/MyDrive/defect_detection'):
    """Returns a new config dict. We build it once in the notebook and pass it to the functions."""
    return {
        # paths
        'drive_root':  drive_root,
        'mvtec_drive': f'{drive_root}/data',      # the <category>.tar.xz archives on Drive
        'mvtec_root':  '/content/mvtec',          # extracted copy on the local disk (faster)
        'dtd_drive':   f'{drive_root}/dtd',       # DTD archive saved on Drive
        'dtd_local':   '/content/dtd',            # extracted copy on the local disk
        'ckpt_dir':    f'{drive_root}/checkpoints',
        'results_dir': f'{drive_root}/results',
        'fig_dir':     f'{drive_root}/results/figures',

        # data
        'categories':   ['pill', 'capsule', 'carpet'],
        'img_size':     256,
        'val_fraction': 0.10,   # 10% of the good train images are kept apart to set the threshold
        'batch_size':   8,      # same as in the DRAEM paper, fits on a T4 with AMP
        'num_workers':  2,      # Colab has 2 CPU cores

        # fake defect generator
        'anomaly_prob':     0.5,         # share of training images that get a fake defect
        'perlin_scale_min': 0,           # Perlin grid = 2**k cells, k between min and max-1
        'perlin_scale_max': 6,
        'perlin_threshold': 0.5,         # noise above this value = defect pixel
        'beta_range':       (0.0, 0.8),  # how much of the original image we still see in the defect (DRAEM)

        # models
        'recon_base':  32,    # channels of the first conv block (reconstruction net / baseline AE)
        'bottleneck':  256,   # channels at the 16x16 bottleneck (experiment 4 tries 128 / 256 / 512)
        'disc_base':   32,    # channels of the first conv block (U-Net)

        # training
        'lr':              1e-4,
        'epochs':          None,        # None until we measure the time per epoch
        'minutes_per_run': 20,          # GPU time for one DRAEM-lite run, used to pick the epochs
        'lr_milestones':   (0.8, 0.9),  # lr is multiplied by lr_gamma at 80% and 90% of training (DRAEM)
        'lr_gamma':        0.2,
        'ckpt_every':      5,           # save a checkpoint on Drive every 5 epochs
        'use_amp':         True,        # mixed precision: faster on the T4 and uses less memory
        'focal_gamma':     2.0,
        'focal_alpha':     None,        # optional weight for the defect class (None like in DRAEM)

        # evaluation
        'map_smoothing_sigma':  4,           # gaussian blur on the anomaly map before taking the max
        'threshold_percentile': 99,          # threshold from the validation scores (~1% false alarms)
        'threshold_method':     'gaussian',  # 'gaussian' = fit a normal curve, 'empirical' = raw percentile
        'pro_fpr_limit':        0.3,

        'seed': 42,
    }
