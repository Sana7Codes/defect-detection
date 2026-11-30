

import glob
import os
import shutil
import subprocess
import time
from unicodedata import category
import cv2
import numpy as np


def prepare_category(mvtec_root,mvtec_drive, category):
    """Extract a MVTec category archive from Drive to local disk, if not already done."""
    target = os.path.join(mvtec_root, category)
    done_marker = os.path.join(target, '.extracted_ok')
    if os.path.exists(done_marker):
        return 'already extracted'
    if os.path.isdir(target):                 # left over from an interrupted extraction
        shutil.rmtree(target)
    os.makedirs(mvtec_root, exist_ok=True)
    t0 = time.time()
    local_archive = os.path.join('/content', f'{category}.tar.xz')
    shutil.copy(os.path.join(mvtec_drive, f'{category}.tar.xz'), local_archive)
    subprocess.run(['tar', '-xJf', local_archive, '-C', mvtec_root], check=True)
    os.remove(local_archive)
    open(done_marker, 'w').close()
    return f'extracted in {time.time() - t0:.0f}s'

def count_images(folder):
    """Number of image files directly inside a folder (None if it does not exist)."""
    if not os.path.isdir(folder):
        return None
    return len([f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

def load_image(path, size):
    """Read an image as RGB uint8 (H, W, 3), resized to size x size.
    INTER_AREA is the recommended interpolation for downscaling."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)          # OpenCV loads BGR
    if img is None:                                   # imread returns None instead of raising
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

def load_mask(path, size):
    """Read a mask as float32 {0,1} (H, W), resized to size x size.
    INTER_AREA + (coverage > 0): any output pixel touched by a defect stays defective.
    WHY not INTER_NEAREST: it would drop or split thin scratches, which distorts PRO."""

    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    coverage = cv2.resize((m > 127).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return (coverage > 0).astype(np.float32)

def list_images(folder):
    """Sorted list of image paths in a folder (sorting = reproducible order)."""
    return sorted(glob.glob(os.path.join(folder, '*.png')))


def load_category(root, category, size, val_fraction, seed):
    """Load all images of one MVTec category into memory.

    Returns a dict with:
      train_images : uint8 (N_train, H, W, 3)  normal images used for training
      val_images   : uint8 (N_val,   H, W, 3)  normal images held out for thresholding
      test_images  : uint8 (N_test,  H, W, 3)
      test_masks   : float32 (N_test, H, W)     all-zero for 'good' images
      test_labels  : int (N_test,)             0 = good, 1 = defective
      test_types   : list of defect-type names (e.g. 'crack', 'good')
      test_paths   : list of file paths (for figures / failure analysis)
    """
    cat_dir = os.path.join(root, category)

    # ---- train / validation split of the NORMAL training images ----
    train_paths = list_images(os.path.join(cat_dir, 'train', 'good'))
    rng = np.random.RandomState(seed)        # own RNG -> the split is fixed regardless of other code
    perm = rng.permutation(len(train_paths))
    n_val = int(round(val_fraction * len(train_paths)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_images = np.stack([load_image(train_paths[i], size) for i in sorted(train_idx)])
    val_images   = np.stack([load_image(train_paths[i], size) for i in sorted(val_idx)])

    # ---- test set (good + every defect type) ----
    test_images, test_masks, test_labels, test_types, test_paths = [], [], [], [], []
    test_dir = os.path.join(cat_dir, 'test')
    for defect_type in sorted(os.listdir(test_dir)):
        for p in list_images(os.path.join(test_dir, defect_type)):
            test_images.append(load_image(p, size))
            if defect_type == 'good':
                test_masks.append(np.zeros((size, size), np.float32))
                test_labels.append(0)
            else:
                # MVTec mask naming: test/crack/000.png -> ground_truth/crack/000_mask.png
                name = os.path.splitext(os.path.basename(p))[0] + '_mask.png'
                test_masks.append(load_mask(os.path.join(cat_dir, 'ground_truth', defect_type, name), size))
                test_labels.append(1)
            test_types.append(defect_type)
            test_paths.append(p)

    return {
        'train_images': train_images,
        'val_images':   val_images,
        'test_images':  np.stack(test_images),
        'test_masks':   np.stack(test_masks),
        'test_labels':  np.array(test_labels),
        'test_types':   test_types,
        'test_paths':   test_paths,
    }