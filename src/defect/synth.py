"""Fake defect generator  DTD textures, Perlin noise, and the training dataset.

The U-Net must learn WHERE defects are, but there are no real defects at training time.
So defects are simulated: Perlin-noise blobs filled with random DTD textures.
"""

import glob
import os
import shutil
import subprocess

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .data import load_image


DTD_URL = 'https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz'


def prepare_dtd(dtd_drive, dtd_local):
    """Download and extract the DTD archive to local disk, if not already done.
    Return a sorted list of all texture image paths (jpg) in the extracted archive.
    The DTD archive is cached on Drive, so it does not need to be downloaded every time."""
    archive_drive = os.path.join(dtd_drive, 'dtd-r1.0.1.tar.gz')
    archive_local = '/content/dtd-r1.0.1.tar.gz'
    done_marker = os.path.join(dtd_local, '.extracted_ok')

    if not os.path.exists(done_marker):
        shutil.rmtree(os.path.join(dtd_local, 'dtd'), ignore_errors=True)   # partial leftovers, if any
        if os.path.exists(archive_drive):
            print("Copying cached DTD archive from Drive ...")
            shutil.copy(archive_drive, archive_local)
        else:
            print("Downloading DTD from the official site ...")
            subprocess.run(['wget', '-q', '-O', archive_local, DTD_URL], check=True)
            os.makedirs(dtd_drive, exist_ok=True)
            shutil.copy(archive_local, archive_drive)   # cache for next sessions
            print("Cached archive on Drive:", archive_drive)
        os.makedirs(dtd_local, exist_ok=True)
        subprocess.run(['tar', '-xzf', archive_local, '-C', dtd_local], check=True)
        os.remove(archive_local)
        open(done_marker, 'w').close()

    return sorted(glob.glob(os.path.join(dtd_local, 'dtd', 'images', '*', '*.jpg')))


# Perlin noise = smooth random "terrain". Recipe:
#  1. Put a coarse grid over the image (res cells per axis) and assign a random
#     unit GRADIENT vector to every grid corner.
#  2. For each pixel, take the dot product between its offset to each of the
#     4 surrounding corners and that corner's gradient -> 4 values.
#  3. Blend the 4 values with a smooth "fade" curve (so there are no visible
#     grid edges). Low res = big blobs; high res = small, fine blobs.

def fade(t):
    """Perlin's smoothstep 6t^5 - 15t^4 + 10t^3: zero 1st and 2nd derivative
    at t=0 and t=1, so neighbouring cells join smoothly."""
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def perlin_noise_2d(shape, res, rng):
    """Perlin noise of size `shape` (H, W) with `res` (ry, rx) grid cells per axis.
    Output values roughly in [-1, 1]."""
    H, W = shape
    ry, rx = res
    # Continuous grid coordinates of every pixel, e.g. y in [0, ry)
    ys = np.arange(H) * ry / H
    xs = np.arange(W) * rx / W
    gy, gx = np.meshgrid(ys, xs, indexing='ij')
    iy, ix = gy.astype(int), gx.astype(int)      # which grid cell the pixel is in
    fy, fx = gy - iy, gx - ix                    # position inside the cell, in [0, 1)

    # Random unit gradient at each of the (ry+1) x (rx+1) grid corners
    angles = 2 * np.pi * rng.rand(ry + 1, rx + 1)
    grad_y, grad_x = np.sin(angles), np.cos(angles)

    def corner_dot(dy, dx):
        """Dot product of the corner gradient with the pixel's offset from that corner."""
        cy, cx = iy + dy, ix + dx
        return grad_y[cy, cx] * (fy - dy) + grad_x[cy, cx] * (fx - dx)

    n00, n01 = corner_dot(0, 0), corner_dot(0, 1)
    n10, n11 = corner_dot(1, 0), corner_dot(1, 1)

    # Smooth bilinear blend of the 4 corner contributions
    uy, ux = fade(fy), fade(fx)
    top    = n00 * (1 - ux) + n01 * ux
    bottom = n10 * (1 - ux) + n11 * ux
    return np.sqrt(2) * (top * (1 - uy) + bottom * uy)



# Fake defect generator
class FakeDefectGenerator:
    """Creates (corrupted image, defect mask, has_anomaly) from a CLEAN image.

    Steps (following DRAEM, simplified):
      1. With probability (1 - anomaly_prob) return the clean image unchanged
         -> the networks also see normal images and learn to output "no defect".
      2. Perlin noise with random scale (2**k cells per axis, independently for
         x and y), randomly rotated, thresholded -> binary blob mask M.
      3. Random DTD texture A, lightly color-jittered.
      4. Blend:  I_a = (1-M)*I + (1-beta)*(M*A) + beta*(M*I),  beta ~ U(beta_range)
         beta = how much of the original shows through the defect (transparency).
    """
    def __init__(self, texture_paths, cfg):
        self.texture_paths = texture_paths
        self.size = cfg['img_size']
        self.anomaly_prob = cfg['anomaly_prob']
        self.scale_min, self.scale_max = cfg['perlin_scale_min'], cfg['perlin_scale_max']
        self.threshold = cfg['perlin_threshold']
        self.beta_range = cfg['beta_range']

    def make_mask(self, rng):
        """Thresholded, randomly rotated Perlin noise -> float32 {0,1} (H, W)."""
        ry = 2 ** rng.randint(self.scale_min, self.scale_max)
        rx = 2 ** rng.randint(self.scale_min, self.scale_max)
        noise = perlin_noise_2d((self.size, self.size), (ry, rx), rng)
        # Random rotation, so the blobs are not aligned with the image axes
        angle = rng.uniform(-90, 90)
        R = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), angle, 1.0)
        noise = cv2.warpAffine(noise.astype(np.float32), R, (self.size, self.size),
                               borderMode=cv2.BORDER_REFLECT)
        return (noise > self.threshold).astype(np.float32)

    def load_texture(self, rng):
        """Random DTD texture, RGB float32 in [0, 1], with simple color jitter."""
        path = self.texture_paths[rng.randint(len(self.texture_paths))]
        tex = load_image(path, self.size).astype(np.float32) / 255.0   # same loader as the product images
        # Jitter (brightness, contrast, channel order) -> more diverse defect appearance
        tex = tex * rng.uniform(0.6, 1.4)                                 # brightness
        tex = (tex - tex.mean()) * rng.uniform(0.6, 1.4) + tex.mean()     # contrast
        tex = tex[..., rng.permutation(3)]                                # channel shuffle
        return np.clip(tex, 0, 1)

    def __call__(self, image, rng=np.random):
        """image: float32 (H, W, 3) in [0, 1].
        Returns (corrupted float32 (H,W,3), mask float32 (H,W), has_anomaly 0/1)."""
        if rng.rand() > self.anomaly_prob:
            return image.copy(), np.zeros(image.shape[:2], np.float32), 0.0

        # Coarse Perlin grids often stay below the threshold everywhere (about 6% of all
        # draws), which would silently lower the real anomaly rate: redraw a few times.
        for _ in range(5):
            mask = self.make_mask(rng)
            if mask.sum() > 0:
                break
        else:                    # still empty after 5 draws (very unlikely) -> treat as normal
            return image.copy(), mask, 0.0

        texture = self.load_texture(rng)
        beta = rng.uniform(*self.beta_range)
        M = mask[..., None]                                           # (H, W, 1) broadcasts over RGB
        corrupted = (1 - M) * image + (1 - beta) * (M * texture) + beta * (M * image)
        return corrupted.astype(np.float32), mask, 1.0


# Training dataset: clean image -> (clean, corrupted, mask)
# The generator is called inside __getitem__, so every epoch draws NEW random
# defects on the same clean images: the networks never see the same fake defect twice.

class TrainDataset(Dataset):
    """Normal training images, optionally corrupted by a fake-defect generator.

    augmenter: None (baseline AE: clean images only) or a FakeDefectGenerator instance (DRAEM: clean + corrupted images).
    """
    def __init__(self, images, augmenter=None):
        self.images = images
        self.augmenter = augmenter

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # No ImageNet mean/std normalization: we use no pretrained weights,
        # so there is no reason to match ImageNet statistics.
        clean = self.images[idx].astype(np.float32) / 255.0      # (H, W, 3) in [0, 1]
        sample = {'clean': torch.from_numpy(clean).permute(2, 0, 1)}
        if self.augmenter is not None:
            corrupted, mask, has_anomaly = self.augmenter(clean)
            sample['corrupted']   = torch.from_numpy(corrupted).permute(2, 0, 1)
            sample['mask']        = torch.from_numpy(mask)[None]  # (1, H, W)
            sample['has_anomaly'] = torch.tensor(has_anomaly, dtype=torch.float32)
        return sample
