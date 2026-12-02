"""Fake defect generator: DTD textures, Perlin noise and the training dataset.

The U-Net has to learn where the defects are, but we have no defects in the training set.
So we make fake ones: Perlin noise blobs filled with random DTD textures.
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
    """Downloads and extracts the DTD archive on the local disk (skipped if already done).
    Returns the sorted list of all the texture images (jpg).
    The archive is saved on Drive, so we only download it the first time."""
    archive_drive = os.path.join(dtd_drive, 'dtd-r1.0.1.tar.gz')
    archive_local = '/content/dtd-r1.0.1.tar.gz'
    done_marker = os.path.join(dtd_local, '.extracted_ok')

    if not os.path.exists(done_marker):
        shutil.rmtree(os.path.join(dtd_local, 'dtd'), ignore_errors=True)   # remove a half extraction if there is one
        if os.path.exists(archive_drive):
            print("Copying cached DTD archive from Drive ...")
            shutil.copy(archive_drive, archive_local)
        else:
            print("Downloading DTD from the official site ...")
            subprocess.run(['wget', '-q', '-O', archive_local, DTD_URL], check=True)
            os.makedirs(dtd_drive, exist_ok=True)
            shutil.copy(archive_local, archive_drive)   # keep it on Drive for next time
            print("Cached archive on Drive:", archive_drive)
        os.makedirs(dtd_local, exist_ok=True)
        subprocess.run(['tar', '-xzf', archive_local, '-C', dtd_local], check=True)
        os.remove(archive_local)
        open(done_marker, 'w').close()

    return sorted(glob.glob(os.path.join(dtd_local, 'dtd', 'images', '*', '*.jpg')))


# Perlin noise is a smooth random noise. How it works:
#  1. We put a grid on the image (res cells per axis) and give a random
#     gradient vector to each corner of the grid.
#  2. For each pixel we take the dot product between its distance to each of the
#     4 corners around it and the gradient of that corner, so we get 4 values.
#  3. We mix the 4 values with a smooth "fade" curve so we don't see the grid.
#     Small res = big blobs, big res = small blobs.

def fade(t):
    """Perlin's fade curve 6t^5 - 15t^4 + 10t^3. Its 1st and 2nd derivatives are 0
    at t=0 and t=1, so the cells connect smoothly."""
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def perlin_noise_2d(shape, res, rng):
    """Perlin noise of size `shape` (H, W) with `res` (ry, rx) grid cells per axis.
    Values are around [-1, 1]."""
    H, W = shape
    ry, rx = res
    # position of each pixel on the grid, e.g. y between 0 and ry
    ys = np.arange(H) * ry / H
    xs = np.arange(W) * rx / W
    gy, gx = np.meshgrid(ys, xs, indexing='ij')
    iy, ix = gy.astype(int), gx.astype(int)      # the grid cell of the pixel
    fy, fx = gy - iy, gx - ix                    # position inside the cell, between 0 and 1

    # random gradient (unit vector) at each of the (ry+1) x (rx+1) corners
    angles = 2 * np.pi * rng.rand(ry + 1, rx + 1)
    grad_y, grad_x = np.sin(angles), np.cos(angles)

    def corner_dot(dy, dx):
        """Dot product between the corner gradient and the distance from the pixel to that corner."""
        cy, cx = iy + dy, ix + dx
        return grad_y[cy, cx] * (fy - dy) + grad_x[cy, cx] * (fx - dx)

    n00, n01 = corner_dot(0, 0), corner_dot(0, 1)
    n10, n11 = corner_dot(1, 0), corner_dot(1, 1)

    # smooth mix of the 4 corners
    uy, ux = fade(fy), fade(fx)
    top    = n00 * (1 - ux) + n01 * ux
    bottom = n10 * (1 - ux) + n11 * ux
    return np.sqrt(2) * (top * (1 - uy) + bottom * uy)


# Fake defect generator
class FakeDefectGenerator:
    """Takes a clean image and returns (corrupted image, defect mask, has_anomaly).

    Steps (simplified version of DRAEM):
      1. With probability 1 - anomaly_prob we return the clean image as it is,
         so the networks also see good images and learn to say "no defect".
      2. Perlin noise with a random scale (2**k cells per axis, x and y separately),
         rotated randomly, then thresholded to get the blob mask M.
      3. A random DTD texture A with small color changes.
      4. Mix:  I_a = (1-M)*I + (1-beta)*(M*A) + beta*(M*I),  beta ~ U(beta_range)
         beta = how much of the original image we still see in the defect.
    """
    def __init__(self, texture_paths, cfg):
        self.texture_paths = texture_paths
        self.size = cfg['img_size']
        self.anomaly_prob = cfg['anomaly_prob']
        self.scale_min, self.scale_max = cfg['perlin_scale_min'], cfg['perlin_scale_max']
        self.threshold = cfg['perlin_threshold']
        self.beta_range = cfg['beta_range']

    def make_mask(self, rng):
        """Rotated and thresholded Perlin noise, gives a float32 {0,1} mask (H, W)."""
        ry = 2 ** rng.randint(self.scale_min, self.scale_max)
        rx = 2 ** rng.randint(self.scale_min, self.scale_max)
        noise = perlin_noise_2d((self.size, self.size), (ry, rx), rng)
        # random rotation so the blobs don't follow the image axes
        angle = rng.uniform(-90, 90)
        R = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), angle, 1.0)
        noise = cv2.warpAffine(noise.astype(np.float32), R, (self.size, self.size),
                               borderMode=cv2.BORDER_REFLECT)
        return (noise > self.threshold).astype(np.float32)

    def load_texture(self, rng):
        """Random DTD texture, RGB float32 between 0 and 1, with small color changes."""
        path = self.texture_paths[rng.randint(len(self.texture_paths))]
        tex = load_image(path, self.size).astype(np.float32) / 255.0   # same loader as for the product images
        # change brightness, contrast and channel order so the defects look more different
        tex = tex * rng.uniform(0.6, 1.4)                                 # brightness
        tex = (tex - tex.mean()) * rng.uniform(0.6, 1.4) + tex.mean()     # contrast
        tex = tex[..., rng.permutation(3)]                                # shuffle the channels
        return np.clip(tex, 0, 1)

    def __call__(self, image, rng=np.random):
        """image: float32 (H, W, 3) between 0 and 1.
        Returns (corrupted float32 (H,W,3), mask float32 (H,W), has_anomaly 0/1)."""
        if rng.rand() > self.anomaly_prob:
            return image.copy(), np.zeros(image.shape[:2], np.float32), 0.0

        # with a big grid the noise sometimes stays under the threshold everywhere (~6% of
        # the time), so there would be fewer defects than planned. We try again a few times.
        for _ in range(5):
            mask = self.make_mask(rng)
            if mask.sum() > 0:
                break
        else:                    # still empty after 5 tries (very rare), we keep the image as good
            return image.copy(), mask, 0.0

        texture = self.load_texture(rng)
        beta = rng.uniform(*self.beta_range)
        M = mask[..., None]                                           # (H, W, 1) so it works on the 3 channels
        corrupted = (1 - M) * image + (1 - beta) * (M * texture) + beta * (M * image)
        return corrupted.astype(np.float32), mask, 1.0


# Training dataset: clean image -> (clean, corrupted, mask)
# The generator is called in __getitem__, so each epoch gets new random defects
# on the same images. The networks never see the same fake defect twice.

class TrainDataset(Dataset):
    """Good training images, with fake defects added if there is a generator.

    augmenter: None for the baseline AE (clean images only), or a FakeDefectGenerator for DRAEM (clean + corrupted).
    """
    def __init__(self, images, augmenter=None):
        self.images = images
        self.augmenter = augmenter

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # no ImageNet normalization: we don't use pretrained weights so there's no need
        clean = self.images[idx].astype(np.float32) / 255.0      # (H, W, 3) between 0 and 1
        sample = {'clean': torch.from_numpy(clean).permute(2, 0, 1)}
        if self.augmenter is not None:
            corrupted, mask, has_anomaly = self.augmenter(clean)
            sample['corrupted']   = torch.from_numpy(corrupted).permute(2, 0, 1)
            sample['mask']        = torch.from_numpy(mask)[None]  # (1, H, W)
            sample['has_anomaly'] = torch.tensor(has_anomaly, dtype=torch.float32)
        return sample
