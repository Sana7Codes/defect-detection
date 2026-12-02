"""Demo: loads the trained DRAEM-lite models and scores any uploaded image."""

import os

import cv2
import numpy as np
import pandas as pd

from .evaluate import image_scores, predict
from .experiments import results_config_id, results_csv
from .train import ckpt_path, load_run, run_name


class DemoBackend:
    """Keeps the settings and the loaded models. The UI calls `predict(image, category)`.

    The models are kept in memory per checkpoint version (date the file was modified), so if
    we retrain a model the demo uses the new one without restarting. The threshold is read
    again at each call, and only if it was computed with the current settings (same results_config_id).
    """
    def __init__(self, cfg, device, loss_kind='ssim', bottleneck=None):
        self.cfg = cfg
        self.device = device
        self.loss_kind = loss_kind
        self.bottleneck = bottleneck or cfg['bottleneck']
        self._cache = {}   # (category, checkpoint date) -> models

    def get_model(self, category):
        """The DRAEM-lite model of a category and its saved validation threshold."""
        name = run_name('draem', category, self.loss_kind, self.bottleneck)
        path = ckpt_path(self.cfg['ckpt_dir'], name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"No checkpoint at {path}: train {name} in Section 7 first.")
        key = (category, os.path.getmtime(path))
        if key not in self._cache:
            self._cache.clear()  # we don't need the older version anymore
            self._cache[key] = load_run('draem', category, self.cfg, self.device,
                                        self.loss_kind, self.bottleneck)
        table = pd.read_csv(results_csv(self.cfg))
        rows = table[table['run'] == name]
        if len(rows) == 0 or 'config_id' not in rows or rows.iloc[0]['config_id'] != results_config_id(self.cfg):
            raise RuntimeError(f"No threshold for {name} under the current settings: "
                               f"run its experiment in Section 7 first.")
        return self._cache[key], float(rows.iloc[0]['threshold'])

    def predict(self, image, category):
        """image: numpy image of any size from the UI. Returns (overlay, score text, verdict text)."""
        if image is None:
            return None, '', 'Please upload an image.'
        models, threshold = self.get_model(category)

        # same preprocessing as for the datasets: RGB uint8, resized to img_size with INTER_AREA
        image = np.asarray(image)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)       # grayscale to RGB
        image = image[..., :3]                           # remove the alpha channel if there is one
        if image.dtype != np.uint8:
            image = image.astype(np.float64)
            if image.max() <= 1.0:                          # float image between 0 and 1
                image = image * 255.0
            elif image.max() > 255.0:                       # 16-bit image (or more): rescale it, don't cut it
                image = image * (255.0 / (65535.0 if image.max() <= 65535.0 else image.max()))
            image = np.clip(image, 0, 255).astype(np.uint8)
        size = self.cfg['img_size']
        small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)

        _, amaps = predict(models, 'draem', small[None], self.device, keep_recons=False)
        amap = amaps[0]                                  # defect probability of each pixel, between 0 and 1
        score = float(image_scores(amaps, self.cfg['map_smoothing_sigma'])[0])

        # heatmap on top of the image: the color scale is fixed (0 = blue, 1 = red), so a
        # good image stays blue and doesn't get stretched to look like it has a defect
        heat = cv2.applyColorMap((np.clip(amap, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(small, 0.55, heat, 0.45, 0)

        verdict = 'DEFECTIVE' if score > threshold else 'NORMAL'
        return overlay, f"{score:.4f} (threshold {threshold:.4f})", verdict


def demo_example_indices(d):
    """Index of the first good and the first defective test image of a category."""
    return [int(np.where(d['test_labels'] == k)[0][0]) for k in (0, 1)]
