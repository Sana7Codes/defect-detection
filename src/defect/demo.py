"""Demo: loads the trained DRAEM-lite models, scores any uploaded image and builds the result panel."""

import base64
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
        """image: numpy image of any size from the UI.
        Returns a dict with the 3 images to show (input, reconstruction, heatmap on top
        of the input), the image score, the threshold and the verdict."""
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

        recons, amaps = predict(models, 'draem', small[None], self.device, keep_recons=True)
        amap = amaps[0]                                  # defect probability of each pixel, between 0 and 1
        score = float(image_scores(amaps, self.cfg['map_smoothing_sigma'])[0])
        recon = (np.clip(recons[0], 0, 1) * 255).astype(np.uint8)

        # heatmap on top of the image: the color scale is fixed (0 = blue, 1 = red), so a
        # good image stays blue and doesn't get stretched to look like it has a defect
        heat = cv2.applyColorMap((np.clip(amap, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(small, 0.55, heat, 0.45, 0)

        return {'input': small, 'recon': recon, 'overlay': overlay, 'score': score,
                'threshold': threshold, 'verdict': 'DEFECTIVE' if score > threshold else 'NORMAL',
                'category': category}


def to_data_uri(image):
    """RGB uint8 image -> PNG inside a 'data:' link. The image is inside the HTML itself,
    so Gradio doesn't have to serve a file (on Colab the file link can come out broken)."""
    ok, png = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return 'data:image/png;base64,' + base64.b64encode(png.tobytes()).decode()


def result_html(r):
    """HTML panel for one result of DemoBackend.predict: verdict, score bar with the
    threshold, and the 3 images side by side."""
    defective = r['verdict'] == 'DEFECTIVE'
    color = '#d64545' if defective else '#2e9e5b'
    # score bar from 0 to 1 (the score is a probability), the black line is the threshold
    bar = (f"<div style='position:relative;height:14px;border-radius:7px;background:rgba(128,128,128,.25);margin:6px 0 2px'>"
           f"<div style='width:{100 * min(r['score'], 1):.1f}%;height:100%;border-radius:7px;background:{color}'></div>"
           f"<div style='position:absolute;top:-4px;left:{100 * min(r['threshold'], 1):.1f}%;width:2px;height:22px;background:currentColor'></div>"
           f"</div>")
    panels = ''.join(
        f"<figure style='margin:0;text-align:center'>"
        f"<img src='{to_data_uri(r[key])}' style='width:100%;max-width:240px;border-radius:6px'>"
        f"<figcaption style='font-size:13px;opacity:.8;margin-top:4px'>{caption}</figcaption></figure>"
        for key, caption in [('input', 'input (resized)'),
                             ('recon', 'reconstruction (repaired)'),
                             ('overlay', 'anomaly map (red = defect)')])
    return (f"<div style='font-family:inherit;color:inherit'>"
            f"<div style='display:inline-block;padding:6px 14px;border-radius:6px;background:{color};"
            f"color:white;font-weight:700;font-size:20px;letter-spacing:.5px'>{r['verdict']}</div>"
            f"<div style='margin-top:12px;font-size:14px'>score <b>{r['score']:.3f}</b> &nbsp;|&nbsp; "
            f"threshold {r['threshold']:.3f} (from the validation images of {r['category']})</div>"
            f"{bar}"
            f"<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px'>{panels}</div>"
            f"</div>")


def demo_example_indices(d):
    """Index of the first good and the first defective test image of a category."""
    return [int(np.where(d['test_labels'] == k)[0][0]) for k in (0, 1)]
