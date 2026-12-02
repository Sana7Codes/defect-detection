"""Losses (Section 4): reconstruction losses (MSE, SSIM) and the focal loss for the mask."""

import torch
import torch.nn.functional as F
from pytorch_msssim import ssim


# ---------------------------------------------------------------------------
# Reconstruction losses: MSE, SSIM, MSE + SSIM
# ---------------------------------------------------------------------------

def ssim_loss(pred, target):
    """1 - SSIM (11x11 Gaussian window, sigma 1.5: the standard SSIM settings).
    SSIM compares local luminance, contrast and STRUCTURE, so unlike MSE it
    penalizes blurry reconstructions even when the average pixel error is small."""
    return 1.0 - ssim(pred, target, data_range=1.0, size_average=True)


def reconstruction_loss(pred, target, kind):
    """kind: 'mse' | 'ssim' | 'mse+ssim' (plain sum, as in DRAEM)."""
    if kind == 'mse':
        return F.mse_loss(pred, target)
    if kind == 'ssim':
        return ssim_loss(pred, target)
    if kind == 'mse+ssim':
        return F.mse_loss(pred, target) + ssim_loss(pred, target)
    raise ValueError(f"unknown reconstruction loss: {kind}")


# ---------------------------------------------------------------------------
# Segmentation loss: binary focal loss (written by hand)
# ---------------------------------------------------------------------------

def focal_loss(logits, target, gamma=2.0, alpha=None):
    """Focal loss (Lin et al., 2017) for a 1-channel defect mask.

        FL = -(1 - p_t)^gamma * log(p_t),   p_t = probability given to the TRUE class

    WHY: defect pixels are a few % of the image. With plain cross-entropy the
    huge number of easy background pixels dominates the loss. The factor
    (1 - p_t)^gamma shrinks the loss of pixels that are already well classified,
    so training concentrates on the hard ones (defect pixels, borders).

    logits, target: (B, 1, H, W); target in {0, 1}. gamma = 0 gives plain BCE.
    alpha (optional): weight of the positive class, in (0, 1).
    """
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')  # = -log(p_t)
    p_t = torch.exp(-bce)
    loss = (1.0 - p_t) ** gamma * bce
    if alpha is not None:
        loss = (alpha * target + (1.0 - alpha) * (1.0 - target)) * loss
    return loss.mean()
