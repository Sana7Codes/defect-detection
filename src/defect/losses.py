"""Losses: MSE and SSIM for the reconstruction, focal loss for the defect mask."""

import torch
import torch.nn.functional as F
from pytorch_msssim import ssim


# Reconstruction losses

def ssim_loss(pred, target):
    """1 - SSIM, with the usual settings (11x11 gaussian window, sigma 1.5).
    SSIM looks at local structure, not just pixel values, so it punishes
    blurry reconstructions that MSE would still find okay."""
    return 1.0 - ssim(pred, target, data_range=1.0, size_average=True)


def reconstruction_loss(pred, target, kind):
    """kind is 'mse', 'ssim' or 'mse+ssim' (just the sum of both, like in DRAEM)."""
    if kind == 'mse':
        return F.mse_loss(pred, target)
    if kind == 'ssim':
        return ssim_loss(pred, target)
    if kind == 'mse+ssim':
        return F.mse_loss(pred, target) + ssim_loss(pred, target)
    raise ValueError(f"unknown reconstruction loss: {kind}")


# Segmentation loss

def focal_loss(logits, target, gamma=2.0, alpha=None):
    """Focal loss (Lin et al., 2017) for the 1-channel defect mask.

        FL = -(1 - p_t)^gamma * log(p_t)   with p_t = probability of the true class

    Defect pixels are only a few % of the image, so with normal cross-entropy
    the easy background pixels take over the loss. (1 - p_t)^gamma makes the
    loss of easy pixels very small, so training focuses on the hard ones
    (defects and their borders).

    logits and target are (B, 1, H, W), target is 0 or 1. gamma = 0 gives normal BCE.
    alpha is optional: a weight for the defect class, between 0 and 1.
    """
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')  # this is -log(p_t)
    p_t = torch.exp(-bce)
    loss = (1.0 - p_t) ** gamma * bce
    if alpha is not None:
        loss = (alpha * target + (1.0 - alpha) * (1.0 - target)) * loss
    return loss.mean()
