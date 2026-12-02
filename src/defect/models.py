"""The networks: building blocks, reconstruction network, U-Net and the function that builds them.

Everything is written from scratch (no pretrained weights, no attention).
"""

import torch
import torch.nn as nn


# Building blocks used by all the networks

class ConvBlock(nn.Module):
    """(Conv 3x3 -> BatchNorm -> ReLU) x 2. The size stays the same (padding=1).
    bias=False in the convs because BatchNorm already adds its own shift."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    """Bilinear upsampling x2 then a ConvBlock.
    We use upsample + conv and not a transposed conv to avoid checkerboard artifacts."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.up(x))


def count_params(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Reconstruction network (network 1, also used as the baseline AE)

class ReconstructionNet(nn.Module):
    """Takes an image (maybe with a defect) and rebuilds it without the defect.

    256x256x3 -> [4 x (ConvBlock + MaxPool)] -> 16x16 x `bottleneck` -> [4 x UpBlock] -> 256x256x3

    No skip connections on purpose: with skips the network could just copy the input
    (with the defect) to the output. Going through the 16x16 bottleneck forces it to
    only keep what a normal image looks like.

    We use the same class for the baseline autoencoder.
    """
    def __init__(self, base=32, bottleneck=256):
        super().__init__()
        b = base
        self.enc1 = ConvBlock(3, b)            # 256 x 256
        self.enc2 = ConvBlock(b, 2 * b)        # 128 x 128
        self.enc3 = ConvBlock(2 * b, 4 * b)    #  64 x  64
        self.enc4 = ConvBlock(4 * b, 8 * b)    #  32 x  32
        self.bott = ConvBlock(8 * b, bottleneck)  # 16 x 16, the bottleneck
        self.pool = nn.MaxPool2d(2)
        self.dec4 = UpBlock(bottleneck, 8 * b)  #  32 x  32
        self.dec3 = UpBlock(8 * b, 4 * b)       #  64 x  64
        self.dec2 = UpBlock(4 * b, 2 * b)       # 128 x 128
        self.dec1 = UpBlock(2 * b, b)           # 256 x 256
        self.out = nn.Conv2d(b, 3, kernel_size=1)

    def encode(self, x):
        x = self.enc1(x)
        x = self.enc2(self.pool(x))
        x = self.enc3(self.pool(x))
        x = self.enc4(self.pool(x))
        return self.bott(self.pool(x))

    def decode(self, z):
        x = self.dec1(self.dec2(self.dec3(self.dec4(z))))
        # sigmoid so the output is between 0 and 1 like the images
        return torch.sigmoid(self.out(x))

    def forward(self, x):
        return self.decode(self.encode(x))


# Discriminative U-Net (network 2)

class DiscriminativeUNet(nn.Module):
    """Predicts the defect mask from concat(input image, reconstruction).

    Input : 6 channels = image (3) + reconstruction (3)
    Output: 1 channel of logits (sigmoid gives the defect probability).

    Here we use skip connections because this network has to localize the defect
    precisely. The skips bring the fine details from the encoder to the decoder,
    so the mask borders are sharp.
    It gets both images because a defect is where the input and the reconstruction
    are different. The network learns how to compare them, we don't have to pick
    a distance ourselves (MSE, SSIM...).
    """
    def __init__(self, in_ch=6, base=32):
        super().__init__()
        b = base
        self.enc1 = ConvBlock(in_ch, b)        # 256
        self.enc2 = ConvBlock(b, 2 * b)        # 128
        self.enc3 = ConvBlock(2 * b, 4 * b)    #  64
        self.enc4 = ConvBlock(4 * b, 8 * b)    #  32
        self.bott = ConvBlock(8 * b, 8 * b)    #  16
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        # each decoder block gets [upsampled features, skip features] stacked on the channels
        self.dec4 = ConvBlock(8 * b + 8 * b, 4 * b)   #  32
        self.dec3 = ConvBlock(4 * b + 4 * b, 2 * b)   #  64
        self.dec2 = ConvBlock(2 * b + 2 * b, b)       # 128
        self.dec1 = ConvBlock(b + b, b)               # 256
        self.out = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        z = self.bott(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up(z), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return self.out(d1)


# One function to build either system

def build_models(model_type, *, recon_base, bottleneck, disc_base):
    """Returns the networks of one system in an nn.ModuleDict (so .to(), .train()
    and .state_dict() work on all of them at once).

    'ae'    -> {'recon'}           baseline autoencoder (same architecture as the reconstruction net)
    'draem' -> {'recon', 'disc'}   DRAEM-lite

    The sizes have to be given by name (because of the `*`),
    e.g. build_models('draem', recon_base=32, bottleneck=256, disc_base=32).
    """
    nets = {'recon': ReconstructionNet(recon_base, bottleneck)}
    if model_type == 'draem':
        nets['disc'] = DiscriminativeUNet(6, disc_base)
    elif model_type != 'ae':
        raise ValueError(f"unknown model_type: {model_type}")
    return nn.ModuleDict(nets)
