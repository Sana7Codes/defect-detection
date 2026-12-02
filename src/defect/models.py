"""Networks (Section 3): building blocks, reconstruction network, discriminative U-Net, factory.

All networks are written from scratch (no pretrained weights, no attention).
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Building blocks shared by all networks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """(Conv 3x3 -> BatchNorm -> ReLU) x 2. Keeps the spatial size (padding=1).
    bias=False on the convolutions: BatchNorm has its own shift, a conv bias would be redundant."""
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
    """Bilinear upsampling x2, then a ConvBlock.
    Upsample + conv (instead of a transposed convolution) avoids checkerboard artifacts."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.up(x))


def count_params(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Reconstruction network (Network 1, also the baseline AE)
# ---------------------------------------------------------------------------

class ReconstructionNet(nn.Module):
    """Maps a (possibly corrupted) image to a defect-free reconstruction.

    256x256x3 -> [4 x (ConvBlock + MaxPool)] -> 16x16 x `bottleneck` -> [4 x UpBlock] -> 256x256x3

    WHY no skip connections: with skips, the network could copy the input
    (defect included) straight to the output. Forcing everything through the
    16x16 bottleneck makes it keep only what it knows about NORMAL appearance.

    The same class is used for the baseline autoencoder.
    """
    def __init__(self, base=32, bottleneck=256):
        super().__init__()
        b = base
        self.enc1 = ConvBlock(3, b)            # 256 x 256
        self.enc2 = ConvBlock(b, 2 * b)        # 128 x 128
        self.enc3 = ConvBlock(2 * b, 4 * b)    #  64 x  64
        self.enc4 = ConvBlock(4 * b, 8 * b)    #  32 x  32
        self.bott = ConvBlock(8 * b, bottleneck)  # 16 x 16  <- information bottleneck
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
        # Sigmoid: images live in [0, 1], so the output is constrained to the same range.
        return torch.sigmoid(self.out(x))

    def forward(self, x):
        return self.decode(self.encode(x))


# ---------------------------------------------------------------------------
# Discriminative U-Net (Network 2)
# ---------------------------------------------------------------------------

class DiscriminativeUNet(nn.Module):
    """Predicts a pixel-wise defect mask from concat(input image, reconstruction).

    Input : 6 channels = image (3) + reconstruction (3)
    Output: 1 channel of LOGITS (apply sigmoid to get the defect probability).

    WHY skip connections here (and not in the reconstruction network): this
    network must LOCALIZE precisely. Skips bring fine spatial detail from the
    encoder directly to the decoder, giving sharp mask borders.
    WHY it sees both images: a defect is "where input and reconstruction
    disagree"; the network learns that comparison instead of us hand-picking
    a distance (MSE, SSIM...).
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
        # Decoder blocks take [upsampled features, skip features] concatenated on channels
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


# ---------------------------------------------------------------------------
# Model factory: one function builds either system
# ---------------------------------------------------------------------------

def build_models(model_type, *, recon_base, bottleneck, disc_base):
    """Return the networks of one system as an nn.ModuleDict (so .to(), .train(),
    .state_dict() act on all of them at once).

    'ae'    -> {'recon'}           baseline autoencoder (same architecture as the reconstruction net)
    'draem' -> {'recon', 'disc'}   DRAEM-lite

    The sizes are keyword-only (the `*`): build_models('draem', recon_base=32, bottleneck=256, disc_base=32).
    """
    nets = {'recon': ReconstructionNet(recon_base, bottleneck)}
    if model_type == 'draem':
        nets['disc'] = DiscriminativeUNet(6, disc_base)
    elif model_type != 'ae':
        raise ValueError(f"unknown model_type: {model_type}")
    return nn.ModuleDict(nets)
