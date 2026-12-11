import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SiameseEncoder(nn.Module):
    def __init__(self, in_channels: int = 7, base_ch: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor):
        f1 = self.enc1(x)
        f2 = self.enc2(self.pool(f1))
        f3 = self.enc3(self.pool(f2))
        f4 = self.enc4(self.pool(f3))
        return f1, f2, f3, f4


class FCSiamDiff(nn.Module):
    """Siamese U-Net using absolute feature differences |F(T2) - F(T1)|."""

    def __init__(self, in_channels: int = 7, base_ch: int = 32):
        super().__init__()
        self.encoder = SiameseEncoder(in_channels, base_ch)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        e1_1, e1_2, e1_3, e1_4 = self.encoder(t1)
        e2_1, e2_2, e2_3, e2_4 = self.encoder(t2)

        d4 = torch.abs(e2_4 - e1_4)
        d3 = self.dec3(torch.cat([self.up3(d4), torch.abs(e2_3 - e1_3)], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), torch.abs(e2_2 - e1_2)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), torch.abs(e2_1 - e1_1)], dim=1))
        return self.head(d1)


class FCSiamConc(nn.Module):
    """Siamese U-Net concatenating [F(T1), F(T2), |F(T2) - F(T1)|] for context-aware fusion."""

    def __init__(self, in_channels: int = 7, base_ch: int = 32):
        super().__init__()
        self.encoder = SiameseEncoder(in_channels, base_ch)
        self.up3 = nn.ConvTranspose2d(base_ch * 24, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch * 4 + base_ch * 12, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 2 + base_ch * 6, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch + base_ch * 3, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    @staticmethod
    def _fuse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([a, b, torch.abs(b - a)], dim=1)

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        e1_1, e1_2, e1_3, e1_4 = self.encoder(t1)
        e2_1, e2_2, e2_3, e2_4 = self.encoder(t2)

        f4 = self._fuse(e1_4, e2_4)
        d3 = self.dec3(torch.cat([self.up3(f4), self._fuse(e1_3, e2_3)], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), self._fuse(e1_2, e2_2)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), self._fuse(e1_1, e2_1)], dim=1))
        return self.head(d1)

class SiameseMobileNetV2(nn.Module):
    """
    Adapts ImageNet-pretrained MobileNetV2 into a 7-channel Siamese U-Net
    for bitemporal multi-modal (Sentinel-2 + Sentinel-1) change detection.
    """

    def __init__(self, in_channels: int = 7, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights).features

        # Adapt first conv layer from 3 RGB channels to 7 multi-modal channels
        old_conv = backbone[0][0]
        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, :3] = old_conv.weight
                new_conv.weight[:, 3:] = mean_w.repeat(1, in_channels - 3, 1, 1)
        backbone[0][0] = new_conv

        # Multi-scale feature stages: strides 2, 4, 8, 16
        self.stage1 = backbone[:2]    # out: 16 ch, 128x128
        self.stage2 = backbone[2:4]   # out: 24 ch, 64x64
        self.stage3 = backbone[4:7]   # out: 32 ch, 32x32
        self.stage4 = backbone[7:14]  # out: 96 ch, 16x16

        # U-Net decoder over |F(T2) - F(T1)|
        self.up3 = nn.ConvTranspose2d(96, 32, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(64, 32)
        self.up2 = nn.ConvTranspose2d(32, 24, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(48, 24)
        self.up1 = nn.ConvTranspose2d(24, 16, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(32, 16)
        self.up0 = nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def _encode(self, x: torch.Tensor):
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        e1_1, e1_2, e1_3, e1_4 = self._encode(t1)
        e2_1, e2_2, e2_3, e2_4 = self._encode(t2)

        d4 = torch.abs(e2_4 - e1_4)
        d3 = self.dec3(torch.cat([self.up3(d4), torch.abs(e2_3 - e1_3)], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), torch.abs(e2_2 - e1_2)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), torch.abs(e2_1 - e1_1)], dim=1))
        return self.head(self.up0(d1))