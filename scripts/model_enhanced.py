import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(B, -1, H * W)
        v = self.value(x).view(B, -1, H * W)
        attn = F.softmax(torch.bmm(q, k), dim=-1)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=True):
        super().__init__()
        self.downsample = downsample
        stride = 2 if downsample else 1

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.norm1 = nn.InstanceNorm2d(out_channels)
        self.norm2 = nn.InstanceNorm2d(out_channels)
        self.relu = nn.ReLU()

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride),
            nn.InstanceNorm2d(out_channels)
        ) if in_channels != out_channels or downsample else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return x + residual


class UNetGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        # Downsampling
        self.down1 = ResidualBlock(1, 32)
        self.down2 = ResidualBlock(32, 64)
        self.down3 = ResidualBlock(64, 128)
        self.down4 = ResidualBlock(128, 256)
        self.down5 = ResidualBlock(256, 512)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock(512, 1024),
            SelfAttention(1024),
            ResidualBlock(1024, 1024, downsample=False)
        )

        # Upsampling (note the increased in_ch due to skip connection concatenation)
        self.up1 = self._upblock(1024, 512)
        self.up2 = self._upblock(512 + 256, 256)
        self.up3 = self._upblock(256 + 128, 128)
        self.up4 = self._upblock(128 + 64, 64)
        self.up5 = self._upblock(64 + 32, 32)

        self.final = nn.Sequential(
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Tanh()
        )

    def _upblock(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU()
        )

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)

        # Bottleneck
        x = self.bottleneck(d5)

        # Decoder with concatenated skip connections
        x = self.up1(x)
        x = F.interpolate(x, size=d4.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, d4], dim=1)

        x = self.up2(x)
        x = F.interpolate(x, size=d3.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, d3], dim=1)

        x = self.up3(x)
        x = F.interpolate(x, size=d2.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, d2], dim=1)

        x = self.up4(x)
        x = F.interpolate(x, size=d1.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, d1], dim=1)

        x = self.up5(x)
        return self.final(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(1, 64, 4, stride=2, padding=2)),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=2)),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Conv2d(128, 256, 4, stride=2, padding=2)),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Conv2d(256, 512, 4, stride=1, padding=2)),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2),

            nn.Conv2d(512, 1, 4, stride=1, padding=2)
        )

    def forward(self, x):
        return self.main(x)
