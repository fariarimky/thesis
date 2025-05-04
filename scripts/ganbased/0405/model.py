import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralNormConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.utils.spectral_norm(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding)
        )
        self.norm = nn.InstanceNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y_avg = self.avg_pool(x).view(b, c)
        y_max = self.max_pool(x).view(b, c)

        y_avg = self.fc(y_avg).view(b, c, 1, 1)
        y_max = self.fc(y_max).view(b, c, 1, 1)

        return x * (y_avg + y_max)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, downsample=True):
        super().__init__()
        stride = 2 if downsample else 1

        self.conv1 = SpectralNormConv(in_ch, out_ch, 3, stride, 1)
        self.conv2 = SpectralNormConv(out_ch, out_ch, 3, 1, 1)
        self.attn = ChannelAttention(out_ch)

        self.shortcut = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_ch, out_ch, 1, stride)),
            nn.InstanceNorm2d(out_ch)
        ) if in_ch != out_ch or downsample else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attn(x)
        return x + residual


class UNetGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = ResidualBlock(1, 64)
        self.enc2 = ResidualBlock(64, 128)
        self.enc3 = ResidualBlock(128, 256)
        self.enc4 = ResidualBlock(256, 512)

        # Bottleneck with dilated convs
        self.bottleneck = nn.Sequential(
            ResidualBlock(512, 512, downsample=False),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Conv2d(512, 512, 3, padding=4, dilation=4),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2),
            ChannelAttention(512)
        )

        # Decoder
        self.dec1 = self._upblock(512, 256)
        self.dec2 = self._upblock(512, 128)
        self.dec3 = self._upblock(256, 64)
        self.dec4 = self._upblock(128, 32)

        # Output with noise gate
        self.output = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.InstanceNorm2d(16),
            nn.LeakyReLU(0.2),
            NoiseGateLayer(),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Tanh()
        )

    def _upblock(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # Bottleneck
        x = self.bottleneck(e4)

        # Decoder with skip connections
        x = self.dec1(x)
        x = torch.cat([x, e3], dim=1)

        x = self.dec2(x)
        x = torch.cat([x, e2], dim=1)

        x = self.dec3(x)
        x = torch.cat([x, e1], dim=1)

        x = self.dec4(x)
        return self.output(x)


class NoiseGateLayer(nn.Module):
    def __init__(self, threshold=0.05):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(threshold))

    def forward(self, x):
        # Soft thresholding
        return torch.sign(x) * F.relu(torch.abs(x) - self.threshold)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        # Spectral normalization on all convolutional layers
        self.conv1 = nn.utils.spectral_norm(nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=2))
        self.conv2 = nn.utils.spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=2))
        self.conv3 = nn.utils.spectral_norm(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=2))
        self.conv4 = nn.utils.spectral_norm(nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=2))

        # Instance normalization for stable training
        self.norm1 = nn.InstanceNorm2d(64)
        self.norm2 = nn.InstanceNorm2d(128)
        self.norm3 = nn.InstanceNorm2d(256)
        self.norm4 = nn.InstanceNorm2d(512)

        # LeakyReLU activation
        self.leaky_relu = nn.LeakyReLU(0.2)

        # PatchGAN output (real/fake per patch)
        self.output = nn.utils.spectral_norm(nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=2))

        # Frequency-domain discriminator branch
        self.freq_conv1 = nn.utils.spectral_norm(nn.Conv2d(1, 32, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0)))
        self.freq_norm1 = nn.InstanceNorm2d(32)
        self.freq_output = nn.utils.spectral_norm(nn.Conv2d(32, 1, kernel_size=(3, 1), stride=1, padding=(1, 0)))

    def forward(self, x):
        # Main temporal path
        x_t = self.leaky_relu(self.norm1(self.conv1(x)))
        x_t = self.leaky_relu(self.norm2(self.conv2(x_t)))
        x_t = self.leaky_relu(self.norm3(self.conv3(x_t)))
        x_t = self.leaky_relu(self.norm4(self.conv4(x_t)))
        temporal_out = self.output(x_t)

        # Frequency analysis path
        x_f = x.permute(0, 1, 3, 2)  # Swap time and frequency dimensions
        x_f = self.leaky_relu(self.freq_norm1(self.freq_conv1(x_f)))
        freq_out = self.freq_output(x_f)

        # Combine both discriminator outputs
        return temporal_out + freq_out.permute(0, 1, 3, 2)  # Return to original dimensions