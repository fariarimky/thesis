# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

def center_crop(source, target):
    _, _, h, w = target.shape
    return source[:, :, :h, :w]

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = out + residual
        out = self.relu(out)
        return out

class SelfAttention2d(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention2d, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
        self.out_conv = nn.Conv2d(in_channels // 2, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        # Compute query, key, and value projections
        proj_query = self.query_conv(x).view(B, -1, H * W)   # [B, C/8, N]
        proj_key = self.key_conv(x).view(B, -1, H * W)       # [B, C/8, N]
        proj_query = proj_query.permute(0, 2, 1)             # [B, N, C/8]
        energy = torch.bmm(proj_query, proj_key)             # [B, N, N]
        attention = F.softmax(energy, dim=-1)                # attention map
        proj_value = self.value_conv(x).view(B, -1, H * W)   # [B, C/2, N]
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # [B, C/2, N]
        out = out.view(B, -1, H, W)                          # [B, C/2, H, W]
        out = self.out_conv(out)                             # [B, C, H, W]
        # Residual connection with learnable scaling
        out = self.gamma * out + x
        return out

class Generator(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super(Generator, self).__init__()
        # Encoder (downsampling path)
        self.conv_in = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.down1 = nn.Conv2d(base_channels, base_channels*2, kernel_size=4, stride=2, padding=1)
        self.down2 = nn.Conv2d(base_channels*2, base_channels*4, kernel_size=4, stride=2, padding=1)
        self.down3 = nn.Conv2d(base_channels*4, base_channels*8, kernel_size=4, stride=2, padding=1)
        self.down4 = nn.Conv2d(base_channels*8, base_channels*16, kernel_size=4, stride=2, padding=1)
        # Residual blocks at each encoder level (after downsampling)
        self.res1 = ResidualBlock(base_channels*2)
        self.res2 = ResidualBlock(base_channels*4)
        self.res3 = ResidualBlock(base_channels*8)
        self.res4 = ResidualBlock(base_channels*16)
        # Bottleneck attention
        self.attn = SelfAttention2d(base_channels*16)
        # Decoder (upsampling path)
        self.up4 = nn.ConvTranspose2d(base_channels*16, base_channels*8, kernel_size=4, stride=2, padding=1, output_padding=(0, 1))
        self.up3 = nn.ConvTranspose2d(base_channels*8, base_channels*4, kernel_size=4, stride=2, padding=1, output_padding=(0, 1))
        self.up2 = nn.ConvTranspose2d(base_channels*4, base_channels*2, kernel_size=4, stride=2, padding=1)
        self.up1 = nn.ConvTranspose2d(base_channels*2, base_channels, kernel_size=4, stride=2, padding=1)
        # Convolutions after skip concatenations to refine features
        self.conv4 = nn.Conv2d(base_channels*8 * 2, base_channels*8, kernel_size=3, padding=1)  # after up4 + skip3
        self.conv3 = nn.Conv2d(base_channels*4 * 2, base_channels*4, kernel_size=3, padding=1)  # after up3 + skip2
        self.conv2 = nn.Conv2d(base_channels*2 * 2, base_channels*2, kernel_size=3, padding=1)  # after up2 + skip1
        self.conv1 = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)      # after up1 + skip0
        # Output layer
        self.conv_out = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        # Encoder forward
        x0 = self.relu(self.conv_in(x))        # [B, base, 80, T]
        d1 = self.relu(self.down1(x0))         # [B, base*2, 40, T/2]
        d1 = self.res1(d1)
        d2 = self.relu(self.down2(d1))         # [B, base*4, 20, T/4]
        d2 = self.res2(d2)
        d3 = self.relu(self.down3(d2))         # [B, base*8, 10, T/8]
        d3 = self.res3(d3)
        d4 = self.relu(self.down4(d3))         # [B, base*16, 5, T/16]
        d4 = self.res4(d4)
        # Bottleneck with attention
        b = self.attn(d4)
        # Decoder forward with skip connections
        u4 = self.relu(self.up4(b))            # [B, base*8, 10, T/8]
        u4 = center_crop(u4, d3)
        u4 = torch.cat((u4, d3), dim=1)        # concat skip from d3
        u4 = self.relu(self.conv4(u4))         # [B, base*8, 10, T/8]
        u3 = self.relu(self.up3(u4))           # [B, base*4, 20, T/4]
        u3 = center_crop(u3, d2)
        u3 = torch.cat((u3, d2), dim=1)
        u3 = self.relu(self.conv3(u3))         # [B, base*4, 20, T/4]
        u2 = self.relu(self.up2(u3))           # [B, base*2, 40, T/2]
        u2 = center_crop(u2, d1)
        u2 = torch.cat((u2, d1), dim=1)
        u2 = self.relu(self.conv2(u2))         # [B, base*2, 40, T/2]
        u1 = self.relu(self.up1(u2))           # [B, base, 80, T]
        u1 = center_crop(u1, x0)
        u1 = torch.cat((u1, x0), dim=1)
        u1 = self.relu(self.conv1(u1))         # [B, base, 80, T]
        out = self.conv_out(u1)                # [B, 1, 80, T]
        out = torch.clamp(out, 0.0, 1.0)  # Hard clamp to [0,1]
        return out

class Discriminator(nn.Module):
    def __init__(self, in_channels=1):
        super(Discriminator, self).__init__()
        # Spectral normalization for each conv layer
        self.conv1 = spectral_norm(nn.Conv2d(in_channels, 32, kernel_size=3, stride=(2,2), padding=1))
        self.conv2 = spectral_norm(nn.Conv2d(32, 64, kernel_size=3, stride=(2,2), padding=1))
        self.conv3 = spectral_norm(nn.Conv2d(64, 128, kernel_size=3, stride=(2,2), padding=1))
        self.conv4 = spectral_norm(nn.Conv2d(128, 256, kernel_size=3, stride=(2,2), padding=1))
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
        # Fully-connected output layer
        self.fc = spectral_norm(nn.Linear(256, 1))

    def forward(self, x):
        # x: [B, 1, 80, T]
        x = self.leaky_relu(self.conv1(x))
        x = self.leaky_relu(self.conv2(x))
        x = self.leaky_relu(self.conv3(x))
        x = self.leaky_relu(self.conv4(x))  # [B, 256, 5, T/16]
        x = x.mean(dim=[2, 3])             # global average pooling -> [B, 256]
        x = self.fc(x)                     # [B, 1] (logit output)
        return x

