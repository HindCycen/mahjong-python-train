import torch
import torch.nn as nn


class TransformerBackbone(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int = 512, num_layers: int = 6,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_proj = nn.Linear(input_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.input_proj(x)
        x = x.unsqueeze(1)
        x = x + self.pos_embed[:, :, :x.size(-1)]
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.norm(x)
        return x.squeeze(1)


class ResNetBackbone(nn.Module):
    def __init__(self, in_channels: int = 74, num_blocks: int = 16,
                 conv_channels: int = 192, fc_dim: int = 512):
        super().__init__()
        self.in_conv = nn.Conv2d(in_channels, conv_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(conv_channels)
        self.blocks = nn.ModuleList([
            ResBlock(conv_channels) for _ in range(num_blocks)
        ])
        self.out_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(conv_channels, fc_dim)

    def forward(self, x):
        x = self.in_conv(x)
        x = self.bn_in(x)
        x = torch.relu(x)
        for block in self.blocks:
            x = block(x)
        x = self.out_pool(x).flatten(1)
        x = self.fc(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = torch.relu(x + residual)
        return x
