import torch
import torch.nn as nn

from preprocessing import NUM_CLASSES


class ConvBNReLU(nn.Module):
    """Basic Conv2d -> BatchNorm2d -> optional ReLU building block."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        act=True,
    ):
        super().__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class InceptionBlock(nn.Module):
    """
    From-scratch 4-branch Inception-style multi-scale block with a residual skip.

    Parallel branches capture complementary spatial scales at the same resolution:
      - Branch 1 (1x1):                fine pixel/color cues & thin lines
      - Branch 2 (1x1 -> 3x3):         small local objects (cars, houses, tanks)
      - Branch 3 (1x1 -> 3x3 -> 3x3):  effective 5x5 receptive field for broader patterns
      - Branch 4 (3x3 MaxPool -> 1x1): strongest local activations (e.g., lone house)
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        if out_channels % 8 != 0:
            raise ValueError(f"out_channels must be divisible by 8, got {out_channels}.")

        # Split output channels across the 4 parallel branches (25% / 37.5% / 25% / 12.5%)
        b1_ch = out_channels // 4
        b2_ch = (out_channels * 3) // 8
        b3_ch = out_channels // 4
        b4_ch = out_channels - b1_ch - b2_ch - b3_ch

        # 1x1 bottlenecks keep parameter count & VRAM low before 3x3 convolutions
        b2_reduce = max(16, b2_ch // 2)
        b3_reduce = max(16, b3_ch // 2)

        # Branch 1: 1x1 convolution
        self.branch1 = ConvBNReLU(in_channels, b1_ch, kernel_size=1, act=False)

        # Branch 2: 1x1 bottleneck -> 3x3 convolution
        self.branch2 = nn.Sequential(
            ConvBNReLU(in_channels, b2_reduce, kernel_size=1, act=True),
            ConvBNReLU(b2_reduce, b2_ch, kernel_size=3, padding=1, act=False),
        )

        # Branch 3: 1x1 bottleneck -> two stacked 3x3 convolutions (effective 5x5)
        self.branch3 = nn.Sequential(
            ConvBNReLU(in_channels, b3_reduce, kernel_size=1, act=True),
            ConvBNReLU(b3_reduce, b3_ch, kernel_size=3, padding=1, act=True),
            ConvBNReLU(b3_ch, b3_ch, kernel_size=3, padding=1, act=False),
        )

        # Branch 4: 3x3 max pooling -> 1x1 projection
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            ConvBNReLU(in_channels, b4_ch, kernel_size=1, act=False),
        )

        # Residual shortcut for smooth gradient flow in deeper from-scratch training
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = ConvBNReLU(in_channels, out_channels, kernel_size=1, act=False)

        self.out_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)],
            dim=1,
        )
        return self.out_relu(out + self.shortcut(x))


class MultiBranchCNN(nn.Module):
    """
    From-scratch Inception-style Multi-Branch CNN built on top of StandardCNN's stem.

    Spatial progression for a 256x256 input:
      Input:   (B,   3, 256, 256)
      Stem 1:  (B,  32, 128, 128)  [StandardCNN Block 1: edges & colors]
      Stem 2:  (B,  64,  64,  64)  [StandardCNN Block 2: textures & lines]
      Stage 3: (B, 128,  32,  32)  [2x InceptionBlock + MaxPool]
      Stage 4: (B, 256,  16,  16)  [2x InceptionBlock + MaxPool]
      Stage 5: (B, 384,   8,   8)  [InceptionBlock + MaxPool + InceptionBlock]
      Head:    Dual Global Pool (Avg + Max -> 768) -> Dropout -> Linear(num_classes)
    """

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.4):
        super().__init__()

        # Same 2-block stem as StandardCNN (low-level edges & textures, low VRAM at high res)
        self.stem = nn.Sequential(
            # Block 1: (B, 3, 256, 256) -> (B, 32, 128, 128)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: (B, 32, 128, 128) -> (B, 64, 64, 64)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # Multi-scale Inception stages replace single-path 3x3 convolutions
        # Stage 3: (B, 64, 64, 64) -> (B, 128, 32, 32)
        self.stage3 = nn.Sequential(
            InceptionBlock(64, 128),
            InceptionBlock(128, 128),
            nn.MaxPool2d(2),
        )

        # Stage 4: (B, 128, 32, 32) -> (B, 256, 16, 16)
        self.stage4 = nn.Sequential(
            InceptionBlock(128, 256),
            InceptionBlock(256, 256),
            nn.MaxPool2d(2),
        )

        # Stage 5: (B, 256, 16, 16) -> (B, 384, 8, 8)
        self.stage5 = nn.Sequential(
            InceptionBlock(256, 384),
            nn.MaxPool2d(2),
            InceptionBlock(384, 384),
        )

        # Dual pooling captures both overall scene density (avg) and lone salient objects (max)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(384 * 2, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

    def set_stem_trainable(self, trainable: bool):
        for p in self.stem.parameters():
            p.requires_grad = trainable

    def load_stem_from_standard_cnn(self, ckpt_path, map_location="cpu", freeze_stem=False):
        """
        Optional utility to warm-start stem Blocks 1-2 from a trained StandardCNN checkpoint.
        Note: Full end-to-end training from scratch is generally recommended over transfer
        learning from StandardCNN since both train on the same dataset.
        """
        raw_state = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        stem_keys = set(self.stem.state_dict().keys())
        matched = {}

        for key, value in raw_state.items():
            if key.startswith("features."):
                sub_key = key[len("features."):]
                if sub_key in stem_keys:
                    matched[sub_key] = value

        if len(matched) != len(stem_keys):
            missing = sorted(stem_keys - set(matched.keys()))
            raise ValueError(
                f"Checkpoint {ckpt_path} did not match all stem weights. Missing: {missing}"
            )

        self.stem.load_state_dict(matched, strict=True)
        if freeze_stem:
            self.set_stem_trainable(False)
        return len(matched)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)

        avg_feat = self.avg_pool(x).flatten(1)
        max_feat = self.max_pool(x).flatten(1)
        feat = torch.cat([avg_feat, max_feat], dim=1)
        return self.classifier(feat)
