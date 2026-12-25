import torch.nn as nn

from preprocessing import NUM_CLASSES


class StandardCNN(nn.Module):
    """Simple 4-block CNN for top-view scene classification."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        # Each block applies Conv(3x3) -> BatchNorm -> ReLU -> MaxPool(2x2)
        # Input:  (B,   3, 256, 256)
        # Block1: (B,  32, 128, 128)
        # Block2: (B,  64,  64,  64)
        # Block3: (B, 128,  32,  32)
        # Block4: (B, 256,  16,  16)
        self.features = nn.Sequential(
            # Block 1: low-level edges & colors
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: textures & lines
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: local shapes & objects
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: high-level scene patterns
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # Global Average Pooling -> (B, 256) -> linear classification layer
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
