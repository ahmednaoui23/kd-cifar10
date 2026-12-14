"""Teacher and student networks."""
import torch.nn as nn
import torchvision


def make_teacher():
    """ResNet18 adapted to 32x32 images (3x3 stem, no max-pooling)."""
    model = torchvision.models.resnet18(num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    model.maxpool = nn.Identity()
    return model


def make_student():
    """Three-block CNN with about 95k parameters."""
    def block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(3, 32), block(32, 64), block(64, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10),
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
