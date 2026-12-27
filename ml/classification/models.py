"""Model definitions for the casting classifier (2 outputs: ok, defective)."""
from torch import nn
from torchvision.models import (EfficientNet_B0_Weights, ResNet18_Weights,
                                efficientnet_b0, resnet18)


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2))


def build_model(name: str, pretrained: bool = False) -> nn.Module:
    if name == "cnn":
        return nn.Sequential(_block(3, 16), _block(16, 32), _block(32, 64),
                             _block(64, 128), nn.AdaptiveAvgPool2d(1),
                             nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 2))
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model
    if name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        return model
    raise ValueError(f"Unknown model: {name}")


def head(name: str, model: nn.Module) -> nn.Module:
    """The newly created output layer of a pretrained model."""
    return model.fc if name == "resnet18" else model.classifier[1]


def cam_layer(name: str, model: nn.Module) -> nn.Module:
    """Last convolutional stage, used by Grad-CAM."""
    return {"cnn": lambda: model[3], "resnet18": lambda: model.layer4,
            "efficientnet_b0": lambda: model.features[-1]}[name]()
