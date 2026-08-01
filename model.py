import torch.nn as nn
from torchvision import models


def create_model():

    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )

    # Freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last two feature blocks
    for param in model.features[-2:].parameters():
        param.requires_grad = True

    # Replace classifier
    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 3)
    )

    return model
