import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121


class PneumoniaModel(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            weights = DenseNet121_Weights.IMAGENET1K_V1
        else:
            weights = None

        densenet = densenet121(weights=weights)
        self.features = densenet.features
        # ReLU ditulis terpisah karena output-nya dipakai oleh Grad-CAM
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(densenet.classifier.in_features, 1)

    def forward(self, x):
        x = self.features(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def load_trained_model(model_path, device):
    """Memuat model yang sudah dilatih untuk inference."""
    model = PneumoniaModel(pretrained=False)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
