"""Small AstroNet-style two-view CNN, with optional measured diagnostics."""
import torch
from torch import nn


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(2, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        )

    def forward(self, view):
        return self.layers(view)


class CandidateCNN(nn.Module):
    def __init__(self, n_scalars=0):
        super().__init__()
        self.global_tower = Tower()
        self.local_tower = Tower()
        self.head = nn.Sequential(nn.Linear(256 + n_scalars, 32), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, global_view, local_view, scalars):
        return self.head(torch.cat([self.global_tower(global_view),
                                    self.local_tower(local_view), scalars], dim=1)).squeeze(1)


def predict(model, global_view, local_view, scalars):
    model.eval()  # Freeze BatchNorm and dropout for deterministic inference.
    with torch.inference_mode():
        return model(global_view, local_view, scalars).cpu().numpy()
