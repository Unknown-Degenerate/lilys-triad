"""Feature extractor shared by the tactician and the executor (and usable for any game).

CNN over the map planes, adaptive-pooled to a fixed 6x12 grid so the weights do not depend on the map size
(a model can be fine-tuned from one game to another with the same planes / scalars), plus an MLP over the scalars.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class GameExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        planes = observation_space["map"].shape[0]
        vec = observation_space["vec"].shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(planes, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((6, 12)), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(vec, 128), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(64 * 6 * 12 + 128, features_dim), nn.ReLU())

    def forward(self, obs):
        return self.out(torch.cat([self.cnn(obs["map"]), self.mlp(obs["vec"])], dim=1))
