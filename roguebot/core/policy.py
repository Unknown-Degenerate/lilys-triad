"""Feature extractor for the {"map", "vec"} observation: a small CNN over the map planes
plus an MLP over the scalars. The recurrent part (LSTM) is added by sb3-contrib's
MultiInputLstmPolicy on top of these features, so the agent remembers what it saw earlier
(where the stairs were, which monster just hit it) beyond the 27x12 window.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class LilyExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=192):
        super().__init__(observation_space, features_dim)
        planes = observation_space["map"].shape
        vec = observation_space["vec"].shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(planes[0], 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, *planes)).shape[1]
        self.mlp = nn.Sequential(nn.Linear(vec, 64), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(n + 64, features_dim), nn.ReLU())

    def forward(self, obs):
        return self.out(torch.cat([self.cnn(obs["map"]), self.mlp(obs["vec"])], dim=1))
