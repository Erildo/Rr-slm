import torch.nn as nn
from models.backbone import Backbone
from models.recursive_engine import RecursiveEngine

class RRSLM(nn.Module):
    def __init__(self, vocab_size, d_model, d_latent, R):
        super().__init__()

        backbone = Backbone(
            vocab_size=vocab_size,
            d_model=d_model
        )

        self.model = RecursiveEngine(
            backbone=backbone,
            R=R
        )

    def forward(self, x):
        return self.model(x)
