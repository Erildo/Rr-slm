import torch
import torch.nn as nn
import torch.nn.functional as F


class RecursiveEngine(nn.Module):
    def __init__(
        self,
        backbone,
        R=5,
        confidence_threshold=0.85
    ):
        super().__init__()
        self.backbone = backbone
        self.R = R
        self.confidence_threshold = confidence_threshold

    def forward(self, x):
        """
        x: [B, T] token ids
        returns: logits [B, T, V]
        """

        logits = None

        for step in range(self.R):
            logits = self.backbone(x)

            # --------------------------------
            # Confidence-based early stopping
            # --------------------------------
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                max_conf, _ = probs.max(dim=-1)   # [B, T]
                mean_conf = max_conf.mean().item()

            if mean_conf >= self.confidence_threshold:
                break

        return logits
