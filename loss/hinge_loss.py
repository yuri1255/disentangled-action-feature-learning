import torch
import torch.nn as nn


class HingeLoss(nn.Module):
    """
    Multi-class hinge loss from Wang et al. CVPR 2016:
      L = Σ_{j≠y} max(0, m - D(T_j·f_p, f_e) + D(T_y·f_p, f_e))

    where D is L2 distance and m is the margin hyperparameter.
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, distances: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            distances: (B, n)  – L2 distance D(T_i·f_p, f_e) for each class i
            targets:   (B,)    – ground-truth class indices
        Returns:
            scalar loss
        """
        B = distances.shape[0]
        idx = torch.arange(B, device=distances.device)

        pos_dist = distances[idx, targets]                   # (B,)
        violations = self.margin + pos_dist.unsqueeze(1) - distances  # (B, n)
        violations[idx, targets] = 0.0                      # exclude correct class
        loss = torch.clamp(violations, min=0.0).sum(dim=1).mean()
        return loss
