"""PRH-proof losses in pure PyTorch: SIGReg (Epps-Pulley) and LeJEPA invariance."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sigreg_loss(
    z: torch.Tensor,
    num_slices: int = 256,
    t_max: float = 3.0,
    n_points: int = 17,
) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (SIGReg).

    Projects embeddings ``z`` [B, D] onto ``num_slices`` random unit directions
    and measures the Epps-Pulley L2 distance between each 1D empirical
    characteristic function and the standard normal characteristic function
    ``exp(-t^2 / 2)``, weighted by ``exp(-t^2 / 2)``.

    Minimizing this encourages ``z`` to follow an isotropic N(0, I) distribution,
    preventing representation collapse without negative pairs or momentum encoders.
    """
    if z.dim() != 2:
        raise ValueError(f"Expected 2D tensor [B, D], got {tuple(z.shape)}")
    bsz, dim = z.shape
    if bsz < 2:
        return z.new_zeros(())

    z_fp32 = z.float()

    # Random unit-norm projection directions [D, M]
    proj_dirs = torch.randn(dim, num_slices, device=z.device, dtype=torch.float32)
    proj_dirs = F.normalize(proj_dirs, dim=0)

    # 1D projections [B, M]
    x = z_fp32 @ proj_dirs

    # Quadrature grid over [0, t_max]
    t = torch.linspace(0.0, t_max, n_points, device=z.device, dtype=torch.float32)
    dt = t_max / max(n_points - 1, 1)
    weights = torch.ones(n_points, device=z.device, dtype=torch.float32) * dt
    weights[0] *= 0.5
    weights[-1] *= 0.5

    # Target standard normal characteristic function phi(t) = exp(-t^2 / 2)
    phi_target = torch.exp(-0.5 * t.square())  # [K]
    window = phi_target  # Gaussian window exp(-t^2 / 2)

    # Empirical characteristic function: mean over batch of exp(i * t * x)
    # angles: [B, M, K]
    angles = x.unsqueeze(-1) * t.view(1, 1, -1)
    cos_mean = torch.cos(angles).mean(dim=0)  # [M, K]
    sin_mean = torch.sin(angles).mean(dim=0)  # [M, K]

    # |phi_hat(t) - phi_target(t)|^2 = (cos_mean - phi_target)^2 + sin_mean^2
    diff_sq = (cos_mean - phi_target.unsqueeze(0)).square() + sin_mean.square()  # [M, K]

    # Integrate over t and average over slices; multiply by batch size for scale invariance
    ep_stat = (diff_sq * (window * weights).unsqueeze(0)).sum(dim=-1).mean()
    return ep_stat * bsz


class LeJEPALoss(nn.Module):
    """Good-view LeJEPA invariance + SIGReg loss."""

    def __init__(
        self,
        num_slices: int = 256,
        t_max: float = 3.0,
        n_points: int = 17,
        sigreg_weight: float = 0.05,
    ):
        super().__init__()
        self.num_slices = num_slices
        self.t_max = t_max
        self.n_points = n_points
        self.sigreg_weight = sigreg_weight

    def forward(self, global_views: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Compute invariance loss across good views + SIGReg on concatenated views.

        Args:
            global_views: List of [B, D] projected embeddings for V views of the same meaning.
        """
        if len(global_views) < 2:
            raise ValueError("LeJEPALoss requires at least 2 good views.")

        stacked = torch.stack(global_views, dim=0).float()  # [V, B, D]
        mean_view = stacked.mean(dim=0, keepdim=True)  # [1, B, D]
        inv_loss = F.mse_loss(stacked, mean_view.expand_as(stacked))

        all_views = stacked.reshape(-1, stacked.shape[-1])  # [V*B, D]
        sr_loss = sigreg_loss(
            all_views,
            num_slices=self.num_slices,
            t_max=self.t_max,
            n_points=self.n_points,
        )
        total = inv_loss + self.sigreg_weight * sr_loss
        return {
            "loss": total,
            "inv_loss": inv_loss,
            "sigreg_loss": sr_loss,
        }
