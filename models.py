"""Neural surrogates for evolved star-cluster radial profiles:
  1. HeteroscedasticEnsemble: 5 MLPs trained with Gaussian NLL to separate
     epistemic uncertainty (disagreement between models) from aleatoric
     uncertainty (irreducible random star-placement scatter).
  2. ParticleClusterGNN: lightweight E(3)-invariant message-passing GNN that
     reads a 64-particle initial snapshot and predicts the 16-bin evolved profile.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @staticmethod
    def fit(arr: np.ndarray) -> "Standardizer":
        m = np.mean(arr, axis=0).astype(np.float32)
        s = np.std(arr, axis=0).astype(np.float32)
        s = np.where(s < 1e-6, 1.0, s)
        return Standardizer(m, s)

    def transform(self, arr: np.ndarray) -> np.ndarray:
        return ((arr - self.mean) / self.std).astype(np.float32)

    def inverse_mean(self, arr: np.ndarray) -> np.ndarray:
        return (arr * self.std + self.mean).astype(np.float32)

    def inverse_std(self, arr: np.ndarray) -> np.ndarray:
        return (arr * self.std).astype(np.float32)


class HeteroscedasticMLP(nn.Module):
    """Compact SiLU MLP outputting (mean, log_var) for all 16 radial profile targets."""

    def __init__(self, in_dim: int = 3, hidden: int = 64, out_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden, out_dim)
        self.logvar_head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu_head(h)
        # Clamp log-variance for stable Gaussian NLL training
        logvar = torch.clamp(self.logvar_head(h), min=-6.0, max=2.5)
        return mu, logvar


class HeteroscedasticEnsemble:
    """5-member heteroscedastic deep ensemble with explicit epistemic/aleatoric split."""

    def __init__(self, n_models: int = 5, hidden: int = 64, seed: int = 0):
        self.n_models = n_models
        self.hidden = hidden
        self.seed = seed
        self.models: list[HeteroscedasticMLP] = []
        self.x_norm: Standardizer | None = None
        self.y_norm: Standardizer | None = None

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        epochs: int = 450,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        device: torch.device | None = None,
    ) -> "HeteroscedasticEnsemble":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.x_norm = Standardizer.fit(X)
        self.y_norm = Standardizer.fit(Y)
        xn = torch.tensor(self.x_norm.transform(X), dtype=torch.float32, device=device)
        yn = torch.tensor(self.y_norm.transform(Y), dtype=torch.float32, device=device)
        n = len(X)

        self.models = []
        for m_idx in range(self.n_models):
            torch.manual_seed(self.seed + 100 * m_idx)
            rng = np.random.default_rng(self.seed + 100 * m_idx)
            # Mild bootstrap weighting (85% random subset) strengthens epistemic spread
            sub = rng.choice(n, size=max(12, int(0.88 * n)), replace=False)
            xb, yb = xn[sub], yn[sub]

            model = HeteroscedasticMLP(in_dim=X.shape[1], hidden=self.hidden, out_dim=Y.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

            for ep in range(epochs):
                opt.zero_grad()
                mu, logvar = model(xb)
                # Warm up with pure MSE for first 80 epochs so means anchor before variance fits
                if ep < 80:
                    loss = torch.mean((mu - yb) ** 2)
                else:
                    inv_var = torch.exp(-logvar)
                    loss = 0.5 * torch.mean((yb - mu) ** 2 * inv_var + logvar)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            model.eval()
            self.models.append(model.cpu())
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean, epistemic_std, aleatoric_std) in physical units, each (n, 16)."""
        assert self.x_norm is not None and self.y_norm is not None
        xn = torch.tensor(self.x_norm.transform(X), dtype=torch.float32)
        mus, vars_ale = [], []
        with torch.no_grad():
            for m in self.models:
                mu, lv = m(xn)
                mus.append(mu.numpy())
                vars_ale.append(torch.exp(lv).numpy())
        mus_arr = np.stack(mus, axis=0)         # (M, n, D)
        vars_arr = np.stack(vars_ale, axis=0)   # (M, n, D)

        mean_n = mus_arr.mean(axis=0)
        epi_std_n = mus_arr.std(axis=0)
        ale_std_n = np.sqrt(np.maximum(vars_arr.mean(axis=0), 1e-8))

        return (
            self.y_norm.inverse_mean(mean_n),
            self.y_norm.inverse_std(epi_std_n),
            self.y_norm.inverse_std(ale_std_n),
        )

    def epistemic_score(self, X: np.ndarray) -> np.ndarray:
        """Scalar acquisition score per candidate point (normalized epistemic std averaged over outputs)."""
        assert self.x_norm is not None
        xn = torch.tensor(self.x_norm.transform(X), dtype=torch.float32)
        with torch.no_grad():
            mus = np.stack([m(xn)[0].numpy() for m in self.models], axis=0)
        return mus.std(axis=0).mean(axis=1)

    def export_browser_json(self) -> dict:
        """Export full ensemble weights + normalizers as compact JSON for live 60-fps JS inference."""
        assert self.x_norm is not None and self.y_norm is not None
        members = []
        for m in self.models:
            sd = m.state_dict()
            members.append({
                "w0": sd["net.0.weight"].numpy().round(5).tolist(),
                "b0": sd["net.0.bias"].numpy().round(5).tolist(),
                "w1": sd["net.2.weight"].numpy().round(5).tolist(),
                "b1": sd["net.2.bias"].numpy().round(5).tolist(),
                "w_mu": sd["mu_head.weight"].numpy().round(5).tolist(),
                "b_mu": sd["mu_head.bias"].numpy().round(5).tolist(),
                "w_lv": sd["logvar_head.weight"].numpy().round(5).tolist(),
                "b_lv": sd["logvar_head.bias"].numpy().round(5).tolist(),
            })
        return {
            "x_mean": self.x_norm.mean.tolist(),
            "x_std": self.x_norm.std.tolist(),
            "y_mean": self.y_norm.mean.tolist(),
            "y_std": self.y_norm.std.tolist(),
            "members": members,
        }


# ---------------------------------------------------------------------------
# Lightweight E(3)-Invariant Particle Graph Neural Network (Pure PyTorch)
# ---------------------------------------------------------------------------

class RadialMPLayer(nn.Module):
    """One k-NN message-passing layer using E(3)-invariant pairwise distances."""

    def __init__(self, dim: int, k: int = 8):
        super().__init__()
        self.k = k
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D), pos: (B, N, 3)
        B, N, D = h.shape
        dist = torch.cdist(pos, pos)  # (B, N, N)
        # Pick k nearest neighbors (excluding self at index 0)
        d_knn, idx = torch.topk(dist, k=self.k + 1, dim=-1, largest=False)
        d_knn = d_knn[:, :, 1:]  # (B, N, k)
        idx = idx[:, :, 1:]      # (B, N, k)

        # Gather neighbor embeddings
        b_idx = torch.arange(B, device=h.device)[:, None, None]
        h_j = h[b_idx, idx]                                     # (B, N, k, D)
        h_i = h[:, :, None, :].expand(-1, -1, self.k, -1)       # (B, N, k, D)
        d_feat = torch.stack([d_knn, torch.log1p(d_knn)], dim=-1)  # (B, N, k, 2)

        msg = self.edge_mlp(torch.cat([h_i, h_j, d_feat], dim=-1))
        agg = msg.mean(dim=2)                                   # (B, N, D)
        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class ParticleClusterGNN(nn.Module):
    """Reads a 64-particle coarse initial snapshot and predicts the 16-bin evolved profile."""

    def __init__(self, in_dim: int = 5, hidden: int = 48, out_dim: int = 16, k: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.mp1 = RadialMPLayer(hidden, k=k)
        self.mp2 = RadialMPLayer(hidden, k=k)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, feats: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = self.encoder(feats)
        h = self.mp1(h, pos)
        h = self.mp2(h, pos)
        # Combine mean + max global pooling across stars
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(pooled)


def train_particle_gnn(
    feats_tr: np.ndarray,
    pos_tr: np.ndarray,
    y_tr: np.ndarray,
    feats_te: np.ndarray,
    pos_te: np.ndarray,
    *,
    epochs: int = 320,
    lr: float = 2e-3,
    seed: int = 0,
    device: torch.device | None = None,
) -> tuple[ParticleClusterGNN, np.ndarray]:
    """Train the ParticleClusterGNN and return (model, test_predictions in physical units)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    f_norm = Standardizer.fit(feats_tr.reshape(-1, feats_tr.shape[-1]))
    y_norm = Standardizer.fit(y_tr)

    f_tr_n = torch.tensor(f_norm.transform(feats_tr), dtype=torch.float32, device=device)
    p_tr = torch.tensor(pos_tr, dtype=torch.float32, device=device)
    y_tr_n = torch.tensor(y_norm.transform(y_tr), dtype=torch.float32, device=device)

    f_te_n = torch.tensor(f_norm.transform(feats_te), dtype=torch.float32, device=device)
    p_te = torch.tensor(pos_te, dtype=torch.float32, device=device)

    model = ParticleClusterGNN(in_dim=feats_tr.shape[-1], hidden=48, out_dim=y_tr.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        opt.zero_grad()
        pred = model(f_tr_n, p_tr)
        loss = torch.mean((pred - y_tr_n) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred_te_n = model(f_te_n, p_te).cpu().numpy()
    return model.cpu(), y_norm.inverse_mean(pred_te_n)
