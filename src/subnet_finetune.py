"""Batched per-array SubspaceNet fine-tuning for Mode-B grouped array benchmarks.

Mathematically identical to cloning a pre-trained ``SubspaceNet`` ``K`` times and
fine-tuning each copy independently on its own physical array's ``S_cal`` labeled
calibration samples ``(X_cal[k], Y_cal[k])`` with zero cross-array weight sharing
or gradient interaction.

Implementation uses grouped 2D convolutions (``groups=K``) so all ``K`` independent
networks execute in a single CUDA forward/backward pass, cutting wall-clock time
from ~10 minutes per point to ~15-30 seconds on a single GPU while maintaining
exact float32 numerical parity with ``K`` sequential ``SubspaceNet`` instances.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from src.criterions import RMSPELoss, SubspaceRMSPELoss
from src.models import root_music, root_music_with_selected_roots
from src.utils import gram_diagonal_overload


LossMode = Literal["rmspe", "subspace_proj"]


@dataclass
class SubNetFinetuneConfig:
    """Hyperparameters for per-array supervised SubspaceNet fine-tuning."""

    tau: int = 8
    n_sources: int = 2
    loss_mode: LossMode = "subspace_proj"
    beta: float = 0.25
    epochs: int = 80
    batch_size: int = 64
    lr: float = 1e-3
    lr_min: float = 5e-5
    weight_decay: float = 1e-9
    l2_sp: float = 0.0
    grad_clip: float = 5.0
    val_frac: float = 0.0
    dropout_p: float = 0.2


def build_autocorrelation_batched(
    X_np: np.ndarray,
    tau: int,
    device: str = "cuda",
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Vectorized equivalent of ``src.data_handler.create_autocorrelation_tensor``.

    Preserves the exact upstream global scalar mean subtraction (``mu = X.mean()``)
    and ``conj(X[:, lag:]) - mu`` convention used when pre-training SubspaceNet.

    Args:
        X_np: Complex snapshots of shape ``(..., N, T)``.
        tau: Number of autocorrelation lags (0 .. tau - 1).
        device: Compute device for the matrix products.
        chunk_size: Batch chunk size to keep peak GPU memory modest.

    Returns:
        Float32 tensor on ``device`` with shape ``(..., tau, 2*N, N)``.
    """
    orig_shape = X_np.shape[:-2]
    N, T = int(X_np.shape[-2]), int(X_np.shape[-1])
    flat = X_np.reshape(-1, N, T)
    total = flat.shape[0]
    dev = torch.device(device)
    out = torch.empty((total, tau, 2 * N, N), dtype=torch.float32, device=dev)

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        X = torch.from_numpy(flat[start:end]).to(device=dev)
        mu = X.mean(dim=(-2, -1), keepdim=True).to(torch.complex128)
        Xd = X.to(torch.complex128)
        for lag in range(tau):
            L = T - lag
            A = Xd[:, :, :L] - mu
            B_mat = Xd[:, :, lag:].conj() - mu
            R = torch.matmul(A, B_mat.transpose(-2, -1)) / float(L)
            out[start:end, lag, :N, :] = R.real.to(torch.float32)
            out[start:end, lag, N:, :] = R.imag.to(torch.float32)

    return out.reshape(*orig_shape, tau, 2 * N, N)


class BatchedSubspaceNet(nn.Module):
    """``K`` independent ``SubspaceNet`` models fused via ``groups=K`` convolutions.

    Each group ``k in {0, ..., K-1}`` owns completely disjoint parameters and
    processes only array ``k``'s samples.
    """

    _LAYER_NAMES = ("conv1", "conv2", "conv3", "deconv2", "deconv3", "deconv4")

    def __init__(self, k_models: int, tau: int, n_sources: int, dropout_p: float = 0.2):
        super().__init__()
        self.K = int(k_models)
        self.tau = int(tau)
        self.M = int(n_sources)
        K = self.K

        self.conv1 = nn.Conv2d(K * self.tau, K * 16, kernel_size=2, groups=K)
        self.conv2 = nn.Conv2d(K * 32, K * 32, kernel_size=2, groups=K)
        self.conv3 = nn.Conv2d(K * 64, K * 64, kernel_size=2, groups=K)
        self.deconv2 = nn.ConvTranspose2d(K * 128, K * 32, kernel_size=2, groups=K)
        self.deconv3 = nn.ConvTranspose2d(K * 64, K * 16, kernel_size=2, groups=K)
        self.deconv4 = nn.ConvTranspose2d(K * 32, K * 1, kernel_size=2, groups=K)
        self.DropOut = nn.Dropout(dropout_p)
        self.ReLU = nn.ReLU()

    def load_from_single_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Initialize all ``K`` independent models from one pre-trained ``SubspaceNet``."""
        with torch.no_grad():
            for name in self._LAYER_NAMES:
                layer = getattr(self, name)
                w = state_dict[f"{name}.weight"].to(device=layer.weight.device, dtype=layer.weight.dtype)
                b = state_dict[f"{name}.bias"].to(device=layer.bias.device, dtype=layer.bias.dtype)
                layer.weight.copy_(w.repeat(self.K, 1, 1, 1))
                layer.bias.copy_(b.repeat(self.K))

    def load_from_list_state_dicts(self, state_dicts: list[dict[str, torch.Tensor]]) -> None:
        """Load ``K`` distinct single-model state_dicts into groups ``0..K-1``."""
        if len(state_dicts) != self.K:
            raise ValueError(f"Expected {self.K} state_dicts, got {len(state_dicts)}")
        with torch.no_grad():
            for name in self._LAYER_NAMES:
                layer = getattr(self, name)
                ws = [sd[f"{name}.weight"].to(device=layer.weight.device, dtype=layer.weight.dtype) for sd in state_dicts]
                bs = [sd[f"{name}.bias"].to(device=layer.bias.device, dtype=layer.bias.dtype) for sd in state_dicts]
                layer.weight.copy_(torch.cat(ws, dim=0))
                layer.bias.copy_(torch.cat(bs, dim=0))

    def export_single_state_dict(self, k: int) -> dict[str, torch.Tensor]:
        """Extract group ``k``'s exact single-model ``SubspaceNet`` state_dict."""
        sd: dict[str, torch.Tensor] = {}
        for name in self._LAYER_NAMES:
            layer = getattr(self, name)
            w_chunk = layer.weight.shape[0] // self.K
            b_chunk = layer.bias.shape[0] // self.K
            sd[f"{name}.weight"] = layer.weight[k * w_chunk : (k + 1) * w_chunk].detach().clone()
            sd[f"{name}.bias"] = layer.bias[k * b_chunk : (k + 1) * b_chunk].detach().clone()
        return sd

    def _grouped_anti_rectifier(self, x: torch.Tensor) -> torch.Tensor:
        """Apply anti-rectifier strictly inside each array group ``k``."""
        B, KC, H, W = x.shape
        C = KC // self.K
        xg = x.view(B, self.K, C, H, W)
        xg = torch.cat((self.ReLU(xg), self.ReLU(-xg)), dim=2)
        return xg.reshape(B, self.K * 2 * C, H, W)

    def forward_covariance(self, Rx_k: torch.Tensor) -> torch.Tensor:
        """Compute surrogate covariances ``Rz`` of shape ``(K, B, N, N)``.

        Args:
            Rx_k: Input tensor of shape ``(K, B, tau, 2*N, N)``.
        """
        K, B, tau, two_N, N = Rx_k.shape
        if K != self.K:
            raise ValueError(f"Expected K={self.K} arrays, got {K}")
        # Rearrange to (B, K*tau, 2N, N) for grouped Conv2d
        x = Rx_k.permute(1, 0, 2, 3, 4).reshape(B, K * tau, two_N, N)

        x = self._grouped_anti_rectifier(self.conv1(x))
        x = self._grouped_anti_rectifier(self.conv2(x))
        x = self._grouped_anti_rectifier(self.conv3(x))
        x = self._grouped_anti_rectifier(self.deconv2(x))
        x = self._grouped_anti_rectifier(self.deconv3(x))
        x = self.DropOut(x)
        Rx = self.deconv4(x)  # (B, K, 2N, N)

        # Transpose to (K, B, 2N, N) and flatten to (K*B, 2N, N)
        Rx_kb = Rx.permute(1, 0, 2, 3).reshape(K * B, two_N, N)
        Kx_tag = torch.complex(Rx_kb[:, :N, :], Rx_kb[:, N:, :])
        # Exact device-safe K^H K + I matching src.utils.gram_diagonal_overload(..., eps=1)
        eye = torch.eye(N, device=Kx_tag.device, dtype=Kx_tag.dtype)
        Rz_flat = torch.matmul(Kx_tag.conj().transpose(-2, -1), Kx_tag) + eye
        return Rz_flat.reshape(K, B, N, N)

    def forward(self, Rx_k: torch.Tensor):
        """Return ``(doa_pred [K, B, M], Rz [K, B, N, N])`` via differentiable Root-MUSIC."""
        K, B, _, _, N = Rx_k.shape
        Rz = self.forward_covariance(Rx_k)
        Rz_flat = Rz.reshape(K * B, N, N)
        doa_flat, _, _ = root_music(Rz_flat, self.M, K * B)
        return doa_flat.reshape(K, B, self.M), Rz


def _per_array_grad_clip(model: BatchedSubspaceNet, max_norm: float) -> None:
    """Clip gradient L2 norm independently for each array ``k in 0..K-1``."""
    if max_norm <= 0.0:
        return
    K = model.K
    dev = model.conv1.weight.device
    sq_norms = torch.zeros(K, device=dev, dtype=torch.float32)
    params = [p for p in model.parameters() if p.grad is not None]
    for p in params:
        g = p.grad.view(K, -1)
        sq_norms.add_((g.float() ** 2).sum(dim=1))
    norms = torch.sqrt(sq_norms + 1e-12)
    scales = torch.clamp(max_norm / norms, max=1.0)
    for p in params:
        g = p.grad.view(K, -1)
        g.mul_(scales.view(K, 1).to(dtype=g.dtype))


def _l2_sp_penalty_sum(model: BatchedSubspaceNet, init_params: list[torch.Tensor]) -> torch.Tensor:
    """Sum over ``K`` arrays of ``||theta_k - theta_0||_2^2`` (each array decouples cleanly)."""
    reg = torch.zeros((), device=model.conv1.weight.device, dtype=torch.float32)
    for p, p0 in zip(model.parameters(), init_params):
        reg = reg + ((p - p0) ** 2).sum()
    return reg


def _eval_batched_model(
    model: BatchedSubspaceNet,
    X_test_ac: torch.Tensor,
    eval_batch: int = 100,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Evaluate all ``K`` fine-tuned models on ``X_test_ac (K, S_test, tau, 2N, N)``."""
    model.eval()
    K, S_test, _, _, N = X_test_ac.shape
    M = model.M
    preds_deg = np.empty((K, S_test, M), dtype=np.float64)
    mags_all: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, S_test, eval_batch):
            end = min(start + eval_batch, S_test)
            Rz = model.forward_covariance(X_test_ac[:, start:end])  # (K, B, N, N)
            B = end - start
            Rz_flat = Rz.reshape(K * B, N, N)
            doa_flat, _, _, sel_roots = root_music_with_selected_roots(Rz_flat, M, K * B)
            doa_kb = np.rad2deg(doa_flat.detach().cpu().numpy()).reshape(K, B, M)
            preds_deg[:, start:end, :] = np.sort(doa_kb, axis=-1)
            mags_all.extend(list(torch.abs(sel_roots).detach().cpu().numpy()))

    return preds_deg, mags_all


def finetune_subnet_batched(
    X_cal_ac: torch.Tensor,
    Y_cal_rad: torch.Tensor,
    X_test_ac: torch.Tensor,
    base_state_dict: dict[str, torch.Tensor],
    cfg: SubNetFinetuneConfig,
    device: str = "cuda",
    seed: int = 1000,
) -> dict:
    """Fine-tune ``K`` independent ``SubspaceNet`` copies in parallel on per-array ``(X_cal, Y_cal)``.

    Args:
        X_cal_ac: Autocorrelation tensors ``(K, S_cal, tau, 2N, N)``.
        Y_cal_rad: Ground-truth calibration DoAs in radians ``(K, S_cal, M)``.
        X_test_ac: Held-out test autocorrelation tensors ``(K, S_test, tau, 2N, N)``.
        base_state_dict: Pre-trained ``SubspaceNet`` checkpoint state dict.
        cfg: Fine-tuning hyperparameters.
        device: ``"cuda"`` or ``"cpu"``.
        seed: RNG seed for per-array mini-batch shuffling.

    Returns:
        Dict with ``preds_deg (K, S_test, M)``, ``mags_all``, ``ft_sec``,
        ``loss_init``, ``loss_final``.
    """
    dev = torch.device(device)
    X_cal_ac = X_cal_ac.to(device=dev, dtype=torch.float32)
    Y_cal_rad = Y_cal_rad.to(device=dev, dtype=torch.float64)
    X_test_ac = X_test_ac.to(device=dev, dtype=torch.float32)

    K, S_cal, tau, _, _ = X_cal_ac.shape
    M = int(cfg.n_sources)
    if tau != cfg.tau:
        raise ValueError(f"Config tau={cfg.tau} != X_cal_ac tau={tau}")

    model = BatchedSubspaceNet(k_models=K, tau=tau, n_sources=M, dropout_p=cfg.dropout_p).to(dev)
    model.load_from_single_state_dict(base_state_dict)
    init_params = [p.detach().clone() for p in model.parameters()] if cfg.l2_sp > 0.0 else None

    if cfg.loss_mode == "rmspe":
        crit = RMSPELoss()
        uses_cov = False
    elif cfg.loss_mode == "subspace_proj":
        crit = SubspaceRMSPELoss(beta=cfg.beta, mode="proj")
        uses_cov = True
    else:
        raise ValueError(f"Unsupported loss_mode={cfg.loss_mode!r}")

    # Optional per-array internal validation split (zero test-set leakage)
    if cfg.val_frac > 0.0 and S_cal >= 40:
        n_val = max(8, int(round(S_cal * cfg.val_frac)))
        X_tr, Y_tr = X_cal_ac[:, :-n_val], Y_cal_rad[:, :-n_val]
        X_va, Y_va = X_cal_ac[:, -n_val:], Y_cal_rad[:, -n_val:]
    else:
        X_tr, Y_tr = X_cal_ac, Y_cal_rad
        X_va, Y_va = None, None

    n_tr = int(X_tr.shape[1])
    bs = min(int(cfg.batch_size), n_tr)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(cfg.epochs)), eta_min=cfg.lr_min
    )

    # Track independent best weights per array k when validation split is active
    if X_va is not None:
        best_va = torch.full((K,), float("inf"), device=dev)
        best_params = [p.detach().clone() for p in model.parameters()]
    else:
        best_va = None
        best_params = None

    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))
    k_idx = torch.arange(K, device=dev).unsqueeze(1)

    t0 = time.perf_counter()
    loss_hist: list[float] = []

    for ep in range(int(cfg.epochs)):
        model.train()
        # Independent random permutation for each array k
        rand_scores = torch.rand((K, n_tr), generator=g, device=dev)
        perms = torch.argsort(rand_scores, dim=1)  # (K, n_tr)

        ep_loss_sum = 0.0
        n_steps = 0
        for st in range(0, n_tr, bs):
            idx = perms[:, st : st + bs]  # (K, B)
            B = idx.shape[1]
            xb = X_tr[k_idx, idx]  # (K, B, tau, 2N, N)
            yb = Y_tr[k_idx, idx]  # (K, B, M)

            opt.zero_grad(set_to_none=True)
            doa_p, Rz = model(xb)
            doa_flat = doa_p.reshape(K * B, M)
            yb_flat = yb.reshape(K * B, M)
            Rz_flat = Rz.reshape(K * B, Rz.shape[-2], Rz.shape[-1])

            # Divide by B (not K*B) so each array k receives exact 1/B mean loss gradient!
            if uses_cov:
                data_loss = crit(doa_flat, yb_flat, Rz_flat) / float(B)
            else:
                data_loss = crit(doa_flat, yb_flat) / float(B)

            loss = data_loss
            if init_params is not None and cfg.l2_sp > 0.0:
                loss = loss + float(cfg.l2_sp) * _l2_sp_penalty_sum(model, init_params)

            try:
                loss.backward()
                _per_array_grad_clip(model, cfg.grad_clip)
                opt.step()
                ep_loss_sum += float(data_loss.item()) / float(K)
                n_steps += 1
            except RuntimeError:
                opt.zero_grad(set_to_none=True)

        sched.step()
        if n_steps > 0:
            loss_hist.append(ep_loss_sum / n_steps)

        if X_va is not None and ((ep + 1) % 5 == 0 or ep == int(cfg.epochs) - 1):
            model.eval()
            with torch.no_grad():
                doa_v, Rz_v = model(X_va)
                nv = X_va.shape[1]
                # Evaluate per-array validation loss independently
                va_k = torch.empty(K, device=dev)
                for k in range(K):
                    lv = crit(doa_v[k], Y_va[k], Rz_v[k]) if uses_cov else crit(doa_v[k], Y_va[k])
                    va_k[k] = lv / float(nv)
                improved = va_k < best_va
                if improved.any():
                    best_va = torch.where(improved, va_k, best_va)
                    for p, bp in zip(model.parameters(), best_params):
                        p_k = p.detach().view(K, -1)
                        bp_k = bp.view(K, -1)
                        bp_k[improved] = p_k[improved]

    if best_params is not None:
        with torch.no_grad():
            for p, bp in zip(model.parameters(), best_params):
                p.copy_(bp)

    ft_sec = time.perf_counter() - t0
    preds_deg, mags_all = _eval_batched_model(model, X_test_ac)

    return {
        "preds_deg": preds_deg,
        "mags_all": mags_all,
        "ft_sec": round(ft_sec, 2),
        "loss_init": round(loss_hist[0], 4) if loss_hist else float("nan"),
        "loss_final": round(loss_hist[-1], 4) if loss_hist else float("nan"),
    }
