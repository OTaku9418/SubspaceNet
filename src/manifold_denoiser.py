"""Domain-Randomized Physical-Manifold-Preserving Covariance Denoisers.

Decouples statistical covariance denoising (frozen universal neural front-end)
from physical array manifold calibration (per-array Diff-MUSIC back-end).

Three progressive CNN denoiser architectures share an identical interface
``forward(X_ac, R_x_norm) -> (R_z_norm, aux)``:

1. ``orig_cnn`` (``OrigCNNSubspaceDenoiser``):
   Exact original ``SubspaceNet`` CNN (``[B, tau, 2N, N]``, 41.8K params,
   ``K^H K + I``) with per-sample input trace normalization so one universal
   checkpoint covers multi-SNR operation, isolating the pure effect of
   retraining the original CNN for manifold-preserving denoising.

2. ``res_chan_cnn`` (``ResidualChannelDenoiser(use_shrinkage=False)``):
   Fixes two structural bottlenecks of the original CNN:
   - Reorganizes complex autocorrelations into channelized ``[B, 2*tau + 1, N, N]``
     so ``Re/Im`` of each sensor pair ``(i, j)`` interact from layer 1 alongside
     an explicit diagonal indicator channel ``I_N`` (separating noise-loaded
     diagonals from off-diagonal cross-correlations).
   - Replaces ``2x2`` conv/deconv with norm-free ``3x3`` residual blocks with
     learnable ``LayerScale`` residual weights and small diagonal floor ``eps``.

3. ``res_chan_shrink`` (``ResidualChannelDenoiser(use_shrinkage=True)``):
   Same residual channelized CNN backbone plus an eigenvalue-aware adaptive
   covariance shrinkage head:
       ``R_z = (1 - alpha_theta) * R_x_norm + alpha_theta * R_net_norm``
   where ``alpha_theta in (0, 1)`` is predicted per sample from global CNN
   features and the sorted eigenvalues of ``R_x_norm``. This guarantees PSD
   output, lets high-SNR samples pass nearly losslessly (``alpha -> 0``), and
   applies strong denoising to low-SNR / closely-spaced-source samples.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.criterions import _orthonormalize_columns
from src.diff_music import (
    DiffMusicConfig,
    calibrate_diff_music_batched,
    noise_subspace_from_cov,
    predict_diff_music_batched,
)
from src.hybrid_subnet_diffmusic import (
    _trace_normalize_cov,
    compute_empirical_cov_normalized,
)
from src.subnet_finetune import build_autocorrelation_batched
from src.system_model import apply_phase_gauge


DenoiserArch = Literal["orig_cnn", "res_chan_cnn", "res_chan_shrink"]


@dataclass
class DenoiserTrainConfig:
    """Training hyperparameters for universal domain-randomized denoising."""

    arch: DenoiserArch = "res_chan_shrink"
    n_sensors: int = 8
    n_sources: int = 2
    tau: int = 8
    d_lambda: float = 0.5
    sign: int = -1
    # Domain randomization bounds
    n_train: int = 60000
    n_val: int = 4000
    n_snapshots: int = 100
    snapshot_choices: tuple[int, ...] | None = None
    snapshot_probs: tuple[float, ...] | None = None
    coherent_frac: float = 0.0
    partial_coh_frac: float = 0.0
    snr_min_db: float = -8.0
    snr_max_db: float = 22.0
    eta_max: float = 0.12
    sigma_g_max: float = 0.16
    sigma_phi_max_deg: float = 18.0
    min_doa_gap_deg: float = 15.0
    # Model hyperparameters (for res_chan_*)
    channels: int = 32
    n_blocks: int = 4
    dropout_p: float = 0.1
    diag_eps: float = 1e-3
    # Loss weights
    rel_weight: float = 0.15
    rel_floor: float = 5e-4
    sidelobe_weight: float = 0.05
    sidelobe_margin: float = 2.0
    sidelobe_temp: float = 2.0
    sidelobe_exclude_deg: float = 6.0
    sidelobe_grid_step_deg: float = 1.0
    aux_net_weight: float = 0.5
    gate_warmup_epochs: int = 5
    # Optimization
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    lr_min: float = 2e-5
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    seed: int = 1234
    data_seed: int = 77777
    val_seed: int = 88888


def _fallback_rx_norm_from_xac(X_ac: torch.Tensor) -> torch.Tensor:
    """Extract trace-normalized Hermitian lag-0 covariance from ``X_ac (B, tau, 2N, N)``."""
    N = X_ac.shape[-1]
    lag0 = X_ac[:, 0]
    R0 = torch.complex(lag0[:, :N, :].to(torch.float64), lag0[:, N:, :].to(torch.float64))
    return _trace_normalize_cov(R0)


def _normalize_xac_by_trace(X_ac: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale all ``tau`` autocorrelation lags by lag-0 average diagonal power."""
    N = X_ac.shape[-1]
    diag_re = torch.diagonal(X_ac[:, 0, :N, :], dim1=-2, dim2=-1)
    scale = diag_re.mean(dim=-1).clamp_min(eps).view(-1, 1, 1, 1)
    return X_ac / scale


class OrigCNNSubspaceDenoiser(nn.Module):
    """Exact original SubspaceNet CNN backbone retrained as a universal denoiser.

    Preserves the exact ``41,761`` parameter ``conv1..3`` / ``deconv2..4``
    architecture and ``K^H K + I`` Gram head of ``src.models.SubspaceNet``,
    adding only per-sample trace normalization of ``X_ac`` so one checkpoint
    operates cleanly across ``[-8, +22] dB`` SNR.
    """

    def __init__(self, tau: int = 8, dropout_p: float = 0.1, diag_eps: float = 1.0):
        super().__init__()
        self.tau = int(tau)
        self.diag_eps = float(diag_eps)
        self.conv1 = nn.Conv2d(self.tau, 16, kernel_size=2)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=2)
        self.deconv2 = nn.ConvTranspose2d(128, 32, kernel_size=2)
        self.deconv3 = nn.ConvTranspose2d(64, 16, kernel_size=2)
        self.deconv4 = nn.ConvTranspose2d(32, 1, kernel_size=2)
        self.DropOut = nn.Dropout(dropout_p)
        self.ReLU = nn.ReLU()

    def anti_rectifier(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.ReLU(x), self.ReLU(-x)), dim=1)

    def forward(
        self,
        X_ac: torch.Tensor,
        R_x_norm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        N = X_ac.shape[-1]
        x = _normalize_xac_by_trace(X_ac)
        x = self.anti_rectifier(self.conv1(x))
        x = self.anti_rectifier(self.conv2(x))
        x = self.anti_rectifier(self.conv3(x))
        x = self.anti_rectifier(self.deconv2(x))
        x = self.anti_rectifier(self.deconv3(x))
        x = self.DropOut(x)
        rx = self.deconv4(x).view(x.size(0), 2 * N, N)
        Kx = torch.complex(rx[:, :N, :], rx[:, N:, :]).to(torch.complex128)
        eye = torch.eye(N, device=X_ac.device, dtype=torch.complex128).unsqueeze(0)
        Rz = torch.matmul(Kx.conj().transpose(-2, -1), Kx) + self.diag_eps * eye
        Rz_norm = _trace_normalize_cov(Rz)
        return Rz_norm, {"R_net_norm": Rz_norm, "alpha": None}


class _ResConvBlock2d(nn.Module):
    """Norm-free residual 3x3 Conv2d block with learnable LayerScale."""

    def __init__(self, channels: int, dropout_p: float = 0.1, init_scale: float = 0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv1(x))
        h = self.drop(h)
        h = self.conv2(h)
        return x + self.scale * h


class ResidualChannelDenoiser(nn.Module):
    """Channelized ``[B, 2*tau + 1, N, N]`` Residual CNN covariance denoiser.

    With ``use_shrinkage=True``, blends exact trace-normalized empirical
    covariance ``R_x_norm`` with the CNN PSD covariance ``R_net_norm`` via a
    per-sample eigenvalue-aware scalar gate ``alpha_theta in (0, 1)``.
    """

    def __init__(
        self,
        tau: int = 8,
        n_sensors: int = 8,
        channels: int = 32,
        n_blocks: int = 4,
        dropout_p: float = 0.1,
        diag_eps: float = 1e-3,
        use_shrinkage: bool = True,
    ):
        super().__init__()
        self.tau = int(tau)
        self.n_sensors = int(n_sensors)
        self.channels = int(channels)
        self.diag_eps = float(diag_eps)
        self.use_shrinkage = bool(use_shrinkage)

        in_ch = 2 * self.tau + 1  # Re/Im for all tau lags + diagonal mask I_N
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_ResConvBlock2d(channels, dropout_p=dropout_p, init_scale=0.2) for _ in range(n_blocks)]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.GELU(),
        )
        self.head_k = nn.Conv2d(channels, 2, kernel_size=1)
        nn.init.zeros_(self.head_k.bias)

        if self.use_shrinkage:
            gate_in = channels * 2 + 2 * self.n_sensors
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_in, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.gate_mlp[-1].bias)
        else:
            self.gate_mlp = None

        self.register_buffer("_eye_mask", torch.eye(self.n_sensors, dtype=torch.float32).view(1, 1, self.n_sensors, self.n_sensors))
        self.force_alpha: float | None = None

    def _build_channel_input(self, X_ac: torch.Tensor, R_x_norm: torch.Tensor) -> torch.Tensor:
        B, tau, _, N = X_ac.shape
        x_norm = _normalize_xac_by_trace(X_ac)
        re = x_norm[:, :, :N, :].clone()
        im = x_norm[:, :, N:, :].clone()
        # Replace lag-0 with exact bias-free trace-normalized Hermitian R_x
        re[:, 0] = R_x_norm.real.to(torch.float32)
        im[:, 0] = R_x_norm.imag.to(torch.float32)
        # Interleave/concat Re and Im along channel dim -> (B, 2*tau, N, N)
        feat = torch.cat([re, im], dim=1)
        if N == self.n_sensors:
            eye_ch = self._eye_mask.expand(B, 1, N, N)
        else:
            eye_ch = torch.eye(N, device=X_ac.device, dtype=torch.float32).view(1, 1, N, N).expand(B, 1, N, N)
        return torch.cat([feat, eye_ch], dim=1)

    def forward(
        self,
        X_ac: torch.Tensor,
        R_x_norm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        if R_x_norm is None:
            R_x_norm = _fallback_rx_norm_from_xac(X_ac)
        else:
            R_x_norm = _trace_normalize_cov(R_x_norm.to(torch.complex128))

        N = X_ac.shape[-1]
        inp = self._build_channel_input(X_ac, R_x_norm)
        h0 = self.stem(inp)
        h = h0
        for blk in self.blocks:
            h = blk(h)
        h = self.fuse(torch.cat([h, h0], dim=1))
        out = self.head_k(h)  # (B, 2, N, N)

        Kx = torch.complex(out[:, 0], out[:, 1]).to(torch.complex128)
        eye = torch.eye(N, device=X_ac.device, dtype=torch.complex128).unsqueeze(0)
        R_net = torch.matmul(Kx.conj().transpose(-2, -1), Kx) + self.diag_eps * eye
        R_net_norm = _trace_normalize_cov(R_net)

        if not self.use_shrinkage:
            return R_net_norm, {"R_net_norm": R_net_norm, "alpha": None}

        if self.force_alpha is not None:
            alpha = torch.full((X_ac.shape[0],), float(self.force_alpha), device=X_ac.device, dtype=torch.float64)
        else:
            gap = h.mean(dim=(-2, -1))
            gstd = h.std(dim=(-2, -1), unbiased=False)
            eigvals = torch.linalg.eigvalsh(R_x_norm).real.clamp_min(1e-5).to(torch.float32)
            log_eig = torch.log(eigvals)
            g_in = torch.cat([gap, gstd, eigvals, log_eig], dim=-1)
            alpha = torch.sigmoid(self.gate_mlp(g_in).squeeze(-1)).to(torch.float64)

        a_view = alpha.view(-1, 1, 1)
        R_z = (1.0 - a_view) * R_x_norm + a_view * R_net_norm
        R_z_norm = _trace_normalize_cov(R_z)
        return R_z_norm, {"R_net_norm": R_net_norm, "alpha": alpha}


def build_denoiser_model(cfg: DenoiserTrainConfig) -> nn.Module:
    """Instantiate one of the 3 denoiser architectures."""
    if cfg.arch == "orig_cnn":
        return OrigCNNSubspaceDenoiser(tau=cfg.tau, dropout_p=cfg.dropout_p, diag_eps=1.0)
    if cfg.arch == "res_chan_cnn":
        return ResidualChannelDenoiser(
            tau=cfg.tau,
            n_sensors=cfg.n_sensors,
            channels=cfg.channels,
            n_blocks=cfg.n_blocks,
            dropout_p=cfg.dropout_p,
            diag_eps=cfg.diag_eps,
            use_shrinkage=False,
        )
    if cfg.arch == "res_chan_shrink":
        return ResidualChannelDenoiser(
            tau=cfg.tau,
            n_sensors=cfg.n_sensors,
            channels=cfg.channels,
            n_blocks=cfg.n_blocks,
            dropout_p=cfg.dropout_p,
            diag_eps=cfg.diag_eps,
            use_shrinkage=True,
        )
    raise ValueError(f"Unsupported denoiser arch: {cfg.arch}")


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def generate_domain_randomized_dataset(
    n_samples: int,
    cfg: DenoiserTrainConfig,
    seed: int,
    device: str = "cuda",
    chunk_size: int = 4096,
) -> dict[str, torch.Tensor]:
    """Generate narrowband samples across randomized array imperfections and SNRs.

    Exact physical model matches ``src/signal_creation.py`` (additive position
    offsets, zero-mean zero-slope ramp-gauged phase errors, uniform gain std,
    non-coherent circular Gaussian sources, DOA gap >= 15 deg).

    Mismatch regime mixture per sample:
      - 20% ideal ULA
      - 30% position mismatch only (``eta ~ U(0, eta_max)``)
      - 20% gain-phase mismatch only (``sg ~ U(0, sigma_g_max), sphi ~ U(0, sigma_phi_max_deg)``)
      - 30% simultaneous mixed position + gain-phase mismatch

    Returns CPU tensors ready for fast GPU batching:
      ``X_ac (S, tau, 2N, N)``, ``R_x_norm (S, N, N)``, ``Y_rad (S, M)``,
      ``pos_true (S, N)``, ``gain_true (S, N)``, ``snr_db (S,)``.
    """
    rng = np.random.default_rng(seed)
    N = int(cfg.n_sensors)
    M = int(cfg.n_sources)
    T = int(cfg.n_snapshots)
    pos_nom = np.arange(N, dtype=np.float64) * float(cfg.d_lambda)

    # 1. Sample DOAs with exact gap constraint (15 deg < |dtheta| < 165 deg)
    gap = float(cfg.min_doa_gap_deg)
    doas_deg = np.empty((n_samples, M), dtype=np.float64)
    filled = 0
    while filled < n_samples:
        need = n_samples - filled
        batch_n = max(need * 2, 1024)
        cand = np.round(rng.random((batch_n, M)) * 180.0, 2) - 90.0
        cand.sort(axis=-1)
        diffs = np.diff(cand, axis=-1)
        ok = np.all((diffs > gap) & (diffs < (180.0 - gap)), axis=-1)
        valid = cand[ok]
        take = min(need, len(valid))
        doas_deg[filled : filled + take] = valid[:take]
        filled += take
    Y_rad = np.deg2rad(doas_deg)

    # 2. Sample per-sample power SNR uniformly across [snr_min_db, snr_max_db]
    snr_db = rng.uniform(cfg.snr_min_db, cfg.snr_max_db, size=n_samples)
    amp = 10.0 ** ((snr_db / 2.0) / 10.0)  # matches signal_creation: snr_param = power_snr / 2

    # 3. Sample mismatch regimes
    regimes = rng.choice(4, size=n_samples, p=[0.20, 0.30, 0.20, 0.30])
    pos_true = np.broadcast_to(pos_nom, (n_samples, N)).copy()
    gain_true = np.ones((n_samples, N), dtype=np.complex128)

    has_pos = (regimes == 1) | (regimes == 3)
    if np.any(has_pos):
        k_pos = int(has_pos.sum())
        etas = rng.uniform(0.0, cfg.eta_max, size=(k_pos, 1))
        pos_true[has_pos] += rng.uniform(-1.0, 1.0, size=(k_pos, N)) * etas

    has_gp = (regimes == 2) | (regimes == 3)
    if np.any(has_gp):
        k_gp = int(has_gp.sum())
        sg = rng.uniform(0.0, cfg.sigma_g_max, size=(k_gp, 1))
        sphi = np.deg2rad(rng.uniform(0.0, cfg.sigma_phi_max_deg, size=(k_gp, 1)))
        g_amp = 1.0 + math.sqrt(12.0) * sg * rng.uniform(-0.5, 0.5, size=(k_gp, N))
        phi_raw = math.sqrt(12.0) * sphi * rng.uniform(-0.5, 0.5, size=(k_gp, N))
        phi_g = apply_phase_gauge(phi_raw)
        gain_true[has_gp] = g_amp * np.exp(1j * phi_g)

    # 4. Sample per-sample snapshot count T and coherence regime
    if cfg.snapshot_choices is not None and len(cfg.snapshot_choices) > 0:
        t_choices = np.asarray(cfg.snapshot_choices, dtype=np.int64)
        t_probs = (
            np.asarray(cfg.snapshot_probs, dtype=np.float64)
            if cfg.snapshot_probs is not None
            else np.full(len(t_choices), 1.0 / len(t_choices), dtype=np.float64)
        )
        t_probs = t_probs / t_probs.sum()
        T_arr = rng.choice(t_choices, size=n_samples, p=t_probs)
    else:
        T_arr = np.full(n_samples, T, dtype=np.int64)

    coh_f = float(cfg.coherent_frac)
    pcoh_f = float(cfg.partial_coh_frac)
    ncoh_f = max(0.0, 1.0 - coh_f - pcoh_f)
    coh_mode = rng.choice(3, size=n_samples, p=[ncoh_f, pcoh_f, coh_f])  # 0=noncoh, 1=partial, 2=full coh

    # 5. Synthesize snapshots grouped by T & build X_ac + R_x_norm in chunks on GPU
    X_ac_all = torch.empty((n_samples, cfg.tau, 2 * N, N), dtype=torch.float32)
    Rx_norm_all = torch.empty((n_samples, N, N), dtype=torch.complex64)
    inv_sqrt2 = math.sqrt(0.5)

    for T_val in np.unique(T_arr):
        T_int = int(T_val)
        idxs_T = np.flatnonzero(T_arr == T_val)
        for st in range(0, len(idxs_T), chunk_size):
            idx = idxs_T[st : st + chunk_size]
            bs = len(idx)
            phase = (float(cfg.sign) * 2.0 * math.pi) * pos_true[idx, :, None] * np.sin(Y_rad[idx, None, :])
            A = gain_true[idx, :, None] * np.exp(1j * phase)  # (bs, N, M)

            S = (
                amp[idx, None, None]
                * inv_sqrt2
                * (rng.standard_normal((bs, M, T_int)) + 1j * rng.standard_normal((bs, M, T_int)))
            )

            # Inject partial / full coherence when requested (supports M >= 2)
            cm = coh_mode[idx]
            if M >= 2 and np.any(cm > 0):
                p_mask = cm == 1
                if np.any(p_mask):
                    kp = int(p_mask.sum())
                    rho = rng.uniform(0.5, 0.98, size=(kp, M - 1, 1))
                    psi = rng.uniform(-math.pi, math.pi, size=(kp, M - 1, 1))
                    s0 = S[p_mask, 0:1, :]
                    S[p_mask, 1:, :] = rho * np.exp(1j * psi) * s0 + np.sqrt(1.0 - rho * rho) * S[p_mask, 1:, :]
                f_mask = cm == 2
                if np.any(f_mask):
                    kf = int(f_mask.sum())
                    # Half in-phase (psi=0 matching src/signal_creation.py), half random multipath phase
                    psi = rng.uniform(-math.pi, math.pi, size=(kf, M - 1, 1))
                    psi[: kf // 2] = 0.0
                    S[f_mask, 1:, :] = np.exp(1j * psi) * S[f_mask, 0:1, :]

            W = inv_sqrt2 * (rng.standard_normal((bs, N, T_int)) + 1j * rng.standard_normal((bs, N, T_int)))
            X = (A @ S + W).astype(np.complex64)

            X_ac_chunk = build_autocorrelation_batched(X, cfg.tau, device=device, chunk_size=chunk_size).cpu()
            Rx_chunk = compute_empirical_cov_normalized(X, device=device).to(torch.complex64).cpu()
            idx_t = torch.from_numpy(idx)
            X_ac_all[idx_t] = X_ac_chunk
            Rx_norm_all[idx_t] = Rx_chunk

    return {
        "X_ac": X_ac_all,
        "R_x_norm": Rx_norm_all,
        "Y_rad": torch.from_numpy(Y_rad),
        "pos_true": torch.from_numpy(pos_true),
        "gain_true": torch.from_numpy(gain_true),
        "snr_db": torch.from_numpy(snr_db.astype(np.float32)),
        "n_snapshots": torch.from_numpy(T_arr.astype(np.int32)),
        "coh_mode": torch.from_numpy(coh_mode.astype(np.int32)),
    }


def _build_per_sample_steering(
    pos_lambda: torch.Tensor,
    theta_rad: torch.Tensor,
    sign: int,
    gain_complex: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build normalized physical steering vectors ``(B, N, K_angles)``."""
    N = pos_lambda.shape[-1]
    sin_t = torch.sin(theta_rad).to(torch.float64)  # (B, K_angles) or (K_angles,)
    if sin_t.ndim == 1:
        sin_t = sin_t.unsqueeze(0)
    phase = (float(sign) * 2.0 * math.pi) * pos_lambda.to(torch.float64).unsqueeze(-1) * sin_t.unsqueeze(1)
    A = torch.exp(1j * phase.to(torch.complex128))
    if gain_complex is not None:
        g = gain_complex.to(device=A.device, dtype=torch.complex128)
        g_norm = torch.sqrt((g.real * g.real + g.imag * g.imag).sum(dim=-1, keepdim=True)).clamp_min(1e-12)
        return (g / g_norm).unsqueeze(-1) * A
    return A / math.sqrt(float(N))


def compute_manifold_denoising_loss(
    R_z: torch.Tensor,
    R_x_norm: torch.Tensor,
    theta_rad: torch.Tensor,
    pos_true: torch.Tensor,
    gain_true: torch.Tensor,
    grid_rad: torch.Tensor,
    cfg: DenoiserTrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SNR-balanced physical-manifold subspace projection + sidelobe margin loss.

    Computes:
      1. ``L_proj``: chordal subspace distance ``1 - ||U_s(R_z)^H Q_A||_F^2 / M``
      2. ``L_rel`` : ``L_proj(R_z) / (L_proj(R_x).detach() + rel_floor)``
         keeping high-SNR degradation heavily penalized while balancing all SNRs
      3. ``L_sl``  : off-target MUSIC log-spectrum sidelobe margin loss suppressing
         spurious false peaks outside ``sidelobe_exclude_deg`` of true DOAs.
    """
    B, N, _ = R_z.shape
    M = int(theta_rad.shape[-1])
    eps = 1e-6

    R_h = 0.5 * (R_z + R_z.conj().transpose(-1, -2))
    _, eigvecs = torch.linalg.eigh(R_h)
    U_s = eigvecs[:, :, -M:]  # (B, N, M)

    A_true = _build_per_sample_steering(pos_true, theta_rad, cfg.sign, gain_true)  # (B, N, M)
    Q_A = _orthonormalize_columns(A_true)  # (B, N, M)

    proj_q = torch.matmul(U_s.conj().transpose(-2, -1), Q_A)
    sig_e = (proj_q.real.square() + proj_q.imag.square()).sum(dim=(-2, -1))
    l_proj_vec = torch.clamp(1.0 - sig_e / float(M), min=0.0)

    # Empirical baseline subspace error (detached) for exact SNR balancing
    with torch.no_grad():
        Rx_h = 0.5 * (R_x_norm + R_x_norm.conj().transpose(-1, -2))
        _, eig_x = torch.linalg.eigh(Rx_h)
        Us_x = eig_x[:, :, -M:]
        proj_qx = torch.matmul(Us_x.conj().transpose(-2, -1), Q_A)
        sig_ex = (proj_qx.real.square() + proj_qx.imag.square()).sum(dim=(-2, -1))
        l_proj_rx = torch.clamp(1.0 - sig_ex / float(M), min=0.0)

    l_rel_vec = l_proj_vec / (l_proj_rx + float(cfg.rel_floor))
    l_proj = l_proj_vec.mean()
    l_rel = l_rel_vec.mean()

    l_sl = torch.zeros((), device=R_z.device, dtype=torch.float64)
    if cfg.sidelobe_weight > 0.0:
        # True DOA log-MUSIC spectrum heights: s(theta_m) = -log(1 - ||U_s^H a_m||^2)
        proj_true = torch.matmul(U_s.conj().transpose(-2, -1), A_true)
        col_e_true = (proj_true.real.square() + proj_true.imag.square()).sum(dim=-2)  # (B, M)
        s_true = -torch.log((1.0 - col_e_true).clamp_min(eps))  # (B, M)

        # Off-target coarse grid spectrum: (B, N, G)
        A_grid = _build_per_sample_steering(pos_true, grid_rad, cfg.sign, gain_true)
        proj_grid = torch.matmul(U_s.conj().transpose(-2, -1), A_grid)
        col_e_grid = (proj_grid.real.square() + proj_grid.imag.square()).sum(dim=-2)  # (B, G)
        s_grid = -torch.log((1.0 - col_e_grid).clamp_min(eps))  # (B, G)

        # Mask out angles within sidelobe_exclude_deg of any true DOA
        excl_rad = math.radians(float(cfg.sidelobe_exclude_deg))
        d_ang = torch.abs(grid_rad.view(1, 1, -1) - theta_rad.to(torch.float64).unsqueeze(-1))  # (B, M, G)
        min_d = d_ang.min(dim=1).values  # (B, G)
        off_mask = min_d >= excl_rad

        s_off = s_grid.masked_fill(~off_mask, -1e4)
        beta_t = float(cfg.sidelobe_temp)
        soft_max_off = torch.logsumexp(beta_t * s_off, dim=-1) / beta_t  # (B,)
        margin_viol = soft_max_off.unsqueeze(-1) - s_true + float(cfg.sidelobe_margin)
        l_sl = F.softplus(margin_viol).mean()

    total = l_proj + float(cfg.rel_weight) * l_rel + float(cfg.sidelobe_weight) * l_sl
    stats = {
        "loss": float(total.item()),
        "l_proj": float(l_proj.item()),
        "l_proj_rx": float(l_proj_rx.mean().item()),
        "l_rel": float(l_rel.item()),
        "l_sl": float(l_sl.item()),
    }
    return total, stats


def train_manifold_denoiser(
    cfg: DenoiserTrainConfig,
    train_data: dict[str, torch.Tensor],
    val_data: dict[str, torch.Tensor],
    device: str = "cuda",
    save_path: str | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, dict]:
    """Train a universal physical-manifold-preserving covariance denoiser."""
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model = build_denoiser_model(cfg).to(dev)
    n_params = count_trainable_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr_min)

    n_grid = int(round(180.0 / cfg.sidelobe_grid_step_deg))
    grid_rad = torch.linspace(
        -math.pi / 2.0,
        math.pi / 2.0 - math.radians(cfg.sidelobe_grid_step_deg),
        n_grid,
        dtype=torch.float64,
        device=dev,
    )

    n_train = int(train_data["X_ac"].shape[0])
    n_val = int(val_data["X_ac"].shape[0])
    rng = np.random.default_rng(cfg.seed + 17)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict] = []
    t0 = time.perf_counter()

    for ep in range(cfg.epochs):
        model.train()
        if isinstance(model, ResidualChannelDenoiser) and model.use_shrinkage:
            model.force_alpha = 0.5 if ep < cfg.gate_warmup_epochs else None

        perm = rng.permutation(n_train)
        tr_loss = 0.0
        tr_proj = 0.0
        tr_rel = 0.0
        tr_sl = 0.0
        n_batches = 0

        for st in range(0, n_train, cfg.batch_size):
            idx = perm[st : st + cfg.batch_size]
            if len(idx) < 4:
                continue
            xb = train_data["X_ac"][idx].to(dev, non_blocking=True)
            rxb = train_data["R_x_norm"][idx].to(device=dev, dtype=torch.complex128, non_blocking=True)
            yb = train_data["Y_rad"][idx].to(dev, non_blocking=True)
            pb = train_data["pos_true"][idx].to(dev, non_blocking=True)
            gb = train_data["gain_true"][idx].to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            R_z, aux = model(xb, rxb)
            loss, st_d = compute_manifold_denoising_loss(R_z, rxb, yb, pb, gb, grid_rad, cfg)

            # Auxiliary supervision on pure R_net prevents gate collapse for shrinkage models
            if isinstance(model, ResidualChannelDenoiser) and model.use_shrinkage and cfg.aux_net_weight > 0.0:
                loss_net, _ = compute_manifold_denoising_loss(
                    aux["R_net_norm"], rxb, yb, pb, gb, grid_rad, cfg
                )
                loss = loss + float(cfg.aux_net_weight) * loss_net

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            tr_loss += st_d["loss"]
            tr_proj += st_d["l_proj"]
            tr_rel += st_d["l_rel"]
            tr_sl += st_d["l_sl"]
            n_batches += 1

        sched.step()

        # Validation evaluation
        model.eval()
        if isinstance(model, ResidualChannelDenoiser):
            model.force_alpha = None
        val_loss = 0.0
        val_proj = 0.0
        val_proj_rx = 0.0
        val_rel = 0.0
        val_sl = 0.0
        val_n = 0
        alpha_low = []
        alpha_high_nc = []
        alpha_high_coh = []
        with torch.no_grad():
            for st in range(0, n_val, cfg.batch_size):
                ed = min(st + cfg.batch_size, n_val)
                xb = val_data["X_ac"][st:ed].to(dev)
                rxb = val_data["R_x_norm"][st:ed].to(device=dev, dtype=torch.complex128)
                yb = val_data["Y_rad"][st:ed].to(dev)
                pb = val_data["pos_true"][st:ed].to(dev)
                gb = val_data["gain_true"][st:ed].to(dev)
                snrb = val_data["snr_db"][st:ed]
                cohb = val_data.get("coh_mode")
                cm_np = cohb[st:ed].numpy() if cohb is not None else np.zeros(ed - st, dtype=np.int32)

                R_z, aux = model(xb, rxb)
                _, st_v = compute_manifold_denoising_loss(R_z, rxb, yb, pb, gb, grid_rad, cfg)
                bs = ed - st
                val_loss += st_v["loss"] * bs
                val_proj += st_v["l_proj"] * bs
                val_proj_rx += st_v["l_proj_rx"] * bs
                val_rel += st_v["l_rel"] * bs
                val_sl += st_v["l_sl"] * bs
                val_n += bs
                if aux["alpha"] is not None:
                    a_cpu = aux["alpha"].cpu().numpy()
                    s_np = snrb.numpy()
                    if np.any(s_np <= 0.0):
                        alpha_low.append(a_cpu[s_np <= 0.0])
                    hi_nc = (s_np >= 15.0) & (cm_np == 0)
                    if np.any(hi_nc):
                        alpha_high_nc.append(a_cpu[hi_nc])
                    hi_coh = (s_np >= 15.0) & (cm_np == 2)
                    if np.any(hi_coh):
                        alpha_high_coh.append(a_cpu[hi_coh])

        val_loss /= max(val_n, 1)
        val_proj /= max(val_n, 1)
        val_proj_rx /= max(val_n, 1)
        val_rel /= max(val_n, 1)
        val_sl /= max(val_n, 1)

        if val_loss < best_val and ep >= cfg.gate_warmup_epochs:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        row = {
            "epoch": ep + 1,
            "train_loss": round(tr_loss / max(n_batches, 1), 5),
            "val_loss": round(val_loss, 5),
            "val_l_proj": round(val_proj, 5),
            "val_l_proj_rx": round(val_proj_rx, 5),
            "val_l_rel": round(val_rel, 4),
            "val_l_sl": round(val_sl, 5),
            "alpha_low_snr": round(float(np.concatenate(alpha_low).mean()), 4) if alpha_low else None,
            "alpha_high_snr": round(float(np.concatenate(alpha_high_nc).mean()), 4) if alpha_high_nc else None,
            "alpha_high_coh": round(float(np.concatenate(alpha_high_coh).mean()), 4) if alpha_high_coh else None,
        }
        history.append(row)
        if verbose and ((ep + 1) in (1, 5, 10, 20, 30, 45, cfg.epochs)):
            a_str = ""
            if row["alpha_low_snr"] is not None:
                c_str = f", coh>=15dB={row['alpha_high_coh']:.3f}" if row["alpha_high_coh"] is not None else ""
                a_str = f" | alpha(<=0dB={row['alpha_low_snr']:.3f}, nc>=15dB={row['alpha_high_snr']:.3f}{c_str})"
            print(
                f"  [{cfg.arch:15s} ep {ep+1:2d}/{cfg.epochs}] "
                f"val_loss={val_loss:.4f} (proj={val_proj:.4f} vs Rx={val_proj_rx:.4f}, "
                f"rel={val_rel:.3f}, sl={val_sl:.4f}){a_str}",
                flush=True,
            )

    if best_val == float("inf"):
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.perf_counter() - t0

    meta = {
        "arch": cfg.arch,
        "n_params": n_params,
        "best_val_loss": round(float(best_val), 5),
        "elapsed_sec": round(elapsed, 2),
        "config": cfg.__dict__,
        "history": history,
    }
    if save_path is not None:
        torch.save({"state_dict": best_state, "meta": meta}, save_path)
    return model, meta


@torch.no_grad()
def apply_frozen_denoiser_batched(
    model: nn.Module,
    X_raw_np: np.ndarray,
    X_ac: torch.Tensor,
    n_sources: int,
    device: str = "cuda",
    batch_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, float | None]:
    """Run a frozen denoiser over grouped arrays ``(K, S, ...) -> (Rz_norm, U_N, mean_alpha)``."""
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    if isinstance(model, ResidualChannelDenoiser):
        model.force_alpha = None

    K, S, tau, two_N, N = X_ac.shape
    flat_ac = X_ac.reshape(K * S, tau, two_N, N)
    flat_rx = compute_empirical_cov_normalized(X_raw_np.reshape(K * S, N, -1), device=dev)

    rz_chunks = []
    alpha_chunks = []
    for st in range(0, K * S, batch_size):
        ed = min(st + batch_size, K * S)
        xb = flat_ac[st:ed].to(device=dev, dtype=torch.float32)
        rxb = flat_rx[st:ed]
        Rz_b, aux = model(xb, rxb)
        rz_chunks.append(Rz_b)
        if aux["alpha"] is not None:
            alpha_chunks.append(aux["alpha"].detach().cpu())

    Rz_all = torch.cat(rz_chunks, dim=0).reshape(K, S, N, N)
    U_N_all = noise_subspace_from_cov(Rz_all, n_sources)
    mean_alpha = float(torch.cat(alpha_chunks).mean().item()) if alpha_chunks else None
    return Rz_all, U_N_all, mean_alpha


def eval_frozen_denoiser_with_diffmusic(
    model: nn.Module,
    X_cal_raw: np.ndarray,
    X_cal_ac: torch.Tensor,
    X_test_raw: np.ndarray,
    X_test_ac: torch.Tensor,
    dm_cfg: DiffMusicConfig,
    y_cal_rad: np.ndarray | None = None,
    use_denoised_for_cal: bool = True,
    precomputed_cal: dict | None = None,
    precomputed_test_un: torch.Tensor | None = None,
    device: str = "cuda",
    seed: int = 101,
) -> dict:
    """Evaluate a completely frozen denoiser front-end paired with Diff-MUSIC.

    Supports two clean zero-CNN-FT operating modes:
      - ``use_denoised_for_cal=True``  (Full Frozen Pipeline): denoised ``U_N``
        feeds BOTH Diff-MUSIC calibration (``L_UL`` or ``L_SL,P``) and test readout.
      - ``use_denoised_for_cal=False`` (Raw-Cal + Frozen-Test): raw ``X_cal``
        calibrates ``(p_hat, g_hat)`` (can be reused via ``precomputed_cal``),
        and the frozen denoiser denoises ``X_test`` before Diff-MUSIC readout.
    """
    t0 = time.perf_counter()
    alpha_cal = None
    alpha_test = None

    if precomputed_cal is not None and not use_denoised_for_cal:
        cal = precomputed_cal
    else:
        if use_denoised_for_cal:
            _, U_N_cal, alpha_cal = apply_frozen_denoiser_batched(
                model, X_cal_raw, X_cal_ac, n_sources=dm_cfg.n_sources, device=device
            )
            cal = calibrate_diff_music_batched(
                X_cal=None,
                cfg=dm_cfg,
                y_cal_rad=y_cal_rad,
                device=device,
                seed=seed,
                U_N_cal=U_N_cal,
            )
        else:
            cal = calibrate_diff_music_batched(
                X_cal=X_cal_raw,
                cfg=dm_cfg,
                y_cal_rad=y_cal_rad,
                device=device,
                seed=seed,
            )

    if precomputed_test_un is not None:
        U_N_test = precomputed_test_un
    else:
        _, U_N_test, alpha_test = apply_frozen_denoiser_batched(
            model, X_test_raw, X_test_ac, n_sources=dm_cfg.n_sources, device=device
        )

    preds_deg = predict_diff_music_batched(
        X_test=None,
        pos_lambda=cal["pos_hat"],
        cfg=dm_cfg,
        device=device,
        gain_complex=cal["gain_hat"] if dm_cfg.calibrate_gain else None,
        U_N_test=U_N_test,
    )
    elapsed = time.perf_counter() - t0
    return {
        "preds_deg": preds_deg,
        "pos_hat": cal["pos_hat"],
        "gain_hat": cal["gain_hat"],
        "elapsed_sec": round(elapsed, 2),
        "alpha_cal": round(alpha_cal, 4) if alpha_cal is not None else None,
        "alpha_test": round(alpha_test, 4) if alpha_test is not None else None,
        "loss_init": round(float(cal["loss_history"][0]), 4),
        "loss_final": round(float(cal["loss_history"][-1]), 4),
    }
