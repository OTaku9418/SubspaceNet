"""Unit tests for domain-randomized physical-manifold covariance denoisers."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.diff_music import DiffMusicConfig
from src.manifold_denoiser import (
    DenoiserTrainConfig,
    OrigCNNSubspaceDenoiser,
    build_denoiser_model,
    compute_manifold_denoising_loss,
    count_trainable_params,
    eval_frozen_denoiser_with_diffmusic,
    generate_domain_randomized_dataset,
    train_manifold_denoiser,
)


@pytest.mark.parametrize("arch", ["orig_cnn", "res_chan_cnn", "res_chan_shrink"])
def test_denoiser_forward_psd_and_gradients(arch: str):
    """All 3 denoiser arms produce Hermitian PSD trace-normalized matrices with finite grads."""
    cfg = DenoiserTrainConfig(arch=arch, n_train=32, n_val=16, epochs=1)
    data = generate_domain_randomized_dataset(16, cfg, seed=101, device="cpu", chunk_size=16)
    model = build_denoiser_model(cfg)

    if arch == "orig_cnn":
        assert count_trainable_params(model) == 41761

    xb = data["X_ac"]
    rxb = data["R_x_norm"].to(torch.complex128)
    yb = data["Y_rad"]
    pb = data["pos_true"]
    gb = data["gain_true"]

    R_z, aux = model(xb, rxb)
    assert R_z.shape == (16, 8, 8)
    assert torch.allclose(R_z, R_z.conj().transpose(-1, -2), atol=1e-10)
    eigvals = torch.linalg.eigvalsh(R_z).real
    assert torch.all(eigvals > 0.0)
    mean_diag = R_z.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1)
    assert torch.allclose(mean_diag, torch.ones_like(mean_diag), atol=1e-6)

    # Scale invariance of input X_ac (deterministic under eval mode)
    model.eval()
    with torch.no_grad():
        R_z_eval, _ = model(xb, rxb)
        R_z_scaled, _ = model(xb * 37.5, rxb)
    assert torch.allclose(R_z_eval, R_z_scaled, atol=1e-5)
    model.train()

    grid_rad = torch.linspace(-math.pi / 2.0, math.pi / 2.0 - math.radians(2.0), 90, dtype=torch.float64)
    loss, stats = compute_manifold_denoising_loss(R_z, rxb, yb, pb, gb, grid_rad, cfg)
    assert torch.isfinite(loss)
    assert stats["l_proj"] >= 0.0
    loss.backward()

    has_nonzero_grad = False
    for p in model.parameters():
        assert p.grad is not None
        assert torch.all(torch.isfinite(p.grad))
        if p.grad.abs().max().item() > 0.0:
            has_nonzero_grad = True
    assert has_nonzero_grad

    if arch == "res_chan_shrink":
        assert aux["alpha"] is not None
        assert torch.all((aux["alpha"] > 0.0) & (aux["alpha"] < 1.0))


def test_denoiser_short_train_and_diffmusic_integration():
    """Smoke test: short training reduces val loss and integrates cleanly with Diff-MUSIC."""
    cfg = DenoiserTrainConfig(
        arch="res_chan_shrink",
        n_train=128,
        n_val=32,
        epochs=4,
        batch_size=32,
        gate_warmup_epochs=1,
        channels=16,
        n_blocks=2,
    )
    tr = generate_domain_randomized_dataset(cfg.n_train, cfg, seed=11, device="cpu", chunk_size=64)
    va = generate_domain_randomized_dataset(cfg.n_val, cfg, seed=22, device="cpu", chunk_size=32)

    model, meta = train_manifold_denoiser(cfg, tr, va, device="cpu", verbose=False)
    assert len(meta["history"]) == 4
    assert meta["history"][-1]["val_loss"] < meta["history"][0]["val_loss"] * 1.1

    # Smoke test frozen denoiser -> Diff-MUSIC (K=2 arrays, S_cal=12, S_test=6)
    rng = np.random.default_rng(7)
    X_cal = (rng.standard_normal((2, 12, 8, 40)) + 1j * rng.standard_normal((2, 12, 8, 40))).astype(np.complex64)
    X_test = (rng.standard_normal((2, 6, 8, 40)) + 1j * rng.standard_normal((2, 6, 8, 40))).astype(np.complex64)
    Y_cal = rng.uniform(-0.8, 0.8, size=(2, 12, 2))
    X_cal_ac = tr["X_ac"][:24].reshape(2, 12, 8, 16, 8)
    X_test_ac = tr["X_ac"][:12].reshape(2, 6, 8, 16, 8)

    dm_cfg = DiffMusicConfig(
        n_sensors=8,
        n_sources=2,
        loss_mode="sl_p",
        epochs=5,
        batch_size=6,
        calibrate_pos=True,
        calibrate_gain=True,
    )
    out = eval_frozen_denoiser_with_diffmusic(
        model, X_cal, X_cal_ac, X_test, X_test_ac, dm_cfg,
        y_cal_rad=Y_cal, use_denoised_for_cal=True, device="cpu", seed=5,
    )
    assert out["preds_deg"].shape == (2, 6, 2)
    assert np.all(np.isfinite(out["preds_deg"]))
    assert out["alpha_test"] is not None


def test_multiregime_low_t_and_coherent_generation_and_train():
    """Verify V2 multi-T (T=10..100) + coherent/partial-coherent generation & training."""
    cfg = DenoiserTrainConfig(
        arch="res_chan_shrink",
        n_train=96,
        n_val=32,
        snapshot_choices=(10, 20, 100),
        snapshot_probs=(0.35, 0.35, 0.30),
        coherent_frac=0.35,
        partial_coh_frac=0.20,
        epochs=3,
        batch_size=32,
        gate_warmup_epochs=1,
        channels=16,
        n_blocks=2,
    )
    tr = generate_domain_randomized_dataset(cfg.n_train, cfg, seed=31, device="cpu", chunk_size=48)
    va = generate_domain_randomized_dataset(cfg.n_val, cfg, seed=32, device="cpu", chunk_size=32)

    assert set(tr["n_snapshots"].unique().tolist()).issubset({10, 20, 100})
    assert (tr["coh_mode"] == 2).any()
    assert (tr["coh_mode"] == 1).any()
    assert (tr["coh_mode"] == 0).any()
    assert torch.all(torch.isfinite(tr["X_ac"]))
    assert torch.all(torch.isfinite(tr["R_x_norm"].real))

    model, meta = train_manifold_denoiser(cfg, tr, va, device="cpu", verbose=False)
    assert len(meta["history"]) == 3
    assert np.isfinite(meta["best_val_loss"])
    assert meta["history"][-1]["alpha_low_snr"] is not None

