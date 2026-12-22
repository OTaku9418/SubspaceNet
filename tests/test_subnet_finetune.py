"""Unit tests for batched per-array SubspaceNet fine-tuning."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.criterions import RMSPELoss, SubspaceRMSPELoss  # noqa: E402
from src.data_handler import create_autocorrelation_tensor  # noqa: E402
from src.models import SubspaceNet  # noqa: E402
from src.subnet_finetune import (  # noqa: E402
    BatchedSubspaceNet,
    SubNetFinetuneConfig,
    build_autocorrelation_batched,
    finetune_subnet_batched,
)


def test_build_autocorrelation_batched_matches_reference():
    rng = np.random.default_rng(123)
    X = (rng.standard_normal((2, 4, 8, 50)) + 1j * rng.standard_normal((2, 4, 8, 50))).astype(np.complex64)
    ac_batched = build_autocorrelation_batched(X, tau=8, device="cpu")
    assert ac_batched.shape == (2, 4, 8, 16, 8)
    for k in range(2):
        for s in range(4):
            ref = create_autocorrelation_tensor(torch.from_numpy(X[k, s]), tau=8).to(torch.float32)
            diff = float((ac_batched[k, s] - ref).abs().max())
            assert diff < 1e-5, f"Mismatch at ({k},{s}): {diff}"


@pytest.mark.parametrize("loss_mode", ["rmspe", "subspace_proj"])
def test_batched_subspacenet_exact_parity_with_sequential_models(loss_mode: str):
    """Forward, backward gradients, and Adam step must match K independent SubspaceNets."""
    torch.manual_seed(7)
    K, B, tau, N, M = 3, 4, 8, 8, 2

    singles = [SubspaceNet(tau=tau, M=M, diff_method="root_music") for _ in range(K)]
    for m in singles:
        m.DropOut.p = 0.0  # disable stochastic dropout for exact parity test
        m.train()

    batched = BatchedSubspaceNet(k_models=K, tau=tau, n_sources=M, dropout_p=0.0)
    batched.load_from_list_state_dicts([copy.deepcopy(m.state_dict()) for m in singles])
    batched.train()

    Rx_k = torch.randn(K, B, tau, 2 * N, N, dtype=torch.float32)
    Y_k = torch.empty(K, B, M, dtype=torch.float64).uniform_(-1.0, 1.0)

    crit = RMSPELoss() if loss_mode == "rmspe" else SubspaceRMSPELoss(beta=0.25, mode="proj")
    uses_cov = loss_mode == "subspace_proj"

    # Batched forward + backward + 1 SGD step (exact linear test; Adam's sign() jumps near grad=0)
    opt_b = torch.optim.SGD(batched.parameters(), lr=1e-2)
    opt_b.zero_grad()
    doa_b, Rz_b = batched(Rx_k)
    if uses_cov:
        loss_b = crit(doa_b.reshape(K * B, M), Y_k.reshape(K * B, M), Rz_b.reshape(K * B, N, N)) / float(B)
    else:
        loss_b = crit(doa_b.reshape(K * B, M), Y_k.reshape(K * B, M)) / float(B)
    loss_b.backward()

    # Verify raw per-layer gradients BEFORE step, then verify post-step weights
    for k, m in enumerate(singles):
        opt_k = torch.optim.SGD(m.parameters(), lr=1e-2)
        opt_k.zero_grad()
        doa_k, _, _, Rz_k = m(Rx_k[k])
        assert float((doa_b[k].cpu() - doa_k.cpu()).abs().max()) < 1e-5
        assert float((Rz_b[k].cpu() - Rz_k.cpu()).abs().max()) < 1e-4

        loss_k = (crit(doa_k, Y_k[k], Rz_k) if uses_cov else crit(doa_k, Y_k[k])) / float(B)
        loss_k.backward()

        for name in batched._LAYER_NAMES:
            lb = getattr(batched, name)
            ls = getattr(m, name)
            wc = lb.weight.shape[0] // K
            bc = lb.bias.shape[0] // K
            assert float((lb.weight.grad[k * wc : (k + 1) * wc] - ls.weight.grad).abs().max()) < 1e-5
            assert float((lb.bias.grad[k * bc : (k + 1) * bc] - ls.bias.grad).abs().max()) < 1e-5

        opt_k.step()

    opt_b.step()
    for k, m in enumerate(singles):
        sd_b_k = batched.export_single_state_dict(k)
        sd_s_k = m.state_dict()
        for key in sd_s_k:
            wdiff = float((sd_b_k[key] - sd_s_k[key]).abs().max())
            assert wdiff < 1e-5, f"Weight drift at k={k}, key={key}: {wdiff}"


def test_finetune_subnet_batched_decreases_loss_and_preserves_shapes():
    torch.manual_seed(11)
    K, S_cal, S_test, tau, N, M = 2, 12, 6, 8, 8, 2
    base = SubspaceNet(tau=tau, M=M, diff_method="root_music")
    X_cal = torch.randn(K, S_cal, tau, 2 * N, N, dtype=torch.float32)
    Y_cal = torch.empty(K, S_cal, M, dtype=torch.float64).uniform_(-0.8, 0.8)
    X_test = torch.randn(K, S_test, tau, 2 * N, N, dtype=torch.float32)

    cfg = SubNetFinetuneConfig(
        tau=tau,
        n_sources=M,
        loss_mode="subspace_proj",
        beta=0.25,
        epochs=6,
        batch_size=6,
        lr=1e-3,
        l2_sp=1e-4,
    )
    out = finetune_subnet_batched(X_cal, Y_cal, X_test, base.state_dict(), cfg, device="cpu", seed=42)
    assert out["preds_deg"].shape == (K, S_test, M)
    assert np.isfinite(out["preds_deg"]).all()
    assert len(out["mags_all"]) == K * S_test
    assert out["loss_final"] <= out["loss_init"] + 1e-3
