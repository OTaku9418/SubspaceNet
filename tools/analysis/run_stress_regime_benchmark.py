"""Comprehensive Multi-Regime Stress Benchmark: Low-Snapshot (T=10, 20) & Coherent Sources.

Evaluates ALL candidate DOA schemes side-by-side on exact matched Mode-B arrays
(K=50 independent physical arrays x S_test=100 held-out test samples = 5000 MC/pt):

  - Classic r-MUSIC (nominal) & Oracle dM (phys., raw empirical covariance)
  - SBL / SBAC blind self-calibrators (SBAC Type III iter+nodil on pos-only;
    KASB-MEC IEEE TAP 2026 on mixed GP+Pos)
  - Diff-MUSIC (raw L_UL+nodil & L_SL,P)
  - SubspaceNet proj+WSD (Zero-Shot OOD & 60-ep Per-Array Fine-Tuned)
  - Scheme-1 FT Hybrid-Gated (50-ep per-array CNN FT + val gate)
  - V1 Universal Frozen Denoiser (trained on T=100 non-coh only -> OOD test)
  - V2 Multi-Regime Universal Frozen Denoisers (trained ONCE on T in {10,20,40,100},
    non-coh + partial-coh + full-coh, SNR [-8,22] dB, ideal/pos/GP/mixed; ZERO FT!):
      * orig_cnn (V2)
      * res_chan_cnn (V2)
      * res_chan_shrink (V2)

Four Stress Slices:
  - Slice A: Low-Snapshot Position-Only (eta=0.05, T in {10, 20}, SNR in {0, 20} dB)
  - Slice B: Low-Snapshot Mixed GP+Pos (eta=0.05, sg=0.10, sphi=10 deg, T in {10, 20}, SNR in {0, 20} dB)
  - Slice C: Coherent Sources (T=100, SNR in {0, 10, 20} dB, both Pos-Only and Mixed GP+Pos),
             reporting BOTH All-Coherent calibration (full-SLP / full-UL) AND
             Calibrated-Array + Coherent Test (physcal)
  - Slice D: Standard T=100 Non-Coherent No-Forgetting Regression Check (V2 vs V1)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import reproduce_array_mismatch as ram  # noqa: E402
from src.diff_music import (  # noqa: E402
    DiffMusicConfig,
    calibrate_diff_music_batched,
    predict_diff_music_batched,
)
from src.hybrid_subnet_diffmusic import (  # noqa: E402
    HybridConfig,
    train_hybrid_subnet_diffmusic_batched,
)
from src.manifold_denoiser import (  # noqa: E402
    DenoiserArch,
    DenoiserTrainConfig,
    apply_frozen_denoiser_batched,
    build_denoiser_model,
    count_trainable_params,
    eval_frozen_denoiser_with_diffmusic,
    generate_domain_randomized_dataset,
    train_manifold_denoiser,
)
from src.sbac import SBACConfig  # noqa: E402
from src.signal_creation import Samples  # noqa: E402
from src.subnet_finetune import (  # noqa: E402
    SubNetFinetuneConfig,
    build_autocorrelation_batched,
    finetune_subnet_batched,
)
from src.utils import set_unified_seed  # noqa: E402
from tools.analysis.run_diff_music_benchmark import (  # noqa: E402
    _eval_classic_rmusic,
    _eval_subnet_zeroshot,
    _position_errors_lambda,
    _score_predictions,
    generate_grouped_point,
)
from tools.analysis.run_mixed_mismatch_benchmark import (  # noqa: E402
    _eval_kasb_mec,
    _eval_sbac_variant,
    generate_mixed_grouped_point,
    mixed_ckpt_path,
)
from tools.analysis.run_snr_sweep import _ckpt_path  # noqa: E402


PROJ_CKPT_ARGS = ("subspace_proj", 0.25, 80, 1234, "cosine", 50, 1e-5)
V2_SNAPSHOT_CHOICES = (10, 20, 40, 100)
V2_SNAPSHOT_PROBS = (0.25, 0.25, 0.15, 0.35)
V2_COHERENT_FRAC = 0.25
V2_PARTIAL_COH_FRAC = 0.15


def _ckpt_dir() -> Path:
    d = ram.DATA_ROOT / "weights" / "manifold_denoiser"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _v2_ckpt_path(arch: str, n_train: int, epochs: int, seed: int) -> Path:
    return _ckpt_dir() / f"universal_v2_{arch}_n{n_train}_ep{epochs}_s{seed}.pt"


def _v1_shrink_ckpt_path() -> Path:
    return _ckpt_dir() / "universal_denoiser_res_chan_shrink_n60000_ep60_s1234.pt"


def _make_v2_cfg(arch: DenoiserArch, n_train: int, n_val: int, epochs: int, batch_size: int, seed: int) -> DenoiserTrainConfig:
    return DenoiserTrainConfig(
        arch=arch,
        n_train=n_train,
        n_val=n_val,
        snapshot_choices=V2_SNAPSHOT_CHOICES,
        snapshot_probs=V2_SNAPSHOT_PROBS,
        coherent_frac=V2_COHERENT_FRAC,
        partial_coh_frac=V2_PARTIAL_COH_FRAC,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        data_seed=91001,
        val_seed=92002,
    )


def _load_or_train_v2_arms(
    arms: list[DenoiserArch],
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    seed: int,
    device: str,
    force_retrain: bool = False,
) -> tuple[dict[str, torch.nn.Module], dict[str, dict]]:
    models: dict[str, torch.nn.Module] = {}
    metas: dict[str, dict] = {}
    need_train = [a for a in arms if force_retrain or not _v2_ckpt_path(a, n_train, epochs, seed).exists()]

    train_data = None
    val_data = None
    if need_train:
        t0 = time.perf_counter()
        base_cfg = _make_v2_cfg("res_chan_shrink", n_train, n_val, epochs, batch_size, seed)
        print(
            f"[V2 Data] generating multi-regime train={n_train}, val={n_val} "
            f"(T in {V2_SNAPSHOT_CHOICES}, coh={V2_COHERENT_FRAC}, pcoh={V2_PARTIAL_COH_FRAC}, "
            f"SNR [{base_cfg.snr_min_db:g}, {base_cfg.snr_max_db:g}] dB)...",
            flush=True,
        )
        train_data = generate_domain_randomized_dataset(n_train, base_cfg, seed=base_cfg.data_seed, device=device)
        val_data = generate_domain_randomized_dataset(n_val, base_cfg, seed=base_cfg.val_seed, device=device)
        print(f"[V2 Data] ready in {time.perf_counter() - t0:.1f}s", flush=True)

    for arch in arms:
        ckpt = _v2_ckpt_path(arch, n_train, epochs, seed)
        cfg = _make_v2_cfg(arch, n_train, n_val, epochs, batch_size, seed)
        if ckpt.exists() and not force_retrain:
            payload = torch.load(ckpt, map_location="cpu")
            model = build_denoiser_model(cfg)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            models[arch] = model
            metas[arch] = payload["meta"]
            print(
                f"[Load V2] {arch:15s} ({count_trainable_params(model):,} params, "
                f"best_val={payload['meta']['best_val_loss']:.5f}) <- {ckpt.name}",
                flush=True,
            )
        else:
            print(f"\n[Train V2] arm={arch} ...", flush=True)
            model, meta = train_manifold_denoiser(
                cfg, train_data, val_data, device=device, save_path=str(ckpt), verbose=True
            )
            models[arch] = model
            metas[arch] = meta
            print(
                f"[Done  V2] {arch:15s} ({meta['n_params']:,} params, best_val={meta['best_val_loss']:.5f}, "
                f"{meta['elapsed_sec']:.1f}s) -> {ckpt.name}",
                flush=True,
            )
    return models, metas


def _load_v1_shrink() -> torch.nn.Module:
    ckpt = _v1_shrink_ckpt_path()
    payload = torch.load(ckpt, map_location="cpu")
    cfg = DenoiserTrainConfig(arch="res_chan_shrink")
    model = build_denoiser_model(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def generate_stress_grouped_point(
    eta: float,
    sigma_g: float,
    sigma_phi_deg: float,
    power_snr_db: float,
    n_snapshots: int,
    signal_nature: str,
    k_arrays: int,
    s_cal: int,
    s_test: int,
    seed: int,
) -> dict:
    """Generate grouped Mode-B arrays under arbitrary snapshot count T and coherence."""
    p = ram.make_params(
        eta=float(eta),
        gain_err_std=float(sigma_g),
        phase_err_std_deg=float(sigma_phi_deg),
        shared_array_mismatch=True,
        spacing_mode="additive",
    )
    p.set_parameter("T", int(n_snapshots))
    p.set_parameter("signal_nature", str(signal_nature))
    p.set_parameter("snr", float(power_snr_db) / 2.0)

    set_unified_seed(seed)
    sm = Samples(p)
    N, M, T = p.N, p.M, p.T
    pos_nom = np.arange(N, dtype=np.float64) * 0.5

    X_cal = np.empty((k_arrays, s_cal, N, T), dtype=np.complex64)
    Y_cal_rad = np.empty((k_arrays, s_cal, M), dtype=np.float64)
    X_test = np.empty((k_arrays, s_test, N, T), dtype=np.complex64)
    Y_test_rad = np.empty((k_arrays, s_test, M), dtype=np.float64)
    pos_true = np.empty((k_arrays, N), dtype=np.float64)
    gain_true = np.empty((k_arrays, N), dtype=np.complex128)

    for k in range(k_arrays):
        state = sm._draw_mismatch_state()
        pos_true[k] = pos_nom + state.dist_offset
        gain_true[k] = state.gamma
        for s in range(s_cal):
            sm.set_doa(None)
            x_ks, _, _, _ = sm.samples_creation(mismatch_state=state)
            X_cal[k, s] = x_ks.astype(np.complex64)
            Y_cal_rad[k, s] = np.sort(np.asarray(sm.doa, dtype=np.float64))
        for s in range(s_test):
            sm.set_doa(None)
            x_ks, _, _, _ = sm.samples_creation(mismatch_state=state)
            X_test[k, s] = x_ks.astype(np.complex64)
            Y_test_rad[k, s] = np.sort(np.asarray(sm.doa, dtype=np.float64))

    return {
        "params": p,
        "pos_nom": pos_nom,
        "pos_true": pos_true,
        "gain_true": gain_true,
        "X_cal": X_cal,
        "Y_cal_rad": Y_cal_rad,
        "X_test": X_test,
        "Y_test_rad": Y_test_rad,
    }


def _eval_stress_point(
    case: dict,
    v2_models: dict[str, torch.nn.Module],
    v1_shrink: torch.nn.Module,
    device: str,
    s_cal: int = 500,
) -> dict:
    t0 = time.perf_counter()
    eta = float(case["eta"])
    sg = float(case["sigma_g"])
    sphi = float(case["sigma_phi_deg"])
    snr = float(case["snr"])
    T = int(case["T"])
    nature = str(case["signal_nature"])
    is_mixed = (sg > 0.0) or (sphi > 0.0)
    is_coh = nature == "coherent"

    d = generate_stress_grouped_point(
        eta=eta, sigma_g=sg, sigma_phi_deg=sphi, power_snr_db=snr,
        n_snapshots=T, signal_nature=nature,
        k_arrays=50, s_cal=s_cal, s_test=100, seed=int(case["seed"]),
    )
    X_cal, Y_cal = d["X_cal"], d["Y_cal_rad"]
    X_test, gts_deg = d["X_test"], np.rad2deg(d["Y_test_rad"])
    pos_true, gain_true, pos_nom = d["pos_true"], d["gain_true"], d["pos_nom"]
    X_cal_ac = build_autocorrelation_batched(X_cal, ram.TAU_LAGS, device=device)
    X_test_ac = build_autocorrelation_batched(X_test, ram.TAU_LAGS, device=device)

    res: dict[str, dict] = {}

    # 1. Classic r-MUSIC & Physical Oracle dM(phys.) on raw X_test
    res["classic_rmusic"] = _eval_classic_rmusic(X_test, gts_deg, d["params"])

    cfg_slp = DiffMusicConfig(
        n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
        loss_mode="sl_p", epochs=160, batch_size=64, lr=1e-2, lr_gain=2e-2,
        calibrate_pos=True, calibrate_gain=is_mixed,
    )
    cfg_ul = DiffMusicConfig(
        n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
        loss_mode="ul", epochs=160, batch_size=64, lr=6e-3, lr_gain=1.2e-2,
        calibrate_pos=True, calibrate_gain=is_mixed,
    )
    oracle_pred = predict_diff_music_batched(
        X_test, pos_true, cfg_slp, device=device,
        gain_complex=(gain_true if is_mixed else None),
    )
    res["dM_phys"] = _score_predictions(oracle_pred, gts_deg, ram.M_SOURCES)

    # 2. Modern SBL / SBAC blind baseline (0 cal)
    if is_mixed:
        res["sbl_baseline"] = {
            "name": "KASB-MEC (GP)",
            **_eval_kasb_mec(X_test, gts_deg, sigma_g=sg, sigma_phi_deg=sphi, device=device),
        }
    else:
        sbac_cfg = SBACConfig(
            mode="location", n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
            linearize_mode="iterative", location_gauge="nodilation", max_iter=1500,
        )
        res["sbl_baseline"] = {
            "name": "SBAC III (iter+nodil)",
            **_eval_sbac_variant(X_test, gts_deg, sbac_cfg, device=device),
        }

    # 3. Raw Diff-MUSIC (L_SL,P & L_UL+nodil)
    t_dm = time.perf_counter()
    raw_cal_slp = calibrate_diff_music_batched(X_cal, cfg_slp, y_cal_rad=Y_cal, device=device, seed=202)
    raw_pred_slp = predict_diff_music_batched(
        X_test, raw_cal_slp["pos_hat"], cfg_slp, device=device,
        gain_complex=(raw_cal_slp["gain_hat"] if is_mixed else None),
    )
    res["diffmusic_slp"] = {
        **_score_predictions(raw_pred_slp, gts_deg, ram.M_SOURCES),
        **_position_errors_lambda(raw_cal_slp["pos_hat"], pos_true, pos_nom),
        "cal_sec": round(time.perf_counter() - t_dm, 2),
    }

    t_ul = time.perf_counter()
    raw_cal_ul = calibrate_diff_music_batched(X_cal, cfg_ul, y_cal_rad=None, device=device, seed=101)
    raw_pred_ul = predict_diff_music_batched(
        X_test, raw_cal_ul["pos_hat"], cfg_ul, device=device,
        gain_complex=(raw_cal_ul["gain_hat"] if is_mixed else None),
    )
    res["diffmusic_ul"] = {
        **_score_predictions(raw_pred_ul, gts_deg, ram.M_SOURCES),
        **_position_errors_lambda(raw_cal_ul["pos_hat"], pos_true, pos_nom),
        "cal_sec": round(time.perf_counter() - t_ul, 2),
    }

    # 4. SubspaceNet proj+WSD (Zero-Shot OOD & 60-ep Per-Array Fine-Tuning on S_cal)
    ckpt = mixed_ckpt_path(eta, sg, sphi, snr) if is_mixed else _ckpt_path(eta, snr, *PROJ_CKPT_ARGS)
    base_sd = torch.load(ckpt, map_location="cpu")
    res["subnet_zs"] = _eval_subnet_zeroshot(
        X_test_ac.reshape(-1, ram.TAU_LAGS, 2 * ram.N_SENSORS, ram.N_SENSORS),
        gts_deg, eta, snr, ckpt, device=device,
    )
    ft_cfg = SubNetFinetuneConfig(
        tau=ram.TAU_LAGS, n_sources=ram.M_SOURCES, loss_mode="subspace_proj",
        beta=0.25, epochs=60, batch_size=128, lr=5e-4, lr_min=2e-5, l2_sp=5e-4,
    )
    ft_out = finetune_subnet_batched(
        X_cal_ac, torch.from_numpy(Y_cal), X_test_ac, base_sd, ft_cfg, device=device, seed=1001,
    )
    res["subnet_ft"] = {
        **_score_predictions(ft_out["preds_deg"], gts_deg, ram.M_SOURCES),
        "ft_sec": ft_out["ft_sec"],
    }

    # 5. Scheme-1 Per-Array Fine-Tuned Hybrid-Gated (for non-coherent low-T; on coherent raw Stage-1 collapses)
    if not is_coh:
        hcfg = HybridConfig(
            tau=ram.TAU_LAGS, n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
            calibrate_pos=True, calibrate_gain=is_mixed, epochs=50, batch_size=128,
            lr_cnn=5e-4, l2_sp=5e-4,
        )
        hout = train_hybrid_subnet_diffmusic_batched(
            X_cal, X_cal_ac, Y_cal, X_test, X_test_ac, base_sd, hcfg, device=device, seed=2001,
        )
        res["ft_hybrid_pure"] = _score_predictions(hout["preds_pure_deg"], gts_deg, ram.M_SOURCES)
        res["ft_hybrid_gated"] = {
            **_score_predictions(hout["preds_gated_deg"], gts_deg, ram.M_SOURCES),
            "gate_w_mean": hout["gate_w_mean"],
            "elapsed_sec": hout["elapsed_sec"],
        }

    # 6. V1 Frozen Denoiser (OOD zero-shot check: trained ONLY on T=100 non-coh)
    _, U_N_test_v1, a_v1 = apply_frozen_denoiser_batched(
        v1_shrink, X_test, X_test_ac, n_sources=ram.M_SOURCES, device=device
    )
    v1_mode_cal = is_coh
    out_v1 = eval_frozen_denoiser_with_diffmusic(
        v1_shrink, X_cal, X_cal_ac, X_test, X_test_ac, cfg_slp,
        y_cal_rad=Y_cal, use_denoised_for_cal=v1_mode_cal,
        precomputed_cal=(None if v1_mode_cal else raw_cal_slp),
        precomputed_test_un=U_N_test_v1, device=device, seed=202,
    )
    res["v1_shrink_ood"] = {
        **_score_predictions(out_v1["preds_deg"], gts_deg, ram.M_SOURCES),
        "alpha_test": round(a_v1, 4) if a_v1 is not None else None,
        "cal_mode": "full_slp" if v1_mode_cal else "rawcal_slp",
    }

    # 7. V2 Multi-Regime Frozen Universal Denoisers (ZERO per-array CNN FT!)
    v2_res: dict[str, dict] = {}
    for arch, model in v2_models.items():
        _, U_N_test_a, a_test = apply_frozen_denoiser_batched(
            model, X_test, X_test_ac, n_sources=ram.M_SOURCES, device=device
        )
        entry: dict[str, dict] = {}

        # (a) Full Frozen Pipeline: Denoised X_cal + Denoised X_test -> Diff-MUSIC L_SL,P
        out_full_slp = eval_frozen_denoiser_with_diffmusic(
            model, X_cal, X_cal_ac, X_test, X_test_ac, cfg_slp,
            y_cal_rad=Y_cal, use_denoised_for_cal=True,
            precomputed_test_un=U_N_test_a, device=device, seed=202,
        )
        entry["full_slp"] = {
            **_score_predictions(out_full_slp["preds_deg"], gts_deg, ram.M_SOURCES),
            **_position_errors_lambda(out_full_slp["pos_hat"], pos_true, pos_nom),
            "alpha_test": round(a_test, 4) if a_test is not None else None,
            "elapsed_sec": out_full_slp["elapsed_sec"],
        }

        if not is_coh:
            # (b) Raw-Cal + Frozen-Test (unbiased raw Stage-1 + frozen test denoiser)
            out_raw_slp = eval_frozen_denoiser_with_diffmusic(
                model, X_cal, X_cal_ac, X_test, X_test_ac, cfg_slp,
                y_cal_rad=Y_cal, use_denoised_for_cal=False,
                precomputed_cal=raw_cal_slp, precomputed_test_un=U_N_test_a,
                device=device, seed=202,
            )
            entry["rawcal_slp"] = {
                **_score_predictions(out_raw_slp["preds_deg"], gts_deg, ram.M_SOURCES),
                "alpha_test": round(a_test, 4) if a_test is not None else None,
            }
        else:
            # (b-coh) Calibrated-Array + Coherent Test (true physical manifold + frozen V2 denoiser)
            pred_phys = predict_diff_music_batched(
                X_test=None, pos_lambda=pos_true, cfg=cfg_slp, device=device,
                gain_complex=(gain_true if is_mixed else None), U_N_test=U_N_test_a,
            )
            entry["physcal"] = {
                **_score_predictions(pred_phys, gts_deg, ram.M_SOURCES),
                "alpha_test": round(a_test, 4) if a_test is not None else None,
            }

        # (c) Unsupervised L_UL+nodil (0 labels, 0 CNN FT) for hero shrinkage arm
        if arch == "res_chan_shrink":
            out_full_ul = eval_frozen_denoiser_with_diffmusic(
                model, X_cal, X_cal_ac, X_test, X_test_ac, cfg_ul,
                y_cal_rad=None, use_denoised_for_cal=True,
                precomputed_test_un=U_N_test_a, device=device, seed=101,
            )
            entry["full_ul"] = {
                **_score_predictions(out_full_ul["preds_deg"], gts_deg, ram.M_SOURCES),
                **_position_errors_lambda(out_full_ul["pos_hat"], pos_true, pos_nom),
                "elapsed_sec": out_full_ul["elapsed_sec"],
            }
            if not is_coh:
                out_raw_ul = eval_frozen_denoiser_with_diffmusic(
                    model, X_cal, X_cal_ac, X_test, X_test_ac, cfg_ul,
                    y_cal_rad=None, use_denoised_for_cal=False,
                    precomputed_cal=raw_cal_ul, precomputed_test_un=U_N_test_a,
                    device=device, seed=101,
                )
                entry["rawcal_ul"] = _score_predictions(out_raw_ul["preds_deg"], gts_deg, ram.M_SOURCES)

        v2_res[arch] = entry

    res["v2_arms"] = v2_res
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return {**case, "results": res}


def _print_stress_row(row: dict) -> None:
    r = row["results"]
    is_coh = row["signal_nature"] == "coherent"
    sbl = r["sbl_baseline"]
    print(f"\n  [{row['label']}] ({r['elapsed_sec']}s)", flush=True)
    ft_hyb = f"  FT-HybGate={r['ft_hybrid_gated']['deg']:.3f}" if "ft_hybrid_gated" in r else ""
    print(
        f"    Baselines : rMUSIC={r['classic_rmusic']['deg']:.3f}  Oracle={r['dM_phys']['deg']:.3f}  "
        f"{sbl['name']}={sbl['deg']:.3f}  DM-SLP={r['diffmusic_slp']['deg']:.3f}  "
        f"DM-UL={r['diffmusic_ul']['deg']:.3f}",
        flush=True,
    )
    print(
        f"    SubNet/V1 : SubNet-ZS={r['subnet_zs']['deg']:.3f}  SubNet-FT={r['subnet_ft']['deg']:.3f}"
        f"{ft_hyb}  V1-Shrink(OOD)={r['v1_shrink_ood']['deg']:.3f}",
        flush=True,
    )
    for arch, ar in r["v2_arms"].items():
        a_val = ar["full_slp"].get("alpha_test")
        a_s = f"(a={a_val:.2f})" if a_val is not None else "        "
        if not is_coh:
            ul_s = f" | rawcal-UL={ar['rawcal_ul']['deg']:.3f}, full-UL={ar['full_ul']['deg']:.3f}" if "rawcal_ul" in ar else ""
            print(
                f"    V2 {arch:15s} {a_s}: rawcal-SLP={ar['rawcal_slp']['deg']:.3f} (p99={ar['rawcal_slp']['p99']:.1f}), "
                f"full-SLP={ar['full_slp']['deg']:.3f}{ul_s}",
                flush=True,
            )
        else:
            ul_s = f" | full-UL={ar['full_ul']['deg']:.3f}" if "full_ul" in ar else ""
            print(
                f"    V2 {arch:15s} {a_s}: full-SLP(all-coh)={ar['full_slp']['deg']:.3f} (pos={ar['full_slp']['pos_rmse_centered']:.4f}), "
                f"phys-cal={ar['physcal']['deg']:.3f} (p99={ar['physcal']['p99']:.1f}){ul_s}",
                flush=True,
            )


def _run_t100_regression(v2_models: dict[str, torch.nn.Module], device: str) -> list[dict]:
    """Verify V2 universal checkpoint retains V1 accuracy on standard T=100 non-coh."""
    v1_ref = json.loads(
        (ram.DATA_ROOT / "simulations" / "results" / "manifold_denoiser_ablation.json").read_text(encoding="utf-8")
    )
    reg_cases = [
        {"label": "Pos eta=0.05, -5 dB (T=100)",  "kind": "pos",   "eta": 0.05, "snr": -5.0, "seed": 2026, "ref_label": "eta=0.05, -5 dB (S_cal=500)"},
        {"label": "Pos eta=0.05, 0 dB (T=100)",   "kind": "pos",   "eta": 0.05, "snr": 0.0,  "seed": 2026, "ref_label": "eta=0.05, 0 dB (S_cal=500)"},
        {"label": "Pos eta=0.05, 20 dB (T=100)",  "kind": "pos",   "eta": 0.05, "snr": 20.0, "seed": 3004, "ref_label": "eta=0.05, 20 dB (S_cal=500)"},
        {"label": "Mixed, -5 dB (T=100)",         "kind": "mixed", "eta": 0.05, "snr": -5.0, "seed": 7000, "ref_label": "Mixed, -5 dB (S_cal=500)"},
        {"label": "Mixed, 0 dB (T=100)",          "kind": "mixed", "eta": 0.05, "snr": 0.0,  "seed": 7001, "ref_label": "Mixed, 0 dB (S_cal=500)"},
        {"label": "Mixed, 10 dB (T=100)",         "kind": "mixed", "eta": 0.05, "snr": 10.0, "seed": 7002, "ref_label": "Mixed, 10 dB (S_cal=500)"},
        {"label": "Mixed, 20 dB (T=100)",         "kind": "mixed", "eta": 0.05, "snr": 20.0, "seed": 7003, "ref_label": "Mixed, 20 dB (S_cal=500)"},
    ]
    rows = []
    for c in reg_cases:
        is_mixed = c["kind"] == "mixed"
        if is_mixed:
            d = generate_mixed_grouped_point(0.05, 0.10, 10.0, c["snr"], 50, 500, 100, c["seed"])
            r_ref = next(r for r in v1_ref["mixed_rows"] if r["label"] == c["ref_label"])
        else:
            d = generate_grouped_point(c["eta"], c["snr"], 50, 500, 100, c["seed"])
            r_ref = next(r for r in v1_ref["pos_rows"] if r["label"] == c["ref_label"])
        X_cal_ac = build_autocorrelation_batched(d["X_cal"], ram.TAU_LAGS, device=device)
        X_test_ac = build_autocorrelation_batched(d["X_test"], ram.TAU_LAGS, device=device)
        gts_deg = np.rad2deg(d["Y_test_rad"])

        cfg_slp = DiffMusicConfig(
            n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
            loss_mode="sl_p", epochs=160, batch_size=64, lr=1e-2, lr_gain=2e-2,
            calibrate_pos=True, calibrate_gain=is_mixed,
        )
        raw_cal = calibrate_diff_music_batched(d["X_cal"], cfg_slp, y_cal_rad=d["Y_cal_rad"], device=device, seed=202)
        v2_scores = {}
        for arch, model in v2_models.items():
            _, U_N_test, a_t = apply_frozen_denoiser_batched(model, d["X_test"], X_test_ac, ram.M_SOURCES, device=device)
            out = eval_frozen_denoiser_with_diffmusic(
                model, d["X_cal"], X_cal_ac, d["X_test"], X_test_ac, cfg_slp,
                y_cal_rad=d["Y_cal_rad"], use_denoised_for_cal=False,
                precomputed_cal=raw_cal, precomputed_test_un=U_N_test, device=device, seed=202,
            )
            v2_scores[arch] = {
                **_score_predictions(out["preds_deg"], gts_deg, ram.M_SOURCES),
                "alpha_test": round(a_t, 4) if a_t is not None else None,
            }

        v1_s = r_ref["arms"]["res_chan_shrink"]["rawcal_slp"]["deg"]
        v2_s = v2_scores["res_chan_shrink"]["deg"]
        a_s = v2_scores["res_chan_shrink"]["alpha_test"]
        print(
            f"  [Reg {c['label']:28s}] Oracle={r_ref['refs']['dM_phys']['deg']:.3f} | "
            f"V1-Shrink={v1_s:.3f} -> V2-Shrink={v2_s:.3f} (a={a_s:.2f})",
            flush=True,
        )
        rows.append({
            **c,
            "oracle_deg": r_ref["refs"]["dM_phys"]["deg"],
            "v1_shrink_deg": v1_s,
            "v2_arms": v2_scores,
        })
    return rows


def main():
    p = argparse.ArgumentParser(description="Low-Snapshot & Coherent Multi-Regime Stress Benchmark")
    p.add_argument("--mode", choices=["train", "eval", "all"], default="all")
    p.add_argument("--arms", default="orig_cnn,res_chan_cnn,res_chan_shrink")
    p.add_argument("--n_train", type=int, default=90000)
    p.add_argument("--n_val", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--force_retrain", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--out",
        default=str(ram.DATA_ROOT / "simulations" / "results" / "stress_lowt_coherent_benchmark.json"),
    )
    args = p.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    v2_models, v2_metas = _load_or_train_v2_arms(
        arms=arms, n_train=args.n_train, n_val=args.n_val,
        epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
        device=dev, force_retrain=args.force_retrain,
    )
    if args.mode == "train":
        print("\n[V2 Train-only complete]", flush=True)
        return

    v1_shrink = _load_v1_shrink()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Incremental resume cache
    prev = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    slices_cases = {
        "slice_a_lowt_pos": [
            {"label": "Pos T=10, 0 dB",  "eta": 0.05, "sigma_g": 0.0, "sigma_phi_deg": 0.0, "snr": 0.0,  "T": 10, "signal_nature": "non-coherent", "seed": 8100},
            {"label": "Pos T=10, 20 dB", "eta": 0.05, "sigma_g": 0.0, "sigma_phi_deg": 0.0, "snr": 20.0, "T": 10, "signal_nature": "non-coherent", "seed": 8101},
            {"label": "Pos T=20, 0 dB",  "eta": 0.05, "sigma_g": 0.0, "sigma_phi_deg": 0.0, "snr": 0.0,  "T": 20, "signal_nature": "non-coherent", "seed": 8102},
            {"label": "Pos T=20, 20 dB", "eta": 0.05, "sigma_g": 0.0, "sigma_phi_deg": 0.0, "snr": 20.0, "T": 20, "signal_nature": "non-coherent", "seed": 8103},
        ],
        "slice_b_lowt_mixed": [
            {"label": "Mixed T=10, 0 dB",  "eta": 0.05, "sigma_g": 0.10, "sigma_phi_deg": 10.0, "snr": 0.0,  "T": 10, "signal_nature": "non-coherent", "seed": 8200},
            {"label": "Mixed T=10, 20 dB", "eta": 0.05, "sigma_g": 0.10, "sigma_phi_deg": 10.0, "snr": 20.0, "T": 10, "signal_nature": "non-coherent", "seed": 8201},
            {"label": "Mixed T=20, 0 dB",  "eta": 0.05, "sigma_g": 0.10, "sigma_phi_deg": 10.0, "snr": 0.0,  "T": 20, "signal_nature": "non-coherent", "seed": 8202},
            {"label": "Mixed T=20, 20 dB", "eta": 0.05, "sigma_g": 0.10, "sigma_phi_deg": 10.0, "snr": 20.0, "T": 20, "signal_nature": "non-coherent", "seed": 8203},
        ],
        "slice_c_coherent_pos": [
            {"label": "Coh Pos, 0 dB",  "eta": 0.05, "sigma_g": 0.0, "sigma_phi_deg": 0.0, "snr": 0.0,  "T": 100, "signal_nature": "coherent", "seed": 8300},
            {"label": "Coh Pos, 10 dB", "eta": 0.05, "sigma_g": 0.0, "sigma_phi_deg": 0.0, "snr": 10.0, "T": 100, "signal_nature": "coherent", "seed": 8301},
            {"label": "Coh Pos, 20 dB", "eta": 0.05, "sigma_g": 0.0, "sigma_phi_deg": 0.0, "snr": 20.0, "T": 100, "signal_nature": "coherent", "seed": 8302},
        ],
        "slice_c_coherent_mixed": [
            {"label": "Coh Mixed, 0 dB",  "eta": 0.05, "sigma_g": 0.10, "sigma_phi_deg": 10.0, "snr": 0.0,  "T": 100, "signal_nature": "coherent", "seed": 8400},
            {"label": "Coh Mixed, 10 dB", "eta": 0.05, "sigma_g": 0.10, "sigma_phi_deg": 10.0, "snr": 10.0, "T": 100, "signal_nature": "coherent", "seed": 8401},
            {"label": "Coh Mixed, 20 dB", "eta": 0.05, "sigma_g": 0.10, "sigma_phi_deg": 10.0, "snr": 20.0, "T": 100, "signal_nature": "coherent", "seed": 8402},
        ],
    }

    state = {
        "benchmark": "stress_lowt_coherent_benchmark",
        "v2_train_meta": {
            a: {k: v for k, v in v2_metas[a].items() if k != "history"} for a in arms
        },
        "v2_history_tail": {a: v2_metas[a]["history"][-1] for a in arms},
        "slice_a_lowt_pos": prev.get("slice_a_lowt_pos", []),
        "slice_b_lowt_mixed": prev.get("slice_b_lowt_mixed", []),
        "slice_c_coherent_pos": prev.get("slice_c_coherent_pos", []),
        "slice_c_coherent_mixed": prev.get("slice_c_coherent_mixed", []),
        "slice_d_t100_regression": prev.get("slice_d_t100_regression", []),
    }

    for sname, cases in slices_cases.items():
        print(f"\n==================== {sname.upper()} ====================", flush=True)
        done_map = {r["label"]: r for r in state[sname]}
        new_rows = []
        for c in cases:
            if c["label"] in done_map:
                row = done_map[c["label"]]
                _print_stress_row(row)
                new_rows.append(row)
                continue
            row = _eval_stress_point(c, v2_models, v1_shrink, device=dev, s_cal=500)
            _print_stress_row(row)
            new_rows.append(row)
            state[sname] = new_rows
            out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        state[sname] = new_rows
        out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    print("\n==================== SLICE D: T=100 NO-FORGETTING CHECK ====================", flush=True)
    if len(state["slice_d_t100_regression"]) < 7:
        state["slice_d_t100_regression"] = _run_t100_regression(v2_models, device=dev)
        out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    else:
        for r in state["slice_d_t100_regression"]:
            print(
                f"  [Reg {r['label']:28s}] Oracle={r['oracle_deg']:.3f} | "
                f"V1-Shrink={r['v1_shrink_deg']:.3f} -> V2-Shrink={r['v2_arms']['res_chan_shrink']['deg']:.3f}",
                flush=True,
            )

    print(f"\n[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
