"""Mode-B Mixed Imperfection Benchmark: Simultaneous Gain-Phase + Sensor Position Mismatch.

Evaluates moderate, physically realistic simultaneous array imperfections:
    - Sensor position mismatch: ``eta = 0.05`` lambda (additive, uniform ``[-eta, eta]``,
      RMS std = ``0.0289`` lambda, +-10% of nominal half-wavelength spacing)
    - Channel gain error: ``sigma_g = 0.10`` (10% linear std ~ 0.8 dB)
    - Channel phase error: ``sigma_phi = 10.0 deg`` (zero-mean, zero-linear-slope ramp gauge)
    - Shared array mismatch per physical array (``shared_array_mismatch=True``, ``bias=0``)

Protocol (Mode B across 4 Power SNRs ``{-5, 0, 10, 20} dB`` + ``S_cal`` sensitivity at 20 dB):
    ``K = 50`` independent physical arrays x ``S_test = 100`` held-out test samples
    (``5000`` test samples/SNR), ``S_cal = 500`` calibration samples per array
    (``N = 8, M = 2, T = 100``).

Baselines evaluated on the EXACT SAME held-out samples:
    - Classic r-MUSIC (nominal) & dM (phys., oracle with true pos & true gain)
    - SBL / SBAC blind self-calibrators (0 cal):
        * SBAC Type II (gain-phase, ramp)
        * SBAC Type III (location, iter+nodil)
        * KASB-MEC (IEEE TAP 2026, matched gain-phase prior)
    - Diff-MUSIC (IEEE ICC 2025):
        * pos-only (L_UL+nodil & L_SL,P) — shows model misspecification under mixed error
        * joint p+g (L_UL+nodil & L_SL,P) — full Eq. (2) joint gain-phase + position calibration
    - SubspaceNet (proj+WSD):
        * Transfer ZS (pre-trained on pos-only eta=0.05, zero-shot on unseen gain-phase)
        * Matched Mixed ZS (pre-trained on mixed mismatch distribution, 0 cal)
        * Matched Mixed FT (per-array supervised fine-tuning on same S_cal samples)
    - Scheme-1 Hybrid SubNet + Diff-MUSIC (joint p+g): Pure & Val-Gated
"""

from __future__ import annotations

import argparse
import json
import math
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
from src.kasb_mec import KASBMECConfig, estimate_kasb_mec_batch  # noqa: E402
from src.models import ModelGenerator  # noqa: E402
from src.sbac import SBACConfig, estimate_sbac_batch  # noqa: E402
from src.signal_creation import Samples  # noqa: E402
from src.subnet_finetune import (  # noqa: E402
    SubNetFinetuneConfig,
    build_autocorrelation_batched,
    finetune_subnet_batched,
)
from src.training import TrainingParams, train_model  # noqa: E402
from src.utils import set_unified_seed  # noqa: E402
from tools.analysis.run_diff_music_benchmark import (  # noqa: E402
    _eval_classic_rmusic,
    _eval_subnet_zeroshot,
    _round4,
    _score_predictions,
)
from tools.analysis.run_snr_sweep import _ckpt_path, _snr_tag  # noqa: E402


PROJ_CKPT_ARGS = ("subspace_proj", 0.25, 80, 1234, "cosine", 50, 1e-5)


def make_mixed_params(eta: float, sigma_g: float, sigma_phi_deg: float, power_snr_db: float):
    p = ram.make_params(
        eta=float(eta),
        gain_err_std=float(sigma_g),
        phase_err_std_deg=float(sigma_phi_deg),
        shared_array_mismatch=True,
        spacing_mode="additive",
    )
    p.set_parameter("snr", float(power_snr_db) / 2.0)
    return p


def mixed_ckpt_path(eta: float, sigma_g: float, sigma_phi_deg: float, power_snr_db: float, seed: int = 1234) -> Path:
    etag = f"{eta:g}".replace(".", "p")
    gtag = f"{sigma_g:g}".replace(".", "p")
    ptag = f"{sigma_phi_deg:g}".replace(".", "p")
    stag = _snr_tag(power_snr_db)
    name = f"mixed_eta={etag}_sg={gtag}_sphi={ptag}_psnr={stag}_base_s{seed}_subspace_proj_b0p25_ep80_cos_h50_min1em05.pt"
    return ram.DATA_ROOT / "weights" / "array_mismatch" / "mixed_mismatch" / name


def train_or_load_mixed_subnet_ckpt(
    eta: float,
    sigma_g: float,
    sigma_phi_deg: float,
    power_snr_db: float,
    n_train: int = 45000,
    epochs: int = 80,
    seed: int = 1234,
    device: str = "cuda",
) -> Path:
    ckpt = mixed_ckpt_path(eta, sigma_g, sigma_phi_deg, power_snr_db, seed=seed)
    if ckpt.exists():
        print(f"  [ckpt ] reuse mixed SubNet -> {ckpt.name}", flush=True)
        return ckpt

    t0 = time.perf_counter()
    params = make_mixed_params(eta, sigma_g, sigma_phi_deg, power_snr_db)
    print(
        f"  [train] generating {n_train} mixed samples (eta={eta:g}, sg={sigma_g:g}, sphi={sigma_phi_deg:g}, SNR={power_snr_db:g} dB)...",
        flush=True,
    )
    set_unified_seed(42)
    sm = Samples(params)
    X_raw = np.empty((n_train, params.N, params.T), dtype=np.complex64)
    Y_rad = np.empty((n_train, params.M), dtype=np.float64)
    for i in range(n_train):
        sm.set_doa(None)
        x_i, _, _, _ = sm.samples_creation()
        X_raw[i] = x_i.astype(np.complex64)
        Y_rad[i] = np.asarray(sm.doa, dtype=np.float64)

    X_ac = build_autocorrelation_batched(X_raw, ram.TAU_LAGS, device=device).cpu()
    Y_t = torch.from_numpy(Y_rad)
    train_ds = [(X_ac[i], Y_t[i]) for i in range(n_train)]
    del X_raw
    print(f"  [train] dataset built in {time.perf_counter() - t0:.1f}s; training 80ep proj+WSD...", flush=True)

    set_unified_seed(seed)
    model_cfg = (
        ModelGenerator()
        .set_model_type("SubspaceNet")
        .set_diff_method("root_music")
        .set_tau(ram.TAU_LAGS)
        .set_model(params)
    )
    tp = (
        TrainingParams()
        .set_batch_size(ram.BATCH_SIZE)
        .set_epochs(epochs)
        .set_model(model=model_cfg)
        .set_optimizer(optimizer="Adam", learning_rate=ram.LR, weight_decay=ram.WEIGHT_DECAY)
        .set_training_dataset(train_ds)
        .set_schedular(scheduler_type="cosine", eta_min=1e-5, hold_epochs=50)
        .set_criterion(loss_name="subspace_proj", beta=0.25)
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model, _, _ = train_model(tp, model_name=ckpt.name, checkpoint_path=ckpt.parent)
    torch.save(model.state_dict(), ckpt)
    print(f"  [train] saved -> {ckpt.name} ({time.perf_counter() - t0:.1f}s total)", flush=True)
    return ckpt


def generate_mixed_grouped_point(
    eta: float,
    sigma_g: float,
    sigma_phi_deg: float,
    power_snr_db: float,
    k_arrays: int,
    s_cal: int,
    s_test: int,
    seed: int,
) -> dict:
    params = make_mixed_params(eta, sigma_g, sigma_phi_deg, power_snr_db)
    set_unified_seed(seed)
    sm = Samples(params)
    N, M, T = params.N, params.M, params.T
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
        "params": params,
        "pos_nom": pos_nom,
        "pos_true": pos_true,
        "gain_true": gain_true,
        "X_cal": X_cal,
        "Y_cal_rad": Y_cal_rad,
        "X_test": X_test,
        "Y_test_rad": Y_test_rad,
    }


def _eval_sbac_variant(X_test: np.ndarray, gts_deg: np.ndarray, cfg: SBACConfig, device: str, batch_size: int = 500) -> dict:
    K, S, N, T = X_test.shape
    M = gts_deg.shape[-1]
    flat = X_test.reshape(K * S, N, T)
    preds = np.full((K * S, M), np.nan, dtype=np.float64)
    t0 = time.perf_counter()
    for st in range(0, K * S, batch_size):
        ed = min(st + batch_size, K * S)
        out = estimate_sbac_batch(flat[st:ed], cfg, device=device)
        for j, d in enumerate(out["doa_deg"]):
            arr = ram.as_pred_array(d)
            if arr.size >= M:
                preds[st + j] = np.sort(arr[:M])
            elif arr.size > 0:
                preds[st + j, : arr.size] = arr
    res = _score_predictions(preds.reshape(K, S, M), gts_deg, n_sources=M)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return res


def _eval_kasb_mec(X_test: np.ndarray, gts_deg: np.ndarray, sigma_g: float, sigma_phi_deg: float, device: str, batch_size: int = 500) -> dict:
    K, S, N, T = X_test.shape
    M = gts_deg.shape[-1]
    flat = X_test.reshape(K * S, N, T)
    # Matched von Mises kappa & Rician tau for ramp-gauged phase std (0.8657 * sigma_phi)
    eff_phi_rad = math.radians(max(sigma_phi_deg * math.sqrt((N - 2) / float(N)), 1.0))
    kappa = min(200.0, 1.0 / (eff_phi_rad ** 2))
    cfg = KASBMECConfig(
        n_sensors=N,
        n_sources=M,
        sign=-1,
        kappa=kappa,
        rician_tau=max(float(sigma_g), 0.03),
        w_g=2.0,
        w_phi=2.0,
        max_iter=300,
    )
    preds = np.full((K * S, M), np.nan, dtype=np.float64)
    t0 = time.perf_counter()
    for st in range(0, K * S, batch_size):
        ed = min(st + batch_size, K * S)
        out = estimate_kasb_mec_batch(flat[st:ed], cfg, device=device)
        for j, d in enumerate(out["doa_deg"]):
            arr = ram.as_pred_array(d)
            if arr.size >= M:
                preds[st + j] = np.sort(arr[:M])
            elif arr.size > 0:
                preds[st + j, : arr.size] = arr
    res = _score_predictions(preds.reshape(K, S, M), gts_deg, n_sources=M)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return res


def _run_diffmusic_suite(data: dict, s_cal: int, device: str, epochs_base: int = 160) -> dict:
    X_cal = data["X_cal"][:, :s_cal]
    Y_cal = data["Y_cal_rad"][:, :s_cal]
    X_test = data["X_test"]
    gts_deg = np.rad2deg(data["Y_test_rad"])
    ep_scale = 1 if s_cal >= 100 else 3
    ep = min(epochs_base * ep_scale, 400)
    bs = min(64, s_cal)

    out = {}
    for tag, cal_gain in [("pos", False), ("joint", True)]:
        for lm, lr in [("ul", 6e-3), ("sl_p", 1e-2)]:
            cfg = DiffMusicConfig(
                n_sensors=ram.N_SENSORS,
                n_sources=ram.M_SOURCES,
                sign=-1,
                loss_mode=lm,
                epochs=ep,
                batch_size=bs,
                lr=lr,
                lr_gain=lr * 2.0,
                calibrate_pos=True,
                calibrate_gain=cal_gain,
            )
            t0 = time.perf_counter()
            cal = calibrate_diff_music_batched(
                X_cal, cfg, y_cal_rad=(Y_cal if lm == "sl_p" else None), device=device, seed=101 if lm == "ul" else 202
            )
            cal_sec = round(time.perf_counter() - t0, 2)
            pred = predict_diff_music_batched(
                X_test,
                cal["pos_hat"],
                cfg,
                device=device,
                gain_complex=(cal["gain_hat"] if cal_gain else None),
            )
            key = f"diffmusic_{tag}_{'ul' if lm == 'ul' else 'slp'}"
            out[key] = {
                **_score_predictions(pred, gts_deg, n_sources=ram.M_SOURCES),
                "cal_sec": cal_sec,
            }
    return out


def main():
    p = argparse.ArgumentParser(description="Mode-B Mixed Gain-Phase + Position Mismatch Benchmark")
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--sigma_g", type=float, default=0.10)
    p.add_argument("--sigma_phi_deg", type=float, default=10.0)
    p.add_argument("--power_snrs", default="-5,0,10,20")
    p.add_argument("--k_arrays", type=int, default=50)
    p.add_argument("--s_cal", type=int, default=500)
    p.add_argument("--s_test", type=int, default=100)
    p.add_argument("--s_cal_grid", default="20,100,500")
    p.add_argument("--n_train", type=int, default=45000)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--out",
        default=str(ram.DATA_ROOT / "simulations" / "results" / "mixed_mismatch_eta=0p05_sg=0p1_sphi=10.json"),
    )
    args = p.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    snrs = [float(x) for x in args.power_snrs.split(",")]
    s_cal_grid = [int(x) for x in args.s_cal_grid.split(",")]

    print(
        f"[Mixed Benchmark] eta={args.eta:g} lambda, sigma_g={args.sigma_g:g}, sigma_phi={args.sigma_phi_deg:g} deg | "
        f"SNRs={snrs} | K={args.k_arrays}, S_cal={args.s_cal}, S_test={args.s_test} | dev={dev}",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    scal_rows = []

    base_dm_cfg = DiffMusicConfig(n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1)
    sbac_t2_cfg = SBACConfig(mode="gain_phase", n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1, phase_gauge="ramp", max_iter=1500)
    sbac_t3_cfg = SBACConfig(mode="location", n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1, linearize_mode="iterative", location_gauge="nodilation", max_iter=1500)

    for idx, snr_db in enumerate(snrs):
        t_pt = time.perf_counter()
        print(f"\n=== Power SNR = {snr_db:g} dB ===", flush=True)
        # 1) Train/load matched mixed SubNet proj+WSD checkpoint
        mixed_ckpt = train_or_load_mixed_subnet_ckpt(
            args.eta, args.sigma_g, args.sigma_phi_deg, snr_db,
            n_train=args.n_train, epochs=80, seed=1234, device=dev,
        )
        transfer_ckpt = _ckpt_path(args.eta, snr_db, *PROJ_CKPT_ARGS)

        # 2) Generate Mode-B grouped mixed arrays
        max_sc = max(args.s_cal, max(s_cal_grid))
        data = generate_mixed_grouped_point(
            args.eta, args.sigma_g, args.sigma_phi_deg, snr_db,
            k_arrays=args.k_arrays, s_cal=max_sc, s_test=args.s_test, seed=7000 + idx,
        )
        gts_deg = np.rad2deg(data["Y_test_rad"])
        X_cal_ac = build_autocorrelation_batched(data["X_cal"], ram.TAU_LAGS, dev)
        Y_cal_t = torch.from_numpy(data["Y_cal_rad"]).to(device=dev, dtype=torch.float64)
        X_test_ac = build_autocorrelation_batched(data["X_test"], ram.TAU_LAGS, dev)
        X_test_ac_flat_cpu = X_test_ac.reshape(args.k_arrays * args.s_test, ram.TAU_LAGS, 2 * ram.N_SENSORS, ram.N_SENSORS).cpu()

        # 3) Classic & Oracle
        classic_rm = _eval_classic_rmusic(data["X_test"], gts_deg, data["params"])
        pred_nom = predict_diff_music_batched(data["X_test"], data["pos_nom"], base_dm_cfg, device=dev)
        dm_nom = _score_predictions(pred_nom, gts_deg, ram.M_SOURCES)
        pred_phys = predict_diff_music_batched(
            data["X_test"], data["pos_true"], base_dm_cfg, device=dev, gain_complex=data["gain_true"]
        )
        dm_phys = _score_predictions(pred_phys, gts_deg, ram.M_SOURCES)

        # 4) SBL / SBAC family (0 cal)
        sbac_t2 = _eval_sbac_variant(data["X_test"], gts_deg, sbac_t2_cfg, device=dev)
        sbac_t3 = _eval_sbac_variant(data["X_test"], gts_deg, sbac_t3_cfg, device=dev)
        kasb = _eval_kasb_mec(data["X_test"], gts_deg, args.sigma_g, args.sigma_phi_deg, device=dev)

        # 5) Diff-MUSIC family (pos-only vs joint p+g, UL vs SL,P)
        dm_suite = _run_diffmusic_suite(data, args.s_cal, device=dev)

        # 6) SubNet proj+WSD: Transfer ZS, Matched Mixed ZS, Matched Mixed FT
        sn_transfer_zs = _eval_subnet_zeroshot(X_test_ac_flat_cpu, gts_deg, args.eta, snr_db, transfer_ckpt, device=dev)
        sn_mixed_zs = _eval_subnet_zeroshot(X_test_ac_flat_cpu, gts_deg, args.eta, snr_db, mixed_ckpt, device=dev)

        base_mixed_sd = torch.load(mixed_ckpt, map_location="cpu")
        ft_cfg = SubNetFinetuneConfig(
            tau=ram.TAU_LAGS, n_sources=ram.M_SOURCES, loss_mode="subspace_proj", beta=0.25,
            epochs=60, batch_size=min(128, args.s_cal), lr=5e-4, lr_min=2e-5, l2_sp=5e-4,
        )
        out_ft = finetune_subnet_batched(
            X_cal_ac[:, : args.s_cal], Y_cal_t[:, : args.s_cal], X_test_ac, base_mixed_sd, ft_cfg, device=dev, seed=7100 + idx
        )
        sn_mixed_ft = {
            **_score_predictions(out_ft["preds_deg"], gts_deg, ram.M_SOURCES),
            "ft_sec": out_ft["ft_sec"],
        }

        # 7) Scheme-1 Hybrid SubNet + Diff-MUSIC (joint p+g)
        hcfg = HybridConfig(
            tau=ram.TAU_LAGS, n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
            calibrate_pos=True, calibrate_gain=True,
            epochs=50, batch_size=min(128, max(8, int(round(args.s_cal * 0.85)))),
            lr_cnn=5e-4, lr_cnn_min=2e-5, l2_sp=5e-4, proj_beta=0.25, val_frac=0.15,
        )
        out_hyb = train_hybrid_subnet_diffmusic_batched(
            data["X_cal"][:, : args.s_cal], X_cal_ac[:, : args.s_cal], data["Y_cal_rad"][:, : args.s_cal],
            data["X_test"], X_test_ac, base_mixed_sd, hcfg, device=dev, seed=7200 + idx,
        )
        hyb_pure = {**_score_predictions(out_hyb["preds_pure_deg"], gts_deg, ram.M_SOURCES), "elapsed_sec": out_hyb["elapsed_sec"]}
        hyb_gated = {
            **_score_predictions(out_hyb["preds_gated_deg"], gts_deg, ram.M_SOURCES),
            "gate_w_mean": out_hyb["gate_w_mean"],
            "elapsed_sec": out_hyb["elapsed_sec"],
        }

        row = {
            "power_snr_db": snr_db,
            "classic_rmusic": classic_rm,
            "dM_nom": dm_nom,
            "dM_phys": dm_phys,
            "sbac_type2_gp": sbac_t2,
            "sbac_type3_loc": sbac_t3,
            "kasb_mec": kasb,
            **dm_suite,
            "subnet_transfer_zs": sn_transfer_zs,
            "subnet_mixed_zs": sn_mixed_zs,
            "subnet_mixed_ft": sn_mixed_ft,
            "hybrid_joint_pure": hyb_pure,
            "hybrid_joint_gated": hyb_gated,
            "elapsed_sec": round(time.perf_counter() - t_pt, 1),
        }
        rows.append(row)
        print(
            f"  [SNR={snr_db:4.0f} dB] rMUSIC={classic_rm['deg']:.3f} | Oracle={dm_phys['deg']:.3f} | "
            f"SBAC_II={sbac_t2['deg']:.3f} SBAC_III={sbac_t3['deg']:.3f} KASB={kasb['deg']:.3f} | "
            f"DM_pos(UL/SLP)={dm_suite['diffmusic_pos_ul']['deg']:.3f}/{dm_suite['diffmusic_pos_slp']['deg']:.3f} | "
            f"DM_jnt(UL/SLP)={dm_suite['diffmusic_joint_ul']['deg']:.3f}/{dm_suite['diffmusic_joint_slp']['deg']:.3f} | "
            f"SN_trZS={sn_transfer_zs['deg']:.3f} SN_mixZS={sn_mixed_zs['deg']:.3f} SN_mixFT={sn_mixed_ft['deg']:.3f} | "
            f"Hyb(P/G)={hyb_pure['deg']:.3f}/{hyb_gated['deg']:.3f} (w={hyb_gated['gate_w_mean']:.2f}) [{row['elapsed_sec']}s]",
            flush=True,
        )

        # S_cal sensitivity at 20 dB
        if abs(snr_db - 20.0) < 1e-6:
            for sc in s_cal_grid:
                if sc == args.s_cal:
                    s_dm = dm_suite
                    s_ft = sn_mixed_ft
                    s_hp = hyb_pure
                    s_hg = hyb_gated
                else:
                    s_dm = _run_diffmusic_suite(data, sc, device=dev)
                    ft_sc = SubNetFinetuneConfig(
                        tau=ram.TAU_LAGS, n_sources=ram.M_SOURCES, loss_mode="subspace_proj", beta=0.25,
                        epochs=60, batch_size=min(128, sc), lr=5e-4, lr_min=2e-5, l2_sp=5e-4,
                    )
                    o_ft = finetune_subnet_batched(
                        X_cal_ac[:, :sc], Y_cal_t[:, :sc], X_test_ac, base_mixed_sd, ft_sc, device=dev, seed=7300 + sc
                    )
                    s_ft = _score_predictions(o_ft["preds_deg"], gts_deg, ram.M_SOURCES)
                    h_sc = HybridConfig(
                        tau=ram.TAU_LAGS, n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
                        calibrate_pos=True, calibrate_gain=True,
                        epochs=50, batch_size=min(128, max(8, int(round(sc * 0.85)))),
                        lr_cnn=5e-4, lr_cnn_min=2e-5, l2_sp=5e-4, proj_beta=0.25, val_frac=0.15,
                    )
                    o_hyb = train_hybrid_subnet_diffmusic_batched(
                        data["X_cal"][:, :sc], X_cal_ac[:, :sc], data["Y_cal_rad"][:, :sc],
                        data["X_test"], X_test_ac, base_mixed_sd, h_sc, device=dev, seed=7400 + sc,
                    )
                    s_hp = _score_predictions(o_hyb["preds_pure_deg"], gts_deg, ram.M_SOURCES)
                    s_hg = {
                        **_score_predictions(o_hyb["preds_gated_deg"], gts_deg, ram.M_SOURCES),
                        "gate_w_mean": o_hyb["gate_w_mean"],
                    }
                scal_rows.append({
                    "s_cal": sc,
                    "dM_nom": dm_nom,
                    "dM_phys": dm_phys,
                    "subnet_mixed_zs": sn_mixed_zs,
                    "subnet_mixed_ft": s_ft,
                    "hybrid_joint_pure": s_hp,
                    "hybrid_joint_gated": s_hg,
                    **s_dm,
                })
                print(
                    f"    [S_cal={sc:3d}] DM_jnt(UL/SLP)={s_dm['diffmusic_joint_ul']['deg']:.3f}/{s_dm['diffmusic_joint_slp']['deg']:.3f} | "
                    f"DM_pos(SLP)={s_dm['diffmusic_pos_slp']['deg']:.3f} | SN_FT={s_ft['deg']:.3f} | "
                    f"Hyb(P/G)={s_hp['deg']:.3f}/{s_hg['deg']:.3f}",
                    flush=True,
                )

        payload = {
            "benchmark": "mixed_gain_phase_and_position_mismatch",
            "config": vars(args),
            "rows": rows,
            "scal_rows": scal_rows,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n[Mixed Benchmark] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
