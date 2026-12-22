"""Publication-quality figures & markdown report for the Low-T & Coherent Stress Benchmark.

Generates 3 clean figures + comprehensive markdown summary under
``data/simulations/figures/``:
  1. ``stress_lowt_comparison.png``     : Low-snapshot (T=10, 20) Pos-Only & Mixed GP+Pos
  2. ``stress_coherent_comparison.png`` : Coherent sources (T=100) Pos-Only & Mixed GP+Pos
  3. ``stress_v2_t100_and_gate.png``    : T=100 no-forgetting check (V2 vs V1) + learned gate alpha
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import reproduce_array_mismatch as ram  # noqa: E402


def _fmt_dec(y: float, _pos=None) -> str:
    if y <= 0:
        return ""
    if y >= 10:
        return f"{y:.0f}"
    if y >= 1:
        return f"{y:.1f}" if abs(y - round(y)) > 1e-6 else f"{y:.0f}"
    if y >= 0.1:
        return f"{y:.2f}".rstrip("0").rstrip(".")
    return f"{y:.3f}".rstrip("0").rstrip(".")


def _apply_log_y(ax, ticks: list[float], ylim: tuple[float, float]) -> None:
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dec))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)


def plot_lowt_comparison(data: dict, fig_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=220)
    fig.subplots_adjust(top=0.83, bottom=0.28, left=0.06, right=0.98, wspace=0.18)

    configs = [
        (ax1, data["slice_a_lowt_pos"], "(a) Low-Snapshot Position-Only (eta=0.05)", "SBAC III (iter+nodil)"),
        (ax2, data["slice_b_lowt_mixed"], "(b) Low-Snapshot Mixed GP+Pos (eta=0.05, sg=0.10, sphi=10 deg)", "KASB-MEC (GP)"),
    ]

    for ax, rows, title, sbl_label in configs:
        x = np.arange(len(rows))
        xlabels = [f"T={r['T']}\n{int(r['snr'])} dB" for r in rows]

        series = [
            (sbl_label, [r["results"]["sbl_baseline"]["deg"] for r in rows], "#A0AEC0", "P", ":"),
            ("Oracle dM (phys.)", [r["results"]["dM_phys"]["deg"] for r in rows], "#1A202C", "", "--"),
            ("Diff-MUSIC L_SL,P (raw)", [r["results"]["diffmusic_slp"]["deg"] for r in rows], "#2B6CB0", "o", "-."),
            ("SubNet proj+WSD (60ep FT)", [r["results"]["subnet_ft"]["deg"] for r in rows], "#D69E2E", "s", "--"),
            ("FT Hybrid-Gated (50ep FT)", [r["results"]["ft_hybrid_gated"]["deg"] for r in rows], "#2F855A", "v", ":"),
            ("V1 Shrink (OOD, T=100 only)", [r["results"]["v1_shrink_ood"]["deg"] for r in rows], "#B7791F", "x", ":"),
            ("V2 OrigCNN (0 FT)", [r["results"]["v2_arms"]["orig_cnn"]["rawcal_slp"]["deg"] for r in rows], "#DD6B20", "s", "-."),
            ("V2 ResChanCNN (0 FT)", [r["results"]["v2_arms"]["res_chan_cnn"]["rawcal_slp"]["deg"] for r in rows], "#805AD5", "^", "-"),
            ("V2 ResChan-Shrink (0 FT, L_SL,P)", [r["results"]["v2_arms"]["res_chan_shrink"]["rawcal_slp"]["deg"] for r in rows], "#C53030", "D", "-"),
            ("V2 ResChan-Shrink (0 lab, L_UL)", [r["results"]["v2_arms"]["res_chan_shrink"]["rawcal_ul"]["deg"] for r in rows], "#3182CE", "*", "-"),
        ]
        for name, vals, col, mk, ls in series:
            lw = 2.5 if "Shrink (0 FT" in name else (2.1 if "L_UL" in name or "Oracle" in name else 1.65)
            ms = 7.0 if "L_UL" in name else (6.2 if "Shrink" in name else 5.2)
            ax.plot(
                x, vals, label=name, color=col, marker=(mk if mk else None),
                linestyle=ls, linewidth=lw, markersize=ms, zorder=(7 if "Shrink (0 FT" in name else 4),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("DOA RMSPE Mean (deg)", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        _apply_log_y(ax, [0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0], (0.15, 5.4))

    handles, labels = ax1.get_legend_handles_labels()
    labels[0] = "SBL / SBAC (0 cal: SBAC III / KASB-MEC)"
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02),
        ncol=5, fontsize=8.3, frameon=True, framealpha=0.96,
    )
    fig.suptitle(
        "Low-Snapshot Stress Comparison (T=10 & T=20, Non-Coherent, K=50 x S_test=100, S_cal=500)",
        fontsize=12.0, fontweight="bold", y=0.94,
    )
    out_png = fig_dir / "stress_lowt_comparison.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_coherent_comparison(data: dict, fig_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=220)
    fig.subplots_adjust(top=0.83, bottom=0.28, left=0.06, right=0.98, wspace=0.18)

    configs = [
        (ax1, data["slice_c_coherent_pos"], "(a) Coherent Sources — Position-Only (eta=0.05, T=100)", "SBAC III (iter+nodil)"),
        (ax2, data["slice_c_coherent_mixed"], "(b) Coherent Sources — Mixed GP+Pos (eta=0.05, sg=0.10, sphi=10 deg)", "KASB-MEC (GP)"),
    ]

    for ax, rows, title, sbl_label in configs:
        snrs = np.array([float(r["snr"]) for r in rows])

        series = [
            ("Diff-MUSIC L_UL (raw, collapses)", [r["results"]["diffmusic_ul"]["deg"] for r in rows], "#A0AEC0", "x", ":"),
            ("Oracle dM (phys., raw rank-1)", [r["results"]["dM_phys"]["deg"] for r in rows], "#1A202C", "", "--"),
            ("Diff-MUSIC L_SL,P (raw rank-1)", [r["results"]["diffmusic_slp"]["deg"] for r in rows], "#2B6CB0", "o", "-."),
            (sbl_label, [r["results"]["sbl_baseline"]["deg"] for r in rows], "#718096", "P", "--"),
            ("SubNet proj+WSD (60ep Coh FT)", [r["results"]["subnet_ft"]["deg"] for r in rows], "#2F855A", "v", "--"),
            ("V2 OrigCNN (0 FT, All-Coh L_SL,P)", [r["results"]["v2_arms"]["orig_cnn"]["full_slp"]["deg"] for r in rows], "#DD6B20", "s", "-."),
            ("V2 ResChanCNN (0 FT, All-Coh L_SL,P)", [r["results"]["v2_arms"]["res_chan_cnn"]["full_slp"]["deg"] for r in rows], "#805AD5", "^", "-"),
            ("V2 ResChan-Shrink (0 FT, All-Coh L_SL,P)", [r["results"]["v2_arms"]["res_chan_shrink"]["full_slp"]["deg"] for r in rows], "#C53030", "D", "-"),
            ("V2 ResChan-Shrink (0 FT, Phys-Cal)", [r["results"]["v2_arms"]["res_chan_shrink"]["physcal"]["deg"] for r in rows], "#9B2C2C", "o", ":"),
            ("V2 ResChan-Shrink (0 lab, All-Coh L_UL)", [r["results"]["v2_arms"]["res_chan_shrink"]["full_ul"]["deg"] for r in rows], "#3182CE", "*", "-"),
        ]
        for name, vals, col, mk, ls in series:
            lw = 2.5 if "All-Coh L_SL,P" in name and "Shrink" in name else (2.1 if "L_UL" in name or "SubNet" in name else 1.65)
            ms = 7.2 if "L_UL" in name else (6.2 if "Shrink" in name else 5.2)
            ax.plot(
                snrs, vals, label=name, color=col, marker=(mk if mk else None),
                linestyle=ls, linewidth=lw, markersize=ms, zorder=(7 if "Shrink" in name else 4),
            )
        ax.set_xticks(snrs)
        ax.set_xticklabels([f"{int(s)} dB" for s in snrs], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Power SNR (dB)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("DOA RMSPE Mean (deg)", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        _apply_log_y(ax, [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0], (0.5, 38.0))

    handles, labels = ax1.get_legend_handles_labels()
    labels[3] = "SBL / SBAC (0 cal: SBAC III / KASB-MEC)"
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02),
        ncol=5, fontsize=8.1, frameon=True, framealpha=0.96,
    )
    fig.suptitle(
        "Coherent-Source Stress Comparison (T=100, K=50 x S_test=100): Classic Subspace Collapse vs V2 Rank Restoration",
        fontsize=12.0, fontweight="bold", y=0.94,
    )
    out_png = fig_dir / "stress_coherent_comparison.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_t100_and_gate(data: dict, fig_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(top=0.82, bottom=0.22, left=0.06, right=0.98, wspace=0.22)

    # Panel A: T=100 No-Forgetting Regression (V1 vs V2 vs Oracle)
    reg = data["slice_d_t100_regression"]
    x = np.arange(len(reg))
    xlabels = [
        "Pos\n-5 dB", "Pos\n0 dB", "Pos\n20 dB",
        "Mix\n-5 dB", "Mix\n0 dB", "Mix\n10 dB", "Mix\n20 dB",
    ]
    w = 0.25
    v_ora = [r["oracle_deg"] for r in reg]
    v_v1 = [r["v1_shrink_deg"] for r in reg]
    v_v2 = [r["v2_arms"]["res_chan_shrink"]["deg"] for r in reg]

    ax1.bar(x - w, v_ora, width=w, color="#4A5568", label="Oracle dM (phys.)", zorder=3)
    ax1.bar(x, v_v1, width=w, color="#DD6B20", label="V1 ResChan-Shrink (T=100 non-coh only)", zorder=3)
    ax1.bar(x + w, v_v2, width=w, color="#C53030", label="V2 ResChan-Shrink (Multi-T + Coherent)", zorder=3)
    for xi, a, b in zip(x, v_v1, v_v2):
        ax1.text(xi + w, b * 1.06, f"{b:.2f}" if b >= 0.3 else f"{b:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9B2C2C")

    ax1.axvline(2.5, color="#CBD5E0", linestyle="--", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("DOA RMSPE Mean (deg)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Standard T=100 Non-Coherent Regression Check (Zero Forgetting)", fontsize=10.5, fontweight="bold", pad=10)
    _apply_log_y(ax1, [0.1, 0.2, 0.5, 1.0, 2.0, 3.0], (0.08, 3.4))
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.95)

    # Panel B: Learned Eigenvalue-Aware Shrinkage Gate alpha_theta across ALL Regimes
    gate_items = [
        ("Pos T=100\n20 dB NC", next(r for r in reg if "Pos eta=0.05, 20" in r["label"])["v2_arms"]["res_chan_shrink"]["alpha_test"], "#2B6CB0"),
        ("Mix T=100\n20 dB NC", next(r for r in reg if "Mixed, 20" in r["label"])["v2_arms"]["res_chan_shrink"]["alpha_test"], "#2B6CB0"),
        ("Pos T=20\n20 dB NC", next(r for r in data["slice_a_lowt_pos"] if r["label"] == "Pos T=20, 20 dB")["results"]["v2_arms"]["res_chan_shrink"]["full_slp"]["alpha_test"], "#319795"),
        ("Pos T=10\n20 dB NC", next(r for r in data["slice_a_lowt_pos"] if r["label"] == "Pos T=10, 20 dB")["results"]["v2_arms"]["res_chan_shrink"]["full_slp"]["alpha_test"], "#319795"),
        ("Mix T=100\n10 dB NC", next(r for r in reg if "Mixed, 10" in r["label"])["v2_arms"]["res_chan_shrink"]["alpha_test"], "#D69E2E"),
        ("Pos T=100\n-5 dB NC", next(r for r in reg if "Pos eta=0.05, -5" in r["label"])["v2_arms"]["res_chan_shrink"]["alpha_test"], "#DD6B20"),
        ("Pos T=10\n0 dB NC", next(r for r in data["slice_a_lowt_pos"] if r["label"] == "Pos T=10, 0 dB")["results"]["v2_arms"]["res_chan_shrink"]["full_slp"]["alpha_test"], "#DD6B20"),
        ("Coh Pos\n20 dB", next(r for r in data["slice_c_coherent_pos"] if r["label"] == "Coh Pos, 20 dB")["results"]["v2_arms"]["res_chan_shrink"]["full_slp"]["alpha_test"], "#C53030"),
        ("Coh Mix\n20 dB", next(r for r in data["slice_c_coherent_mixed"] if r["label"] == "Coh Mixed, 20 dB")["results"]["v2_arms"]["res_chan_shrink"]["full_slp"]["alpha_test"], "#C53030"),
    ]
    gx = np.arange(len(gate_items))
    g_labs = [g[0] for g in gate_items]
    g_vals = [g[1] for g in gate_items]
    g_cols = [g[2] for g in gate_items]

    bars = ax2.bar(gx, g_vals, color=g_cols, width=0.64, edgecolor="white", linewidth=0.8, zorder=3)
    for b, v in zip(bars, g_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(gx)
    ax2.set_xticklabels(g_labs, fontsize=7.6, rotation=22, ha="right")
    ax2.set_ylim(0.0, 1.14)
    ax2.set_ylabel("Learned Gate alpha_theta", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Automatic Regime Detection by Eigenvalue-Aware Gate alpha_theta", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)

    fig.suptitle(
        "V2 Multi-Regime Universal Denoiser: Positive Transfer at T=100 & Automatic SNR / Snapshot / Coherence Gating",
        fontsize=12.0, fontweight="bold", y=0.94,
    )
    out_png = fig_dir / "stress_v2_t100_and_gate.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def write_markdown_report(data: dict, fig_dir: Path) -> Path:
    lines = [
        "# Comprehensive Multi-Regime Stress Benchmark (Low-Snapshot T=10/20 & Coherent Sources)",
        "",
        "Single frozen V2 checkpoint (`n_train=90,000`, `T in {10, 20, 40, 100}`, non-coh + partial + coherent, `SNR [-8, 22] dB`, zero per-array CNN fine-tuning) evaluated across 21 Mode-B points (`K=50 x S_test=100 = 5,000 MC/pt`).",
        "",
        "## Slice A & B: Low-Snapshot Stress (`T=10, 20`, Non-Coherent, RMSPE Mean in deg)",
        "",
        "| Point | Oracle | SBL/SBAC | DM L_SL,P | SubNet-FT (60ep) | FT Hyb-Gate (50ep) | V1 OOD | V2 OrigCNN (0 FT) | V2 ResChanCNN (0 FT) | **V2 Shrink (0 FT, L_SL,P)** | DM L_UL | **V2 Shrink (0 lab, L_UL)** |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sname in ("slice_a_lowt_pos", "slice_b_lowt_mixed"):
        for r in data[sname]:
            res = r["results"]
            v2 = res["v2_arms"]
            lines.append(
                f"| {r['label']} | {res['dM_phys']['deg']:.3f} | {res['sbl_baseline']['deg']:.3f} | "
                f"{res['diffmusic_slp']['deg']:.3f} | {res['subnet_ft']['deg']:.3f} | {res['ft_hybrid_gated']['deg']:.3f} | "
                f"{res['v1_shrink_ood']['deg']:.3f} | {v2['orig_cnn']['rawcal_slp']['deg']:.3f} | "
                f"{v2['res_chan_cnn']['rawcal_slp']['deg']:.3f} | **{v2['res_chan_shrink']['rawcal_slp']['deg']:.3f}** | "
                f"{res['diffmusic_ul']['deg']:.3f} | **{v2['res_chan_shrink']['rawcal_ul']['deg']:.3f}** |"
            )

    lines += [
        "",
        "## Slice C: Coherent Sources (`T=100`, RMSPE Mean in deg)",
        "",
        "| Point | Oracle (raw) | SBL/SBAC | DM L_SL,P (raw) | SubNet-FT (60ep) | V1 OOD | V2 OrigCNN (All-Coh) | V2 ResChanCNN (All-Coh) | **V2 Shrink (All-Coh L_SL,P)** | **V2 Shrink (Phys-Cal)** | DM L_UL (raw) | **V2 Shrink (0 lab, L_UL)** |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sname in ("slice_c_coherent_pos", "slice_c_coherent_mixed"):
        for r in data[sname]:
            res = r["results"]
            v2 = res["v2_arms"]
            lines.append(
                f"| {r['label']} | {res['dM_phys']['deg']:.3f} | {res['sbl_baseline']['deg']:.3f} | "
                f"{res['diffmusic_slp']['deg']:.3f} | {res['subnet_ft']['deg']:.3f} | {res['v1_shrink_ood']['deg']:.3f} | "
                f"{v2['orig_cnn']['full_slp']['deg']:.3f} | {v2['res_chan_cnn']['full_slp']['deg']:.3f} | "
                f"**{v2['res_chan_shrink']['full_slp']['deg']:.3f}** | **{v2['res_chan_shrink']['physcal']['deg']:.3f}** | "
                f"{res['diffmusic_ul']['deg']:.3f} | **{v2['res_chan_shrink']['full_ul']['deg']:.3f}** |"
            )

    lines += [
        "",
        "## Slice D: Standard `T=100` Non-Coherent Regression Check (V2 vs V1)",
        "",
        "| Point | Oracle | V1 Shrink (0 FT) | **V2 Shrink (0 FT)** | Delta (V2 - V1) | Gate `alpha` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["slice_d_t100_regression"]:
        v1 = r["v1_shrink_deg"]
        v2 = r["v2_arms"]["res_chan_shrink"]["deg"]
        a = r["v2_arms"]["res_chan_shrink"]["alpha_test"]
        lines.append(
            f"| {r['label']} | {r['oracle_deg']:.3f} | {v1:.3f} | **{v2:.3f}** | {v2 - v1:+.3f} | {a:.2f} |"
        )

    out_md = fig_dir / "stress_lowt_coherent_benchmark.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main():
    res_path = ram.DATA_ROOT / "simulations" / "results" / "stress_lowt_coherent_benchmark.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    fig_dir = ram.DATA_ROOT / "simulations" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_lowt_comparison(data, fig_dir)
    p2 = plot_coherent_comparison(data, fig_dir)
    p3 = plot_t100_and_gate(data, fig_dir)
    md = write_markdown_report(data, fig_dir)
    print(f"[Saved] {p1}")
    print(f"[Saved] {p2}")
    print(f"[Saved] {p3}")
    print(f"[Saved] {md}")


if __name__ == "__main__":
    main()
