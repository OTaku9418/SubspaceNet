"""Plot publication-quality figures for the Universal Manifold Denoiser Ablation.

Generates two clean figures + companion markdown tables under
``data/simulations/figures/``:
  1. ``manifold_denoiser_pos_ablation.png``:
     2-panel comparison on Position-Only Mode-B testbed (6 operating points):
       (a) Supervised Diff-MUSIC (L_SL,P): Old Frozen SubNet vs Raw Diff-MUSIC vs
           3 Frozen Universal Denoisers (orig_cnn -> res_chan_cnn -> res_chan_shrink)
           vs 50-ep Per-Array FT Hybrid-Gated & Physical Oracle.
       (b) Unsupervised Diff-MUSIC (L_UL+nodil, 0 labels, 0 CNN FT): Old Frozen SubNet
           vs Raw Diff-MUSIC vs Frozen Universal Denoisers.
  2. ``manifold_denoiser_mixed_ablation.png``:
     2-panel comparison on Mixed Gain-Phase + Position testbed (exact same single
     frozen checkpoint, zero retraining):
       (a) SNR sweep ({-5, 0, 10, 20} dB) on log-y axis with pure-decimal ticks.
       (b) Learned shrinkage gate alpha_theta across SNRs & regimes + 20 dB S_cal=20
           comparison showing zero-FT res_chan_shrink beats FT-HybGate at S_cal=20.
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


def _apply_clean_log_y(ax, ticks: list[float], ylim: tuple[float, float]) -> None:
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dec))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)


def plot_pos_ablation(data: dict, fig_dir: Path) -> Path:
    rows = data["pos_rows"]
    labels = [
        "eta=0.05\n-5 dB\n(S=500)",
        "eta=0.05\n0 dB\n(S=500)",
        "eta=0.05\n20 dB\n(S=500)",
        "eta=0.05\n20 dB\n(S=20)",
        "eta=0.10\n20 dB\n(S=500)",
        "eta=0.10\n20 dB\n(S=20)",
    ]
    x = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=220)
    fig.subplots_adjust(top=0.84, bottom=0.29, left=0.06, right=0.98, wspace=0.20)

    # Panel A: Supervised L_SL,P
    series_slp = [
        ("Old SubNet Frz (R-MUSIC)", [r["refs"]["hybrid_frozen_slp"]["deg"] for r in rows], "#9E9E9E", "x", "--"),
        ("Diff-MUSIC L_SL,P (raw)", [r["refs"]["diffmusic_slp"]["deg"] for r in rows], "#2B6CB0", "o", "-"),
        ("OrigCNN Den (0 FT)", [r["arms"]["orig_cnn"]["rawcal_slp"]["deg"] for r in rows], "#DD6B20", "s", "-."),
        ("ResChanCNN Den (0 FT)", [r["arms"]["res_chan_cnn"]["rawcal_slp"]["deg"] for r in rows], "#805AD5", "^", "-"),
        ("ResChan-Shrink (0 FT)", [r["arms"]["res_chan_shrink"]["rawcal_slp"]["deg"] for r in rows], "#C53030", "D", "-"),
        ("FT Hybrid-Gated (50ep FT)", [r["refs"]["hybrid_gated"]["deg"] for r in rows], "#2F855A", "v", ":"),
        ("Oracle dM (phys.)", [r["refs"]["dM_phys"]["deg"] for r in rows], "#1A202C", "", "--"),
    ]
    for name, vals, col, mk, ls in series_slp:
        lw = 2.4 if "Shrink" in name else (2.0 if "FT Hybrid" in name or "Oracle" in name else 1.7)
        ms = 6.5 if "Shrink" in name else 5.5
        ax1.plot(
            x, vals, label=name, color=col, marker=(mk if mk else None),
            linestyle=ls, linewidth=lw, markersize=ms, zorder=(6 if "Shrink" in name else 4),
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("DOA RMSPE Mean (deg)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Supervised Calibration (L_SL,P): Zero-FT Universal Denoisers vs Per-Array FT", fontsize=10.5, fontweight="bold", pad=10)
    _apply_clean_log_y(ax1, [0.1, 0.2, 0.5, 1.0, 2.0, 4.0], (0.085, 4.8))
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        fontsize=8.1,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    # Panel B: Unsupervised L_UL+nodil (0 labels, 0 CNN FT)
    series_ul = [
        ("Old SubNet Frz (R-MUSIC)", [r["refs"]["hybrid_frozen_ul"]["deg"] for r in rows], "#9E9E9E", "x", "--"),
        ("Diff-MUSIC L_UL (raw)", [r["refs"]["diffmusic_ul"]["deg"] for r in rows], "#2B6CB0", "o", "-"),
        ("OrigCNN Den (0 labels, 0 FT)", [r["arms"]["orig_cnn"]["rawcal_ul"]["deg"] for r in rows], "#DD6B20", "s", "-."),
        ("ResChanCNN Den (0 labels, 0 FT)", [r["arms"]["res_chan_cnn"]["rawcal_ul"]["deg"] for r in rows], "#805AD5", "^", "-"),
        ("ResChan-Shrink (0 labels, 0 FT)", [r["arms"]["res_chan_shrink"]["rawcal_ul"]["deg"] for r in rows], "#C53030", "D", "-"),
    ]
    for name, vals, col, mk, ls in series_ul:
        lw = 2.4 if "Shrink" in name else 1.8
        ax2.plot(
            x, vals, label=name, color=col, marker=mk,
            linestyle=ls, linewidth=lw, markersize=6.0, zorder=(6 if "Shrink" in name else 4),
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("DOA RMSPE Mean (deg)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Unsupervised Self-Cal (L_UL+nodil): Zero Labels + Zero CNN FT", fontsize=10.5, fontweight="bold", pad=10)
    _apply_clean_log_y(ax2, [0.8, 1.0, 1.5, 2.0, 3.0, 4.0], (0.75, 4.4))
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        fontsize=8.1,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    fig.suptitle(
        "Universal Frozen Manifold-Preserving Denoiser Ablation — Position Mismatch (K=50 x S_test=100, N=8, M=2, T=100)",
        fontsize=12.0, fontweight="bold", y=0.94,
    )
    out_png = fig_dir / "manifold_denoiser_pos_ablation.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_mixed_ablation(data: dict, fig_dir: Path) -> Path:
    mrows = [r for r in data["mixed_rows"] if int(r["s_cal"]) == 500]
    scal20 = next(r for r in data["mixed_rows"] if int(r["s_cal"]) == 20)
    snrs = np.array([float(r["snr"]) for r in mrows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.06, right=0.98, wspace=0.24)

    # Panel A: Mixed Mismatch SNR sweep (L_SL,P & L_UL)
    curves = [
        ("KASB-MEC (0 cal, GP)", [r["refs"]["kasb_mec"]["deg"] for r in mrows], "#A0AEC0", "P", ":"),
        ("Diff-MUSIC Joint L_UL (raw)", [r["refs"]["diffmusic_ul"]["deg"] for r in mrows], "#63B3ED", "o", "--"),
        ("ResChan-Shrink + L_UL (0 lab, 0 FT)", [r["arms"]["res_chan_shrink"]["rawcal_ul"]["deg"] for r in mrows], "#3182CE", "s", "-"),
        ("Diff-MUSIC Joint L_SL,P (raw)", [r["refs"]["diffmusic_slp"]["deg"] for r in mrows], "#2B6CB0", "o", "-."),
        ("OrigCNN Den + L_SL,P (0 FT)", [r["arms"]["orig_cnn"]["rawcal_slp"]["deg"] for r in mrows], "#DD6B20", "s", "-."),
        ("ResChanCNN Den + L_SL,P (0 FT)", [r["arms"]["res_chan_cnn"]["rawcal_slp"]["deg"] for r in mrows], "#805AD5", "^", "-"),
        ("ResChan-Shrink + L_SL,P (0 FT)", [r["arms"]["res_chan_shrink"]["rawcal_slp"]["deg"] for r in mrows], "#C53030", "D", "-"),
        ("FT Hybrid-Gated (50ep FT)", [r["refs"]["hybrid_gated"]["deg"] for r in mrows], "#2F855A", "v", ":"),
        ("Oracle dM (phys.)", [r["refs"]["dM_phys"]["deg"] for r in mrows], "#1A202C", "", "--"),
    ]
    for name, vals, col, mk, ls in curves:
        lw = 2.5 if "Shrink + L_SL" in name else (2.0 if "FT Hybrid" in name or "Oracle" in name else 1.7)
        ax1.plot(
            snrs, vals, label=name, color=col, marker=(mk if mk else None),
            linestyle=ls, linewidth=lw, markersize=6.0, zorder=(6 if "Shrink + L_SL" in name else 4),
        )
    ax1.set_xticks(snrs)
    ax1.set_xticklabels([f"{int(s)} dB" for s in snrs], fontsize=9.5)
    ax1.set_xlabel("Power SNR (dB)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("DOA RMSPE Mean (deg)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Mixed GP + Pos (eta=0.05, sg=0.10, sphi=10 deg, S_cal=500)", fontsize=10.5, fontweight="bold", pad=10)
    _apply_clean_log_y(ax1, [0.1, 0.2, 0.5, 1.0, 2.0, 4.0], (0.085, 4.2))
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.93, ncol=2)

    # Panel B: Bar comparison at 20 dB S_cal=20 (Mixed) + learned alpha_theta inset annotation
    bar_labels = [
        "SubNet\nMixed FT\n(50ep)",
        "OrigCNN\nDen\n(0 FT)",
        "FT Hyb-\nGated\n(50ep)",
        "ResChan\nCNN\n(0 FT)",
        "DM Joint\nL_SL,P\n(raw)",
        "ResChan\nShrink\n(0 FT)",
        "Oracle\ndM\n(phys.)",
    ]
    bar_vals = [
        scal20["refs"]["subnet_mixed_ft"]["deg"],
        scal20["arms"]["orig_cnn"]["rawcal_slp"]["deg"],
        scal20["refs"]["hybrid_gated"]["deg"],
        scal20["arms"]["res_chan_cnn"]["rawcal_slp"]["deg"],
        scal20["refs"]["diffmusic_slp"]["deg"],
        scal20["arms"]["res_chan_shrink"]["full_slp"]["deg"],
        scal20["refs"]["dM_phys"]["deg"],
    ]
    bar_cols = ["#718096", "#DD6B20", "#2F855A", "#805AD5", "#2B6CB0", "#C53030", "#1A202C"]
    bx = np.arange(len(bar_labels))
    bars = ax2.bar(bx, bar_vals, color=bar_cols, width=0.62, edgecolor="white", linewidth=0.8, zorder=3)
    for b, v in zip(bars, bar_vals):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v * 1.08,
            f"{v:.3f}",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )
    ax2.set_xticks(bx)
    ax2.set_xticklabels(bar_labels, fontsize=8.0)
    ax2.set_ylabel("DOA RMSPE Mean (deg)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Low-Budget Calibration (Mixed, 20 dB, S_cal=20)", fontsize=10.5, fontweight="bold", pad=10)
    _apply_clean_log_y(ax2, [0.1, 0.2, 0.5, 1.0, 2.0], (0.08, 2.3))

    # Compact text box reporting learned adaptive shrinkage gate alpha across SNRs
    alphas = [r["arms"]["res_chan_shrink"]["full_slp"]["alpha_test"] for r in mrows]
    box_txt = (
        "Learned Gate alpha_theta (Mixed):\n"
        f"  -5 dB: {alphas[0]:.2f}   |   0 dB: {alphas[1]:.2f}\n"
        f"  10 dB: {alphas[2]:.2f}   |  20 dB: {alphas[3]:.2f}"
    )
    ax2.text(
        0.97, 0.96, box_txt, transform=ax2.transAxes,
        ha="right", va="top", fontsize=8.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF5F5", edgecolor="#C53030", alpha=0.95),
    )

    fig.suptitle(
        "Same Single Frozen Checkpoint Evaluated Zero-Shot on Simultaneous Mixed Gain-Phase + Position Mismatch",
        fontsize=12.0, fontweight="bold", y=0.94,
    )
    out_png = fig_dir / "manifold_denoiser_mixed_ablation.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def write_markdown_summary(data: dict, fig_dir: Path) -> Path:
    lines = [
        "# Universal Manifold-Preserving Denoiser Ablation Summary",
        "",
        f"- **Training**: single universal checkpoint per arm on `n_train={data['train_config']['n_train']}`, "
        f"`epochs={data['train_config']['epochs']}`, `SNR in [-8, +22] dB`, randomized ideal/pos/GP/mixed.",
        "- **Deployment**: 100% frozen front-end (**zero per-array CNN fine-tuning**, zero per-SNR/per-mismatch retraining).",
        "",
        "## Validation Summary (4,000 Held-Out Domain-Randomized Samples)",
        "",
        "| Arm | Params | Best Val Loss | Val `L_proj` (Raw `R_x` = 0.0128) | Val `L_rel` | Val `L_sl` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in data["train_config"]["arms"]:
        m = data["train_meta"][arm]
        t = data["train_history_tail"][arm]
        lines.append(
            f"| `{arm}` | {m['n_params']:,} | {m['best_val_loss']:.5f} | {t['val_l_proj']:.4f} | {t['val_l_rel']:.3f} | {t['val_l_sl']:.4f} |"
        )

    lines += [
        "",
        "## Testbed 1: Position-Only Mode-B (`K=50 x S_test=100`, RMSPE Mean in deg)",
        "",
        "| Point | Oracle | DM L_SL,P | OldFrz L_SL,P | OrigCNN (0 FT) | ResChanCNN (0 FT) | ResChan-Shrink (0 FT) | FT Hyb-Gated (50ep) | DM L_UL (raw) | ResChan-Shrink + L_UL |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["pos_rows"]:
        lines.append(
            f"| {r['label']} | {r['refs']['dM_phys']['deg']:.3f} | {r['refs']['diffmusic_slp']['deg']:.3f} | "
            f"{r['refs']['hybrid_frozen_slp']['deg']:.3f} | {r['arms']['orig_cnn']['rawcal_slp']['deg']:.3f} | "
            f"{r['arms']['res_chan_cnn']['rawcal_slp']['deg']:.3f} | **{r['arms']['res_chan_shrink']['rawcal_slp']['deg']:.3f}** | "
            f"{r['refs']['hybrid_gated']['deg']:.3f} | {r['refs']['diffmusic_ul']['deg']:.3f} | "
            f"**{r['arms']['res_chan_shrink']['rawcal_ul']['deg']:.3f}** |"
        )

    lines += [
        "",
        "## Testbed 2: Mixed GP + Position (`eta=0.05, sg=0.10, sphi=10 deg`, RMSPE Mean in deg)",
        "",
        "| Point | Oracle | DM Joint L_SL,P | OrigCNN (0 FT) | ResChanCNN (0 FT) | ResChan-Shrink (0 FT) | FT Hyb-Gated (50ep) | DM Joint L_UL | ResChan-Shrink + L_UL | Gate `alpha` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["mixed_rows"]:
        a_val = r["arms"]["res_chan_shrink"]["full_slp"]["alpha_test"]
        lines.append(
            f"| {r['label']} | {r['refs']['dM_phys']['deg']:.3f} | {r['refs']['diffmusic_slp']['deg']:.3f} | "
            f"{r['arms']['orig_cnn']['rawcal_slp']['deg']:.3f} | {r['arms']['res_chan_cnn']['rawcal_slp']['deg']:.3f} | "
            f"**{r['arms']['res_chan_shrink']['rawcal_slp']['deg']:.3f}** | {r['refs']['hybrid_gated']['deg']:.3f} | "
            f"{r['refs']['diffmusic_ul']['deg']:.3f} | **{r['arms']['res_chan_shrink']['rawcal_ul']['deg']:.3f}** | {a_val:.2f} |"
        )

    out_md = fig_dir / "manifold_denoiser_ablation.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main():
    res_path = ram.DATA_ROOT / "simulations" / "results" / "manifold_denoiser_ablation.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    fig_dir = ram.DATA_ROOT / "simulations" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_pos_ablation(data, fig_dir)
    p2 = plot_mixed_ablation(data, fig_dir)
    md = write_markdown_summary(data, fig_dir)
    print(f"[Saved] {p1}")
    print(f"[Saved] {p2}")
    print(f"[Saved] {md}")


if __name__ == "__main__":
    main()
