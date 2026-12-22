"""Generate publication-ready plots & Markdown summaries for:
  1. Scheme-1 Hybrid SubspaceNet + Diff-MUSIC Minimal PoC
  2. Mixed Gain-Phase + Sensor Position Mismatch Benchmark (SBL/SBAC vs SubNet vs Diff-MUSIC vs Hybrid)

All matplotlib labels are in English and use clean plain-decimal ticks (no scientific notation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "data" / "simulations" / "figures"

RCP = {
    "font.size": 10.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 160,
}


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _apply_clean_log_yaxis(ax, y_min: float, y_max: float) -> None:
    ax.set_yscale("log")
    lo = max(y_min * 0.78, 1e-3)
    hi = y_max * 1.25
    ax.set_ylim(lo, hi)
    ratio = hi / lo
    mults = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0) if ratio <= 12.0 else (1.0, 2.0, 5.0)
    cand = []
    for exp in range(-3, 4):
        base = 10.0 ** exp
        for m in mults:
            v = round(m * base, 10)
            if lo * 0.999 <= v <= hi * 1.001:
                cand.append(v)
    cand = sorted(set(cand))
    if len(cand) >= 3:
        ax.yaxis.set_major_locator(FixedLocator(cand))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.yaxis.set_major_locator(LogLocator(base=10.0))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.35)
    ax.grid(True, which="minor", axis="y", alpha=0.14, linestyle=":")


def plot_poc(json_path: str | Path, out_prefix: Path):
    pl = _load(json_path)
    rows = pl["rows"]
    labels = [
        f"eta={r['eta']:g}\n{r['snr']:g} dB\n(S={r['s_cal']})"
        for r in rows
    ]
    x = np.arange(len(rows))

    series = [
        ("dM (phys., oracle)", lambda r, k: r["refs"]["dM_phys"][k], "#222222"),
        ("Diff-MUSIC (L_UL+nodil)", lambda r, k: r["refs"]["diffmusic_ul"][k], "#d62728"),
        ("Diff-MUSIC (L_SL,P)", lambda r, k: r["refs"]["diffmusic_slp"][k], "#9467bd"),
        ("SubNet proj+WSD (ZS)", lambda r, k: r["refs"]["subnet_proj_zs"][k], "#6baed6"),
        ("SubNet proj+WSD (FT)", lambda r, k: r["refs"]["subnet_proj_ft"][k], "#1f77b4"),
        ("Hybrid-Pure (Alg2+proj)", lambda r, k: r["hybrid_pure"][k], "#2ca02c"),
        ("Hybrid-Gated (Scheme 1)", lambda r, k: r["hybrid_gated"][k], "#003f5c"),
    ]
    n_s = len(series)
    width = 0.115

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.4))
        for ax, mk, title, logy in [
            (axes[0], "deg", "RMSPE Mean [deg] (Lower is Better)", True),
            (axes[1], "p99", "99th Percentile Tail Error [deg] (Lower is Better)", True),
        ]:
            all_y = []
            for i, (name, fn, col) in enumerate(series):
                vals = np.asarray([float(fn(r, mk)) for r in rows], dtype=float)
                all_y.extend(vals.tolist())
                offset = (i - (n_s - 1) / 2.0) * width
                bars = ax.bar(
                    x + offset, vals, width=width * 0.92, color=col,
                    edgecolor="black" if "Scheme 1" in name else "none",
                    linewidth=0.9 if "Scheme 1" in name else 0.0,
                    label=name,
                )
                if "Scheme 1" in name and mk == "deg":
                    for b, r in zip(bars, rows):
                        w_val = float(r["hybrid_gated"]["gate_w_mean"])
                        ax.text(
                            b.get_x() + b.get_width() / 2.0 + 0.03,
                            b.get_height() * 1.12,
                            f"w={w_val:.2f}",
                            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#003f5c",
                        )

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.8)
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel("Error [deg]")
            if logy:
                pos = np.asarray([v for v in all_y if v > 0])
                _apply_clean_log_yaxis(ax, float(pos.min()), float(pos.max()) * 1.25)

        handles, leg_labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.895),
            ncol=4, fontsize=8.4, framealpha=0.95, columnspacing=1.2,
        )
        fig.suptitle(
            "Scheme-1 Minimal PoC: Physically Parameterized Hybrid SubspaceNet + Diff-MUSIC\n"
            "(Mode B, K=50 arrays × S_test=100 = 5000 MC/pt; gate w_k selected on internal validation split)",
            fontsize=12.0, fontweight="bold", y=0.985,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.81])
        png_path = Path(f"{out_prefix}.png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[plot] saved -> {png_path}")

    lines = [
        "# Scheme-1 Minimal PoC — Hybrid SubspaceNet + Diff-MUSIC",
        "",
        "Protocol: Mode B, `K=50` arrays × `S_test=100` (`5000 MC/pt`), exact same seeds as Slice 1 & Slice 2.",
        "",
        "| Operating Point | `dM (phys.)` | Diff-MUSIC (`L_UL+nodil`) | Diff-MUSIC (`L_SL,P`) | SubNet `proj` (ZS) | SubNet `proj` (FT) | Hybrid-Frozen (`L_UL`) | Hybrid-Pure (`Alg2+proj`) | **Hybrid-Gated (Scheme 1)** | Gate `w` | `p99` (DM `L_SL,P` vs Hyb-G) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rf = r["refs"]
        lines.append(
            f"| `{r['label']}` | {rf['dM_phys']['deg']:.4f} | {rf['diffmusic_ul']['deg']:.4f} | "
            f"{rf['diffmusic_slp']['deg']:.4f} | {rf['subnet_proj_zs']['deg']:.4f} | {rf['subnet_proj_ft']['deg']:.4f} | "
            f"{r['hybrid_frozen_ul']['deg']:.4f} | {r['hybrid_pure']['deg']:.4f} | "
            f"**{r['hybrid_gated']['deg']:.4f}** | {r['hybrid_gated']['gate_w_mean']:.2f} | "
            f"{rf['diffmusic_slp']['p99']:.1f}° / **{r['hybrid_gated']['p99']:.1f}°** |"
        )
    lines.append("")
    md_path = Path(f"{out_prefix}.md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {md_path}")


def plot_mixed(json_path: str | Path, out_prefix: Path):
    pl = _load(json_path)
    cfg = pl["config"]
    rows = pl["rows"]
    srows = pl.get("scal_rows", [])
    snrs = np.asarray([float(r["power_snr_db"]) for r in rows], dtype=float)

    panels = [
        ("RMSPE Mean [deg]", "deg", True),
        ("Median Error [deg]", "med", True),
        ("Trimmed-95% Mean [deg]", "trim95", True),
        ("Outlier Rate (>5 deg) [%]", "tail5", False),
        ("99th Percentile Error [deg]", "p99", False),
    ]

    curves = [
        ("Classic r-MUSIC (nom.)", "classic_rmusic", "s:", "gray", 1.3, 4.5, None),
        ("dM (phys., oracle)", "dM_phys", "x--", "black", 1.5, 5.5, None),
        ("SBAC Type II (GP, ramp)", "sbac_type2_gp", "D:", "tab:olive", 1.5, 4.4, None),
        ("SBAC Type III (loc, nodil)", "sbac_type3_loc", "d:", "tab:green", 1.5, 4.6, None),
        ("KASB-MEC (TAP 2026, GP)", "kasb_mec", "P-.", "tab:brown", 1.6, 5.0, None),
        ("Diff-MUSIC pos-only (L_SL,P)", "diffmusic_pos_slp", "^--", "tab:pink", 1.6, 5.2, "white"),
        ("Diff-MUSIC joint p+g (L_UL)", "diffmusic_joint_ul", "^-.", "tab:red", 1.8, 5.5, None),
        ("Diff-MUSIC joint p+g (L_SL,P)", "diffmusic_joint_slp", "v-.", "tab:purple", 1.9, 5.6, None),
        ("SubNet proj+WSD (Transfer ZS)", "subnet_transfer_zs", "o:", "tab:cyan", 1.5, 4.8, "white"),
        ("SubNet proj+WSD (Mixed ZS)", "subnet_mixed_zs", "o--", "tab:blue", 1.7, 5.2, "white"),
        ("SubNet proj+WSD (Mixed FT)", "subnet_mixed_ft", "o-", "tab:blue", 2.2, 5.6, None),
        ("Hybrid-Gated joint p+g", "hybrid_joint_gated", "*-", "#003f5c", 2.5, 7.2, None),
    ]

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(2, 3, figsize=(17.6, 9.8))
        axes_f = axes.ravel()

        for idx, (title, mk, logy) in enumerate(panels):
            ax = axes_f[idx]
            ys_all = []
            for label, key, fmt, col, lw, ms, mfc in curves:
                if key not in rows[0]:
                    continue
                y = np.asarray([float(r[key][mk]) for r in rows], dtype=float)
                ys_all.append(y)
                kw = {"mfc": mfc, "mew": 1.4} if mfc is not None else {}
                ax.plot(snrs, y, fmt, color=col, lw=lw, ms=ms, label=label, **kw)

            ax.set_xticks(snrs)
            ax.set_xlabel("Actual Power SNR [dB]")
            ax.set_title(title, fontweight="bold")
            if logy and ys_all:
                ys = np.concatenate(ys_all)
                pos = ys[ys > 0]
                _apply_clean_log_yaxis(ax, float(pos.min()), float(pos.max()))
            if idx == 0:
                ax.legend(fontsize=6.1, loc="lower left", ncol=2, framealpha=0.92, columnspacing=0.7, handlelength=1.7)

        # Panel 6: S_cal sensitivity at 20 dB
        ax = axes_f[5]
        if srows:
            sub = sorted(srows, key=lambda r: int(r["s_cal"]))
            x_pos = np.arange(1 + len(sub))
            x_lbl = ["0\n(ZS/nom)"] + [str(int(r["s_cal"])) for r in sub]
            y_nom = float(sub[0]["dM_nom"]["deg"])
            y_zs = float(sub[0]["subnet_mixed_zs"]["deg"])

            s_curves = [
                ("DiffM pos-only (L_SL,P)", [y_nom] + [float(r["diffmusic_pos_slp"]["deg"]) for r in sub], "^--", "tab:pink", 1.7, 5.2),
                ("DiffM joint p+g (L_UL)", [y_nom] + [float(r["diffmusic_joint_ul"]["deg"]) for r in sub], "^-.", "tab:red", 1.8, 5.5),
                ("DiffM joint p+g (L_SL,P)", [y_nom] + [float(r["diffmusic_joint_slp"]["deg"]) for r in sub], "v-.", "tab:purple", 1.9, 5.6),
                ("SubNet proj+WSD (Mixed FT)", [y_zs] + [float(r["subnet_mixed_ft"]["deg"]) for r in sub], "o-", "tab:blue", 2.2, 5.6),
                ("Hybrid-Gated (joint p+g)", [y_zs] + [float(r["hybrid_joint_gated"]["deg"]) for r in sub], "*-", "#003f5c", 2.5, 7.2),
            ]
            all_sy = []
            for lbl, yv, fmt, col, lw, ms in s_curves:
                all_sy.extend(yv)
                ax.plot(x_pos, yv, fmt, color=col, lw=lw, ms=ms, label=lbl)
            ax.axhline(float(sub[0]["dM_phys"]["deg"]), color="black", ls=":", lw=1.3, label=f"dM (phys., oracle: {sub[0]['dM_phys']['deg']:.3f}°)")
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_lbl)
            ax.set_xlabel("Calibration samples per array S_cal (at 20 dB)")
            ax.set_ylabel("RMSPE Mean [deg]")
            ax.set_title("Mixed Mismatch Sample Efficiency (20 dB)", fontweight="bold")
            pos_s = np.asarray([v for v in all_sy + [float(sub[0]["dM_phys"]["deg"])] if v > 0])
            _apply_clean_log_yaxis(ax, float(pos_s.min()), float(pos_s.max()))
            ax.legend(fontsize=6.8, loc="center right", bbox_to_anchor=(0.99, 0.38), framealpha=0.92)

        fig.suptitle(
            f"Mixed Gain-Phase + Position Mismatch (eta={cfg['eta']:g} λ, sigma_g={cfg['sigma_g']:g}, sigma_phi={cfg['sigma_phi_deg']:g}°, K={cfg['k_arrays']} × S_test={cfg['s_test']}, S_cal={cfg['s_cal']}):\n"
            "SBL/SBAC/KASB-MEC vs Diff-MUSIC (pos-only & joint p+g) vs SubspaceNet (proj+WSD) & Scheme-1 Hybrid",
            fontsize=11.8, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        png_path = Path(f"{out_prefix}.png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[plot] saved -> {png_path}")

    lines = [
        f"# Mixed Gain-Phase + Position Mismatch Benchmark (`eta={cfg['eta']:g} λ`, `sigma_g={cfg['sigma_g']:g}`, `sigma_phi={cfg['sigma_phi_deg']:g}°`)",
        "",
        f"Protocol: Mode B, `K={cfg['k_arrays']}` random arrays × `S_test={cfg['s_test']}` (`{cfg['k_arrays']*cfg['s_test']}` test samples/SNR), `S_cal={cfg['s_cal']}`, `N=8, M=2, T=100`.",
        "",
        "## 1. RMSPE Mean [deg] across Power SNR",
        "",
        "| SNR [dB] | r-MUSIC | Oracle | SBAC II (GP) | SBAC III (loc) | KASB-MEC (GP) | DiffM pos (`L_SL,P`) | DiffM jnt (`L_UL`) | DiffM jnt (`L_SL,P`) | SubNet Tr-ZS | SubNet Mix-ZS | SubNet Mix-FT | **Hybrid-Gated (jnt)** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    keys_order = [
        "classic_rmusic", "dM_phys", "sbac_type2_gp", "sbac_type3_loc", "kasb_mec",
        "diffmusic_pos_slp", "diffmusic_joint_ul", "diffmusic_joint_slp",
        "subnet_transfer_zs", "subnet_mixed_zs", "subnet_mixed_ft", "hybrid_joint_gated",
    ]
    for r in rows:
        vals = [f"{r[k]['deg']:.4f}" for k in keys_order[:-1]]
        vals.append(f"**{r[keys_order[-1]]['deg']:.4f}**")
        lines.append(f"| `{r['power_snr_db']:g}` | " + " | ".join(vals) + " |")
    means = [f"**{np.mean([r[k]['deg'] for r in rows]):.4f}**" for k in keys_order]
    lines.append("| **4-SNR Mean** | " + " | ".join(means) + " |")

    if srows:
        lines.extend([
            "",
            "## 2. Calibration Sample Efficiency (`S_cal`) at `SNR = 20 dB`",
            "",
            "| S_cal | dM (nom.) | DiffM pos (`L_SL,P`) | DiffM jnt (`L_UL`) | DiffM jnt (`L_SL,P`) | SubNet Mix-ZS | SubNet Mix-FT | **Hybrid-Gated (jnt)** | Gate `w` |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in srows:
            lines.append(
                f"| `{r['s_cal']}` | {r['dM_nom']['deg']:.4f} | {r['diffmusic_pos_slp']['deg']:.4f} | "
                f"{r['diffmusic_joint_ul']['deg']:.4f} | {r['diffmusic_joint_slp']['deg']:.4f} | "
                f"{r['subnet_mixed_zs']['deg']:.4f} | {r['subnet_mixed_ft']['deg']:.4f} | "
                f"**{r['hybrid_joint_gated']['deg']:.4f}** | {r['hybrid_joint_gated']['gate_w_mean']:.2f} |"
            )
    lines.append("")
    md_path = Path(f"{out_prefix}.md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {md_path}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("poc")
    p1.add_argument("--json", default=str(ROOT / "data/simulations/results/scheme1_hybrid_poc.json"))
    p1.add_argument("--out", default=str(FIG_DIR / "scheme1_hybrid_poc"))
    p2 = sub.add_parser("mixed")
    p2.add_argument("--json", default=str(ROOT / "data/simulations/results/mixed_mismatch_eta=0p05_sg=0p1_sphi=10.json"))
    p2.add_argument("--out", default=str(FIG_DIR / "mixed_mismatch_eta=0p05_sg=0p1_sphi=10"))
    args = p.parse_args()
    if args.cmd == "poc":
        plot_poc(args.json, Path(args.out))
    else:
        plot_mixed(args.json, Path(args.out))


if __name__ == "__main__":
    main()
