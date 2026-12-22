"""Generate publication-ready plots & Markdown summaries for Diff-MUSIC Slice 1 & Slice 2.

Supports both Zero-shot-only JSONs and augmented ``*_with_ft.json`` files containing
per-array fine-tuned SubspaceNet (``subnet_proj_ft``, ``subnet_rmspe_ft``).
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
    "font.size": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 160,
}


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _arr(rows: list[dict], fn) -> np.ndarray:
    return np.asarray([float(fn(r)) for r in rows], dtype=float)


def _apply_clean_log_yaxis(ax, y_min: float, y_max: float) -> None:
    ax.set_yscale("log")
    lo = max(y_min * 0.78, 1e-3)
    hi = y_max * 1.22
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


def plot_slice1(json_path: str | Path, out_prefix: Path):
    pl = _load(json_path)
    cfg = pl["config"]
    rows = pl["rows"]
    snrs = _arr(rows, lambda r: r["power_snr_db"])
    has_ft = all("subnet_proj_ft" in r and "subnet_rmspe_ft" in r for r in rows)

    panels = [
        ("RMSPE Mean [deg]", "deg", True),
        ("Median Error [deg]", "med", True),
        ("Trimmed-95% Mean [deg]", "trim95", True),
        ("Outlier Rate (>5 deg) [%]", "tail5", False),
        ("99th Percentile Error [deg]", "p99", False),
    ]

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6))
        axes_f = axes.ravel()

        for idx, (title, mk, logy) in enumerate(panels):
            ax = axes_f[idx]
            y_cl = _arr(rows, lambda r, k=mk: r["classic_rmusic"][k])
            y_ph = _arr(rows, lambda r, k=mk: r["dM_phys"][k])
            y_ul = _arr(rows, lambda r, k=mk: r["diffmusic_ul"][k])
            y_slp = _arr(rows, lambda r, k=mk: r["diffmusic_slp"][k])
            y_sb = _arr(rows, lambda r, k=mk: r["sbac_iter_nodil"][k])
            y_rm = _arr(rows, lambda r, k=mk: r["subnet_rmspe_matched"][k])
            y_pr = _arr(rows, lambda r, k=mk: r["subnet_proj_matched"][k])
            ys_list = [y_cl, y_ph, y_ul, y_slp, y_sb, y_rm, y_pr]

            ax.plot(snrs, y_cl, "s:", color="gray", lw=1.35, ms=4.5, label="Classic r-MUSIC (nom.)")
            ax.plot(snrs, y_ph, "x--", color="black", lw=1.5, ms=5.5, label="dM (phys., oracle)")
            ax.plot(snrs, y_ul, "^-.", color="tab:red", lw=1.8, ms=5.5, label="Diff-MUSIC (L_UL+nodil, unsup)")
            ax.plot(snrs, y_slp, "v-.", color="tab:purple", lw=1.8, ms=5.5, label="Diff-MUSIC (L_SL,P, sup)")
            ax.plot(snrs, y_sb, "D:", color="tab:green", lw=1.5, ms=4.5, alpha=0.82, label="SBAC (iter+nodil, ref)")

            if has_ft:
                y_rm_ft = _arr(rows, lambda r, k=mk: r["subnet_rmspe_ft"][k])
                y_pr_ft = _arr(rows, lambda r, k=mk: r["subnet_proj_ft"][k])
                ys_list.extend([y_rm_ft, y_pr_ft])
                ax.plot(
                    snrs, y_rm, "o--", color="tab:orange", lw=1.45, ms=4.8, mfc="white", mew=1.4,
                    label="SubNet rmspe (Zero-shot)",
                )
                ax.plot(
                    snrs, y_rm_ft, "s-", color="darkorange", lw=1.9, ms=5.0,
                    label="SubNet rmspe (FT, sup)",
                )
                ax.plot(
                    snrs, y_pr, "o--", color="tab:blue", lw=1.6, ms=5.0, mfc="white", mew=1.5,
                    label="SubNet proj+WSD (Zero-shot)",
                )
                ax.plot(
                    snrs, y_pr_ft, "o-", color="#003f88", lw=2.5, ms=6.0,
                    label="SubNet proj+WSD (FT, sup)",
                )
            else:
                y_pr10 = _arr(rows, lambda r, k=mk: r["subnet_proj_at10"][k])
                ys_list.append(y_pr10)
                ax.plot(snrs, y_rm, "o-", color="tab:orange", lw=1.8, ms=5.0, label="SubNet rmspe (Zero-shot)")
                ax.plot(snrs, y_pr, "o-", color="tab:blue", lw=2.4, ms=5.8, label="SubNet proj+WSD (Zero-shot)")
                ax.plot(
                    snrs, y_pr10, "o--", color="tab:blue", lw=1.5, ms=5.0, mfc="white", mew=1.5, alpha=0.88,
                    label="SubNet proj+WSD (@10 dB)",
                )

            ax.set_xticks(snrs)
            ax.set_xlabel("Actual Power SNR [dB]")
            ax.set_title(title, fontweight="bold")
            if logy:
                ys = np.concatenate(ys_list)
                pos = ys[ys > 0]
                _apply_clean_log_yaxis(ax, float(pos.min()), float(pos.max()))
            if idx == 0:
                ax.legend(fontsize=6.9, loc="lower left", ncol=1, framealpha=0.92)

        # Panel 6: Root-MUSIC Pole Stability (with FT) OR Diff-MUSIC Position Recovery (ZS only)
        ax = axes_f[5]
        if has_ft:
            ax.plot(
                snrs, _arr(rows, lambda r: r["subnet_rmspe_matched"]["zmag_mean"]),
                "o--", color="tab:orange", lw=1.5, ms=4.8, mfc="white", mew=1.4, label="SubNet rmspe (ZS) mean |z|",
            )
            ax.plot(
                snrs, _arr(rows, lambda r: r["subnet_rmspe_ft"]["zmag_mean"]),
                "s-", color="darkorange", lw=1.9, ms=5.0, label="SubNet rmspe (FT) mean |z|",
            )
            ax.plot(
                snrs, _arr(rows, lambda r: r["subnet_proj_matched"]["zmag_mean"]),
                "o--", color="tab:blue", lw=1.6, ms=5.0, mfc="white", mew=1.5, label="SubNet proj+WSD (ZS) mean |z|",
            )
            ax.plot(
                snrs, _arr(rows, lambda r: r["subnet_proj_ft"]["zmag_mean"]),
                "o-", color="#003f88", lw=2.4, ms=5.8, label="SubNet proj+WSD (FT) mean |z|",
            )
            ax.axhline(1.0, color="black", ls=":", lw=1.2, alpha=0.7, label="Ideal unit circle (|z| = 1)")
            ax.set_xticks(snrs)
            ax.set_xlabel("Actual Power SNR [dB]")
            ax.set_ylabel("Mean Selected Root Magnitude |z|")
            ax.set_title("SubNet Root Stability (ZS vs FT)", fontweight="bold")
            ax.legend(fontsize=7.3, loc="center right", bbox_to_anchor=(0.99, 0.48), framealpha=0.92)
        else:
            ax.plot(
                snrs, _arr(rows, lambda r: r["diffmusic_ul"]["pos_rmse_centered"]),
                "^-.", color="tab:red", lw=1.9, ms=5.8, label="Diff-MUSIC (L_UL+nodil) total pos RMSE"
            )
            ax.plot(
                snrs, _arr(rows, lambda r: r["diffmusic_ul"]["pos_rmse_nodil"]),
                "^:", color="tab:red", lw=1.5, ms=5.0, mfc="white", mew=1.4, label="Diff-MUSIC (L_UL+nodil) nodil pos RMSE"
            )
            ax.plot(
                snrs, _arr(rows, lambda r: r["diffmusic_slp"]["pos_rmse_centered"]),
                "v-.", color="tab:purple", lw=1.9, ms=5.8, label="Diff-MUSIC (L_SL,P) total pos RMSE"
            )
            ax.plot(
                snrs, _arr(rows, lambda r: r["diffmusic_slp"]["pos_rmse_nodil"]),
                "v:", color="tab:purple", lw=1.5, ms=5.0, mfc="white", mew=1.4, label="Diff-MUSIC (L_SL,P) nodil pos RMSE"
            )
            ax.axhline(cfg["eta"] / np.sqrt(3.0), color="gray", ls="--", lw=1.3, label=f"Uncalibrated std ({cfg['eta']/np.sqrt(3):.3f} λ)")
            ax.set_ylim(-0.0012, max(0.032, cfg["eta"] / np.sqrt(3.0) * 1.12))
            ax.set_xticks(snrs)
            ax.set_xlabel("Actual Power SNR [dB]")
            ax.set_ylabel("Sensor Position RMSE [lambda]")
            ax.set_title("Diff-MUSIC Sensor Position Recovery", fontweight="bold")
            ax.legend(fontsize=7.5, loc="center right", bbox_to_anchor=(0.99, 0.65), framealpha=0.92)

        subtitle = (
            "SubspaceNet (Zero-shot & Per-Array Fine-Tuned) vs Diff-MUSIC (IEEE ICC 2025) & SBAC"
            if has_ft
            else "SubspaceNet (Zero-shot) vs Diff-MUSIC (IEEE ICC 2025) & SBAC (iter+nodil ref)"
        )
        fig.suptitle(
            f"Slice 1 — SNR Sweep on Grouped Position Mismatch (eta={cfg['eta']:g} λ, K={cfg['k_arrays']} arrays × S_test={cfg['s_test']}, S_cal={cfg['s_cal']}):\n"
            + subtitle,
            fontsize=12.0,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        png_path = Path(f"{out_prefix}.png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[plot] saved -> {png_path}")

    # Markdown table
    lines = [
        f"# Slice 1 — SNR Sweep on Grouped Position Mismatch (`eta = {cfg['eta']:g} λ`)",
        "",
        f"Protocol: Mode B, `K={cfg['k_arrays']}` random arrays, `S_cal={cfg['s_cal']}`, `S_test={cfg['s_test']}` (`{cfg['k_arrays']*cfg['s_test']}` test samples/SNR), `N=8, M=2, T=100`.",
        "",
    ]
    if has_ft and "ft_config" in pl:
        fc = pl["ft_config"]
        lines.append(
            f"SubNet Fine-Tuning: Adam (`lr={fc['lr']:g} -> {fc['lr_min']:g}` cosine, `epochs={fc['epochs']}`, "
            f"`batch_size={fc['batch_size']}`, `L2-SP={fc['l2_sp']:g}`), trained independently per array on exact same `(X_cal[k], Y_cal[k])` as `Diff-MUSIC (L_SL,P)`."
        )
        lines.append("")

    lines.append("## RMSPE Mean [deg] across Actual Power SNR")
    lines.append("")
    if has_ft:
        lines.append(
            "| Power SNR [dB] | Classic r-MUSIC | dM (phys.) | Diff-MUSIC (`L_UL+nodil`) | Diff-MUSIC (`L_SL,P`) | SBAC (`iter+nodil`) | SubNet `rmspe` (ZS) | SubNet `rmspe` (FT) | SubNet `proj+WSD` (ZS) | SubNet `proj+WSD` (FT) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| `{r['power_snr_db']:g}` | {r['classic_rmusic']['deg']:.4f} | {r['dM_phys']['deg']:.4f} | "
                f"{r['diffmusic_ul']['deg']:.4f} | {r['diffmusic_slp']['deg']:.4f} | {r['sbac_iter_nodil']['deg']:.4f} | "
                f"{r['subnet_rmspe_matched']['deg']:.4f} | {r['subnet_rmspe_ft']['deg']:.4f} | "
                f"{r['subnet_proj_matched']['deg']:.4f} | **{r['subnet_proj_ft']['deg']:.4f}** |"
            )
        lines.append(
            f"| **6-SNR Mean** | **{np.mean([r['classic_rmusic']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['dM_phys']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['diffmusic_ul']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['diffmusic_slp']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['sbac_iter_nodil']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_rmspe_matched']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_rmspe_ft']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_proj_matched']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_proj_ft']['deg'] for r in rows]):.4f}** |"
        )
    else:
        lines.append(
            "| Power SNR [dB] | Classic r-MUSIC | dM (phys.) | Diff-MUSIC (`L_UL+nodil`) | Diff-MUSIC (`L_UL` raw) | Diff-MUSIC (`L_SL,P`) | SBAC (`iter+nodil`) | SubNet `rmspe` (ZS) | SubNet `proj+WSD` (ZS) | SubNet `proj+WSD` (@10dB) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            ul_raw_s = f"{r['diffmusic_ul_raw']['deg']:.4f}" if "diffmusic_ul_raw" in r else "-"
            lines.append(
                f"| `{r['power_snr_db']:g}` | {r['classic_rmusic']['deg']:.4f} | {r['dM_phys']['deg']:.4f} | "
                f"{r['diffmusic_ul']['deg']:.4f} | {ul_raw_s} | {r['diffmusic_slp']['deg']:.4f} | {r['sbac_iter_nodil']['deg']:.4f} | "
                f"{r['subnet_rmspe_matched']['deg']:.4f} | **{r['subnet_proj_matched']['deg']:.4f}** | {r['subnet_proj_at10']['deg']:.4f} |"
            )
        ul_raw_mean = (
            f"**{np.mean([r['diffmusic_ul_raw']['deg'] for r in rows]):.4f}**"
            if all("diffmusic_ul_raw" in r for r in rows)
            else "-"
        )
        lines.append(
            f"| **6-SNR Mean** | **{np.mean([r['classic_rmusic']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['dM_phys']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['diffmusic_ul']['deg'] for r in rows]):.4f}** | "
            f"{ul_raw_mean} | "
            f"**{np.mean([r['diffmusic_slp']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['sbac_iter_nodil']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_rmspe_matched']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_proj_matched']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_proj_at10']['deg'] for r in rows]):.4f}** |"
        )
    lines.extend([
        "",
        "> Note: Unconstrained `Diff-MUSIC (L_UL raw)` suffers from unsupervised aperture-dilation drift under Jain's Index (stretching the uniform 1D ULA spacing to artificially sharpen MUSIC peaks). Adding the strictly unsupervised zero-dilation gauge projection (`L_UL+nodil`) cures this divergence cleanly.",
        "",
    ])
    md_path = Path(f"{out_prefix}.md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {md_path}")


def plot_slice2(json_path: str | Path, out_prefix: Path):
    pl = _load(json_path)
    cfg = pl["config"]
    rows = pl["eta_rows"]
    srows = pl["scal_rows"]
    etas = _arr(rows, lambda r: r["eta"])
    has_ft = all("subnet_proj_ft" in r and "subnet_rmspe_ft" in r for r in rows)
    has_ft_scal = bool(srows) and all("subnet_proj_ft" in r and "subnet_rmspe_ft" in r for r in srows)

    panels = [
        ("RMSPE Mean [deg]", "deg", True),
        ("Median Error [deg]", "med", True),
        ("Trimmed-95% Mean [deg]", "trim95", True),
        ("Outlier Rate (>5 deg) [%]", "tail5", False),
        ("99th Percentile Error [deg]", "p99", True),
    ]

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6))
        axes_f = axes.ravel()

        for idx, (title, mk, logy) in enumerate(panels):
            ax = axes_f[idx]
            y_cl = _arr(rows, lambda r, k=mk: r["classic_rmusic"][k])
            y_ph = _arr(rows, lambda r, k=mk: r["dM_phys"][k])
            y_ul = _arr(rows, lambda r, k=mk: r["diffmusic_ul"][k])
            y_slp = _arr(rows, lambda r, k=mk: r["diffmusic_slp"][k])
            y_sb = _arr(rows, lambda r, k=mk: r["sbac_iter_nodil"][k])
            y_rm = _arr(rows, lambda r, k=mk: r["subnet_rmspe"][k])
            y_pr = _arr(rows, lambda r, k=mk: r["subnet_proj"][k])
            ys_list = [y_cl, y_ph, y_ul, y_slp, y_sb, y_rm, y_pr]

            ax.plot(etas, y_cl, "s:", color="gray", lw=1.35, ms=4.5, label="Classic r-MUSIC (nom.)")
            ax.plot(etas, y_ph, "x--", color="black", lw=1.5, ms=5.5, label="dM (phys., oracle)")
            ax.plot(etas, y_ul, "^-.", color="tab:red", lw=1.8, ms=5.5, label="Diff-MUSIC (L_UL+nodil, unsup)")
            ax.plot(etas, y_slp, "v-.", color="tab:purple", lw=1.8, ms=5.5, label="Diff-MUSIC (L_SL,P, sup)")
            ax.plot(etas, y_sb, "D:", color="tab:green", lw=1.5, ms=4.5, alpha=0.82, label="SBAC (iter+nodil, ref)")

            if has_ft:
                y_rm_ft = _arr(rows, lambda r, k=mk: r["subnet_rmspe_ft"][k])
                y_pr_ft = _arr(rows, lambda r, k=mk: r["subnet_proj_ft"][k])
                ys_list.extend([y_rm_ft, y_pr_ft])
                ax.plot(
                    etas, y_rm, "o--", color="tab:orange", lw=1.45, ms=4.8, mfc="white", mew=1.4,
                    label="SubNet rmspe (Zero-shot)",
                )
                ax.plot(
                    etas, y_rm_ft, "s-", color="darkorange", lw=1.9, ms=5.0,
                    label="SubNet rmspe (FT, sup)",
                )
                ax.plot(
                    etas, y_pr, "o--", color="tab:blue", lw=1.6, ms=5.0, mfc="white", mew=1.5,
                    label="SubNet proj+WSD (Zero-shot)",
                )
                ax.plot(
                    etas, y_pr_ft, "o-", color="#003f88", lw=2.4, ms=6.0,
                    label="SubNet proj+WSD (FT, sup)",
                )
            else:
                ax.plot(etas, y_rm, "o-", color="tab:orange", lw=1.8, ms=5.0, label="SubNet rmspe (Zero-shot)")
                ax.plot(etas, y_pr, "o-", color="tab:blue", lw=2.3, ms=5.8, label="SubNet proj+WSD (Zero-shot)")

            ax.set_xlabel("Sensor position mismatch eta [lambda]")
            ax.set_title(title, fontweight="bold")
            if logy:
                ys = np.concatenate(ys_list)
                pos = ys[ys > 0]
                _apply_clean_log_yaxis(ax, float(pos.min()), float(pos.max()))
            if idx == 0:
                if has_ft:
                    ax.legend(fontsize=5.9, loc="lower right", bbox_to_anchor=(0.99, 0.09), ncol=2, framealpha=0.92, columnspacing=0.8, handlelength=1.8)
                else:
                    ax.legend(fontsize=7.1, loc="center right", bbox_to_anchor=(0.99, 0.42), framealpha=0.92)

        # Panel 6: S_cal sample efficiency sensitivity at eta=0.05 & 0.10
        ax = axes_f[5]
        sens_etas = sorted(set(float(r["eta"]) for r in srows))
        x_pos = np.arange(4)  # 0 (ZS / nom), 20, 100, 500
        x_lbl = ["0\n(ZS/nom)", "20", "100", "500"]
        all_sens_y = []
        for se in sens_etas:
            sub = sorted([r for r in srows if abs(float(r["eta"]) - se) < 1e-9], key=lambda r: r["s_cal"])
            if not sub:
                continue
            y_nom = float(sub[0]["dM_nom"]["deg"])
            y_ul_s = [y_nom] + [float(r["diffmusic_ul"]["deg"]) for r in sub]
            y_slp_s = [y_nom] + [float(r["diffmusic_slp"]["deg"]) for r in sub]
            y_sn_zs = float(sub[0]["subnet_proj"]["deg"])
            all_sens_y.extend(y_ul_s + y_slp_s + [y_sn_zs])
            is_05 = abs(se - 0.05) < 1e-6
            ls_tag = "-" if is_05 else "--"
            mk_c_ul = "tab:red" if is_05 else "tab:brown"
            mk_c_slp = "tab:purple" if is_05 else "tab:pink"
            mk_c_sn = "#003f88" if is_05 else "tab:cyan"
            mk_c_rm = "darkorange" if is_05 else "goldenrod"

            ax.plot(
                x_pos[: len(y_ul_s)], y_ul_s, marker="^", ls=ls_tag, color=mk_c_ul, lw=1.7, ms=5.2,
                label=f"DiffM L_UL+nodil (eta={se:g})",
            )
            ax.plot(
                x_pos[: len(y_slp_s)], y_slp_s, marker="v", ls=ls_tag, color=mk_c_slp, lw=1.7, ms=5.2,
                label=f"DiffM L_SL,P (eta={se:g})",
            )
            if has_ft_scal:
                y_pr_s = [y_sn_zs] + [float(r["subnet_proj_ft"]["deg"]) for r in sub]
                y_rm_s = [float(sub[0]["subnet_rmspe"]["deg"])] + [float(r["subnet_rmspe_ft"]["deg"]) for r in sub]
                all_sens_y.extend(y_pr_s + y_rm_s)
                ax.plot(
                    x_pos[: len(y_pr_s)], y_pr_s, marker="o", ls=ls_tag, color=mk_c_sn, lw=2.2, ms=5.8,
                    label=f"SubNet proj FT (eta={se:g})",
                )
                ax.plot(
                    x_pos[: len(y_rm_s)], y_rm_s, marker="s", ls=ls_tag, color=mk_c_rm, lw=1.4, ms=4.5, alpha=0.85,
                    label=f"SubNet rmspe FT (eta={se:g})",
                )
            else:
                ax.axhline(
                    y_sn_zs, color="tab:blue" if is_05 else "tab:cyan", ls=":" if is_05 else "-.", lw=1.6,
                    label=f"SubNet proj ZS (eta={se:g}: {y_sn_zs:.2f}°)",
                )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl)
        ax.set_xlabel("Calibration samples per array S_cal")
        ax.set_ylabel("RMSPE Mean [deg]")
        ax.set_title("Calibration Sample Efficiency (S_cal Sensitivity)", fontweight="bold")
        if all_sens_y:
            pos_s = np.asarray([v for v in all_sens_y if v > 0])
            _apply_clean_log_yaxis(ax, float(pos_s.min()), float(pos_s.max()))
        if has_ft_scal:
            ax.legend(fontsize=6.0, loc="center right", bbox_to_anchor=(0.99, 0.29), ncol=2, framealpha=0.92, columnspacing=0.7, handlelength=1.7)
        else:
            ax.legend(fontsize=6.9, loc="center right", bbox_to_anchor=(0.99, 0.43), ncol=2, framealpha=0.92)

        subtitle = (
            "SubspaceNet (Zero-shot & Per-Array Fine-Tuned) vs Diff-MUSIC (IEEE ICC 2025) & SBAC"
            if has_ft
            else "SubspaceNet (Zero-shot) vs Diff-MUSIC (IEEE ICC 2025) & SBAC (iter+nodil ref)"
        )
        fig.suptitle(
            f"Slice 2 — 8-pt Position Mismatch Sweep & S_cal Sensitivity (SNR={cfg['power_snr_db']:g} dB, K={cfg['k_arrays']} arrays × S_test={cfg['s_test']}, S_cal={cfg['s_cal']}):\n"
            + subtitle,
            fontsize=12.0,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        png_path = Path(f"{out_prefix}.png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[plot] saved -> {png_path}")

    # Markdown table
    lines = [
        f"# Slice 2 — 8-pt Position Mismatch Sweep & `S_cal` Sensitivity (SNR = `{cfg['power_snr_db']:g} dB`)",
        "",
        f"Protocol: Mode B, `K={cfg['k_arrays']}` random arrays, `S_cal={cfg['s_cal']}`, `S_test={cfg['s_test']}` (`{cfg['k_arrays']*cfg['s_test']}` test samples/pt), `N=8, M=2, T=100`.",
        "",
    ]
    if has_ft and "ft_config" in pl:
        fc = pl["ft_config"]
        lines.append(
            f"SubNet Fine-Tuning: Adam (`lr={fc['lr']:g} -> {fc['lr_min']:g}` cosine, `epochs={fc['epochs']}`, "
            f"`batch_size={fc['batch_size']}`, `L2-SP={fc['l2_sp']:g}`), trained independently per array on exact same `(X_cal[k], Y_cal[k])` as `Diff-MUSIC (L_SL,P)`."
        )
        lines.append("")

    lines.append("## 1. RMSPE Mean [deg] across 8-pt `eta` Sweep")
    lines.append("")
    if has_ft:
        lines.append(
            "| eta [lambda] | Classic r-MUSIC | dM (phys.) | Diff-MUSIC (`L_UL+nodil`) | Diff-MUSIC (`L_SL,P`) | SBAC (`iter+nodil`) | SubNet `rmspe` (ZS) | SubNet `rmspe` (FT) | SubNet `proj+WSD` (ZS) | SubNet `proj+WSD` (FT) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| `{r['eta']:g}` | {r['classic_rmusic']['deg']:.4f} | {r['dM_phys']['deg']:.4f} | "
                f"{r['diffmusic_ul']['deg']:.4f} | {r['diffmusic_slp']['deg']:.4f} | {r['sbac_iter_nodil']['deg']:.4f} | "
                f"{r['subnet_rmspe']['deg']:.4f} | {r['subnet_rmspe_ft']['deg']:.4f} | "
                f"{r['subnet_proj']['deg']:.4f} | **{r['subnet_proj_ft']['deg']:.4f}** |"
            )
        lines.append(
            f"| **8-pt Mean** | **{np.mean([r['classic_rmusic']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['dM_phys']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['diffmusic_ul']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['diffmusic_slp']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['sbac_iter_nodil']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_rmspe']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_rmspe_ft']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_proj']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_proj_ft']['deg'] for r in rows]):.4f}** |"
        )
    else:
        lines.append(
            "| eta [lambda] | Classic r-MUSIC | dM (phys.) | Diff-MUSIC (`L_UL+nodil`) | Diff-MUSIC (`L_UL` raw) | Diff-MUSIC (`L_SL,P`) | SBAC (`iter+nodil`) | SubNet `rmspe` (ZS) | SubNet `proj+WSD` (ZS) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            ul_raw_s = f"{r['diffmusic_ul_raw']['deg']:.4f}" if "diffmusic_ul_raw" in r else "-"
            lines.append(
                f"| `{r['eta']:g}` | {r['classic_rmusic']['deg']:.4f} | {r['dM_phys']['deg']:.4f} | "
                f"{r['diffmusic_ul']['deg']:.4f} | {ul_raw_s} | {r['diffmusic_slp']['deg']:.4f} | {r['sbac_iter_nodil']['deg']:.4f} | "
                f"{r['subnet_rmspe']['deg']:.4f} | **{r['subnet_proj']['deg']:.4f}** |"
            )
        ul_raw_mean = (
            f"**{np.mean([r['diffmusic_ul_raw']['deg'] for r in rows]):.4f}**"
            if all("diffmusic_ul_raw" in r for r in rows)
            else "-"
        )
        lines.append(
            f"| **8-pt Mean** | **{np.mean([r['classic_rmusic']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['dM_phys']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['diffmusic_ul']['deg'] for r in rows]):.4f}** | "
            f"{ul_raw_mean} | "
            f"**{np.mean([r['diffmusic_slp']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['sbac_iter_nodil']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_rmspe']['deg'] for r in rows]):.4f}** | "
            f"**{np.mean([r['subnet_proj']['deg'] for r in rows]):.4f}** |"
        )

    lines.extend([
        "",
        "## 2. Calibration Sample-Size (`S_cal`) Sensitivity",
        "",
    ])
    if has_ft_scal:
        lines.append(
            "| eta [lambda] | S_cal | dM (nom.) | Diff-MUSIC (`L_UL+nodil`) | Diff-MUSIC (`L_SL,P`) | SubNet `rmspe` (ZS) | SubNet `rmspe` (FT) | SubNet `proj+WSD` (ZS) | SubNet `proj+WSD` (FT) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in srows:
            lines.append(
                f"| `{r['eta']:g}` | `{r['s_cal']}` | {r['dM_nom']['deg']:.4f} | "
                f"{r['diffmusic_ul']['deg']:.4f} | {r['diffmusic_slp']['deg']:.4f} | "
                f"{r['subnet_rmspe']['deg']:.4f} | {r['subnet_rmspe_ft']['deg']:.4f} | "
                f"{r['subnet_proj']['deg']:.4f} | **{r['subnet_proj_ft']['deg']:.4f}** |"
            )
    else:
        lines.append(
            "| eta [lambda] | S_cal | dM (nom.) | Diff-MUSIC (`L_UL+nodil`) | Diff-MUSIC (`L_SL,P`) | SubNet `proj+WSD` (ZS, 0 cal) | SBAC (`iter+nodil`, 0 cal) | `L_UL+nodil` pos RMSE (nodil) | `L_SL,P` pos RMSE (total) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in srows:
            lines.append(
                f"| `{r['eta']:g}` | `{r['s_cal']}` | {r['dM_nom']['deg']:.4f} | "
                f"{r['diffmusic_ul']['deg']:.4f} | {r['diffmusic_slp']['deg']:.4f} | "
                f"{r['subnet_proj']['deg']:.4f} | {r['sbac_iter_nodil']['deg']:.4f} | "
                f"{r['diffmusic_ul']['pos_rmse_nodil']:.4f} | {r['diffmusic_slp']['pos_rmse_centered']:.4f} |"
            )
    lines.extend([
        "",
        "> Note: Unconstrained `Diff-MUSIC (L_UL raw)` suffers from unsupervised aperture-dilation drift under Jain's Index (even at `eta=0`, reaching `7.462 deg`). Applying the strictly unsupervised zero-dilation gauge projection (`L_UL+nodil`) resolves this divergence.",
        "",
    ])
    md_path = Path(f"{out_prefix}.md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {md_path}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("slice1")
    p1.add_argument("--json", required=True)
    p1.add_argument("--out", default=str(FIG_DIR / "diff_music_slice1_snr_eta=0p05"))
    p2 = sub.add_parser("slice2")
    p2.add_argument("--json", required=True)
    p2.add_argument("--out", default=str(FIG_DIR / "diff_music_slice2_eta_sweep"))
    args = p.parse_args()
    if args.cmd == "slice1":
        plot_slice1(args.json, Path(args.out))
    else:
        plot_slice2(args.json, Path(args.out))


if __name__ == "__main__":
    main()
