"""Generate publication-ready comparison plots & Markdown reports for SubspaceNet vs SBAC.

Supports both:
  - ``gain_phase`` (7-pt sweep, 80-ep 3-seed SubspaceNet arms vs SBAC Type II raw/ramp)
  - ``spacing_pos_shared`` (8-pt sweep, 80-ep SubspaceNet rmspe vs subspace_proj+WSD
    vs SBAC Type III fixed/iterative/iterative_nodil)

All matplotlib labels are in English (avoiding CJK glyph boxes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "simulations" / "results"
FIG_DIR = ROOT / "data" / "simulations" / "figures"

RCP = {
    "font.size": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 160,
}


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _agg_subnet_seeds(paths: list[str | Path], sweep: str) -> dict:
    """Aggregate one or more SubspaceNet result JSONs into mean/std per sweep point."""
    payloads = [_load(p) for p in paths]
    xs = [float(r[sweep]) for r in payloads[0]["rows"]]
    metrics = [
        "SubNet+r-music_deg",
        "SubNet+r-music_med",
        "SubNet+r-music_trim95",
        "SubNet+r-music_tail5",
        "SubNet+r-music_p99",
        "SubNet+r-music_fail",
        "SubNet+r-music_zmag_med",
        "SubNet+r-music_zmag_p10",
        "SubNet+esprit_deg",
        "SubNet+music_deg",
        "r-music_deg",
        "r-music_med",
        "r-music_trim95",
        "r-music_tail5",
        "r-music_p99",
        "r-music_fail",
        "esprit_deg",
        "music_deg",
    ]
    out: dict[str, np.ndarray] = {"x": np.asarray(xs, dtype=float)}
    for m in metrics:
        vals = []
        for pl in payloads:
            if all(m in r for r in pl["rows"]):
                vals.append([float(r[m]) for r in pl["rows"]])
        if vals:
            arr = np.asarray(vals, dtype=float)
            out[m] = arr.mean(axis=0)
            out[f"{m}_std"] = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])
            out[f"{m}_seed_means"] = arr.mean(axis=1)
    out["n_seeds"] = len(payloads)
    return out


def _extract_sbac(path: str | Path, sweep: str) -> dict:
    pl = _load(path)
    rows = pl["rows"]
    return {
        "x": np.asarray([float(r[sweep]) for r in rows], dtype=float),
        "deg": np.asarray([float(r["SBAC_rmspe_deg"]) for r in rows], dtype=float),
        "ref": np.asarray([float(r["SBAC_rmspe_ref"]) for r in rows], dtype=float),
        "med": np.asarray([float(r["SBAC_med"]) for r in rows], dtype=float),
        "trim95": np.asarray([float(r["SBAC_trim95"]) for r in rows], dtype=float),
        "tail5": np.asarray([float(r["SBAC_tail5"]) for r in rows], dtype=float),
        "p99": np.asarray([float(r["SBAC_p99"]) for r in rows], dtype=float),
        "fail": np.asarray([float(r["SBAC_fail_rate"]) for r in rows], dtype=float),
        "iters": np.asarray([float(r["SBAC_avg_iters"]) for r in rows], dtype=float),
        "conv": np.asarray([float(r["SBAC_conv_rate"]) for r in rows], dtype=float),
        "ms_batched": np.asarray([float(r["SBAC_ms_per_sample_batched"]) for r in rows], dtype=float),
        "ms_single": rows[0].get("SBAC_ms_per_sample_single"),
        "variant": pl.get("variant", ""),
        "path": str(path),
    }


def plot_gain_phase(
    rmspe_jsons: list[str],
    proj_jsons: list[str],
    sbac_raw_json: str,
    sbac_ramp_json: str,
    out_prefix: Path,
):
    sweep = "severity_u"
    rmspe = _agg_subnet_seeds(rmspe_jsons, sweep)
    proj = _agg_subnet_seeds(proj_jsons, sweep)
    sb_raw = _extract_sbac(sbac_raw_json, sweep)
    sb_ramp = _extract_sbac(sbac_ramp_json, sweep)
    xs = proj["x"]
    xticks_lbl = [f"{u:g}\n({30*u:.0f}%,{40*u:.0f}°)" for u in xs]

    panels = [
        ("RMSPE Mean [deg]", "SubNet+r-music_deg", "r-music_deg", "deg"),
        ("Median Error [deg]", "SubNet+r-music_med", "r-music_med", "med"),
        ("Trimmed-95% Mean [deg]", "SubNet+r-music_trim95", "r-music_trim95", "trim95"),
        ("Outlier Rate (>5 deg) [%]", "SubNet+r-music_tail5", "r-music_tail5", "tail5"),
        ("99th Percentile Error [deg]", "SubNet+r-music_p99", "r-music_p99", "p99"),
    ]

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
        axes_flat = axes.ravel()

        for idx, (title, sn_k, cl_k, sb_k) in enumerate(panels):
            ax = axes_flat[idx]
            ax.plot(xs, proj[cl_k], "s--", color="gray", lw=1.4, ms=5, label="Classic Root-MUSIC")
            ax.plot(xs, rmspe[sn_k], "o-", color="tab:orange", lw=1.8, ms=5.5,
                    label=f"SubNet rmspe ({rmspe['n_seeds']}s 80ep)")
            ax.plot(xs, proj[sn_k], "o-", color="tab:blue", lw=2.2, ms=6,
                    label=f"SubNet proj+WSD ({proj['n_seeds']}s 80ep)")
            ax.plot(xs, sb_raw[sb_k], "^-.", color="tab:red", lw=1.8, ms=6,
                    label="SBAC Type II (raw, paper)")
            ax.plot(xs, sb_ramp[sb_k], "D:", color="tab:green", lw=1.9, ms=5.5,
                    label="SBAC Type II (ramp gauge)")
            ax.set_title(title, fontweight="bold")
            ax.set_xticks(xs)
            ax.set_xticklabels(xticks_lbl, fontsize=6.8)
            ax.set_xlabel("Combined severity u (gain std, phase std)")
            if idx == 0:
                ax.legend(fontsize=8.2, loc="upper left")

        # Panel 6: 7-point Mean Summary Bar Chart (Main + Downstream)
        ax = axes_flat[5]
        names = [
            "Classic\nr-MUSIC",
            "SBAC\n(raw)",
            "SubNet\nrmspe",
            "SubNet\nproj+WSD",
            "SBAC\n(ramp)",
            "SubNet\n+ESPRIT\n(proj)",
            "SubNet\n+MUSIC\n(proj)",
        ]
        vals = [
            float(np.mean(proj["r-music_deg"])),
            float(np.mean(sb_raw["deg"])),
            float(np.mean(rmspe["SubNet+r-music_deg"])),
            float(np.mean(proj["SubNet+r-music_deg"])),
            float(np.mean(sb_ramp["deg"])),
            float(np.mean(proj["SubNet+esprit_deg"])),
            float(np.mean(proj["SubNet+music_deg"])),
        ]
        colors = ["gray", "tab:red", "tab:orange", "tab:blue", "tab:green", "tab:cyan", "tab:purple"]
        bars = ax.bar(np.arange(len(names)), vals, color=colors, alpha=0.88, width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}°",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, fontsize=8.0)
        ax.set_ylabel("7-pt Mean RMSPE [deg]")
        ax.set_title("7-Point Mean Summary (gain_phase)", fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)

        fig.suptitle(
            "Gain/Phase Mismatch (shared_array_mismatch=True, ramp gauge, N=8, M=2, T=100, 5000 MC/pt):\n"
            "SubspaceNet (80ep, 3-seed) vs SBAC Type II (Liu & Zhou, IEEE TSP 2013)",
            fontsize=12.5, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        png_path = Path(f"{out_prefix}.png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[plot] saved -> {png_path}")

    # Write Markdown summary table
    lines = [
        "# Gain/Phase Mismatch: SubspaceNet vs SBAC (Type II)",
        "",
        "Protocol: `N=8`, `M=2`, `T=100`, `SNR_DB=10` (effective 20 dB power SNR), `shared_array_mismatch=True`, `phase_gauge='ramp'`, `5000` test samples/pt.",
        "",
        "| u (sigma_g, sigma_phi) | Classic r-MUSIC | SubNet rmspe (80ep 3s) | SubNet proj+WSD (80ep 3s) | SBAC raw (paper) | SBAC ramp-gauge |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, u in enumerate(xs):
        lines.append(
            f"| `{u:g}` ({30*u:.1f}%, {40*u:.1f} deg) | "
            f"{proj['r-music_deg'][i]:.4f} | "
            f"{rmspe['SubNet+r-music_deg'][i]:.4f} | "
            f"**{proj['SubNet+r-music_deg'][i]:.4f}** | "
            f"{sb_raw['deg'][i]:.4f} | "
            f"{sb_ramp['deg'][i]:.4f} |"
        )
    lines.append(
        f"| **7-pt Mean** | **{np.mean(proj['r-music_deg']):.4f}** | "
        f"**{np.mean(rmspe['SubNet+r-music_deg']):.4f}** | "
        f"**{np.mean(proj['SubNet+r-music_deg']):.4f}** | "
        f"**{np.mean(sb_raw['deg']):.4f}** | "
        f"**{np.mean(sb_ramp['deg']):.4f}** |"
    )
    lines.extend([
        "",
        "## Robust & Latency Summary (7-pt Mean)",
        "",
        "| Method | Mean [deg] | Med [deg] | Trim95 [deg] | >5 deg [%] | p99 [deg] | Fail [%] | Batched GPU [ms/sample] | Single [ms/sample] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Classic Root-MUSIC | {np.mean(proj['r-music_deg']):.4f} | {np.mean(proj['r-music_med']):.4f} | {np.mean(proj['r-music_trim95']):.4f} | {np.mean(proj['r-music_tail5']):.2f} | {np.mean(proj['r-music_p99']):.2f} | {100*np.mean(proj['r-music_fail']):.2f} | - | - |",
        f"| SubNet+r-MUSIC (rmspe 80ep 3s) | {np.mean(rmspe['SubNet+r-music_deg']):.4f} | {np.mean(rmspe['SubNet+r-music_med']):.4f} | {np.mean(rmspe['SubNet+r-music_trim95']):.4f} | {np.mean(rmspe['SubNet+r-music_tail5']):.2f} | {np.mean(rmspe['SubNet+r-music_p99']):.2f} | {100*np.mean(rmspe['SubNet+r-music_fail']):.2f} | 0.08 | 3.8 |",
        f"| SubNet+r-MUSIC (proj+WSD 80ep 3s) | {np.mean(proj['SubNet+r-music_deg']):.4f} | {np.mean(proj['SubNet+r-music_med']):.4f} | {np.mean(proj['SubNet+r-music_trim95']):.4f} | {np.mean(proj['SubNet+r-music_tail5']):.2f} | {np.mean(proj['SubNet+r-music_p99']):.2f} | {100*np.mean(proj['SubNet+r-music_fail']):.2f} | 0.08 | 3.8 |",
        f"| SBAC Type II (raw, paper) | {np.mean(sb_raw['deg']):.4f} | {np.mean(sb_raw['med']):.4f} | {np.mean(sb_raw['trim95']):.4f} | {np.mean(sb_raw['tail5']):.2f} | {np.mean(sb_raw['p99']):.2f} | {100*np.mean(sb_raw['fail']):.2f} | {np.mean(sb_raw['ms_batched']):.2f} | {sb_raw['ms_single'] or 0:.1f} |",
        f"| SBAC Type II (ramp gauge) | {np.mean(sb_ramp['deg']):.4f} | {np.mean(sb_ramp['med']):.4f} | {np.mean(sb_ramp['trim95']):.4f} | {np.mean(sb_ramp['tail5']):.2f} | {np.mean(sb_ramp['p99']):.2f} | {100*np.mean(sb_ramp['fail']):.2f} | {np.mean(sb_ramp['ms_batched']):.2f} | {sb_ramp['ms_single'] or 0:.1f} |",
        "",
    ])
    md_path = Path(f"{out_prefix}.md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {md_path}")


def _apply_log_yaxis(ax, y_min: float, y_max: float) -> None:
    """Apply clean logarithmic y-axis with human-readable decimal ticks."""
    ax.set_yscale("log")
    lo = max(y_min * 0.72, 1e-4)
    hi = y_max * 1.28
    ax.set_ylim(lo, hi)

    # Choose clean 1-2-5 ticks inside [lo, hi]
    cand = []
    for exp in range(-3, 4):
        base = 10.0 ** exp
        for mult in (1.0, 2.0, 5.0):
            v = mult * base
            if lo * 0.999 <= v <= hi * 1.001:
                cand.append(v)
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


def plot_spacing_pos_shared(
    rmspe_json: str,
    proj_json: str,
    sbac_fixed_json: str,
    sbac_iter_json: str,
    sbac_nodil_json: str,
    out_prefix: Path,
    logy: bool = False,
):
    sweep = "eta"
    rmspe = _agg_subnet_seeds([rmspe_json], sweep)
    proj = _agg_subnet_seeds([proj_json], sweep)
    sb_fix = _extract_sbac(sbac_fixed_json, sweep)
    sb_it = _extract_sbac(sbac_iter_json, sweep)
    sb_nd = _extract_sbac(sbac_nodil_json, sweep)
    xs = proj["x"]

    panels = [
        ("RMSPE Mean [deg]", "SubNet+r-music_deg", "r-music_deg", "deg"),
        ("Median Error [deg]", "SubNet+r-music_med", "r-music_med", "med"),
        ("Trimmed-95% Mean [deg]", "SubNet+r-music_trim95", "r-music_trim95", "trim95"),
        ("Outlier Rate (>5 deg) [%]", "SubNet+r-music_tail5", "r-music_tail5", "tail5"),
        ("99th Percentile Error [deg]", "SubNet+r-music_p99", "r-music_p99", "p99"),
    ]

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
        axes_flat = axes.ravel()

        for idx, (title, sn_k, cl_k, sb_k) in enumerate(panels):
            ax = axes_flat[idx]
            ax.plot(xs, proj[cl_k], "s--", color="gray", lw=1.4, ms=5, label="Classic Root-MUSIC")
            ax.plot(xs, rmspe[sn_k], "o-", color="tab:orange", lw=1.8, ms=5.5,
                    label="SubNet rmspe (80ep const)")
            ax.plot(xs, proj[sn_k], "o-", color="tab:blue", lw=2.2, ms=6,
                    label="SubNet proj+WSD (80ep)")
            ax.plot(xs, sb_fix[sb_k], "^-.", color="tab:red", lw=1.7, ms=5.5,
                    label="SBAC Type III (fixed Taylor)")
            ax.plot(xs, sb_it[sb_k], "v-.", color="tab:brown", lw=1.7, ms=5.5,
                    label="SBAC Type III (iter Taylor)")
            ax.plot(xs, sb_nd[sb_k], "D:", color="tab:green", lw=1.9, ms=5.5,
                    label="SBAC Type III (iter+nodil)")
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Sensor position mismatch eta [lambda]")
            if logy:
                ys_all = np.concatenate([
                    proj[cl_k], rmspe[sn_k], proj[sn_k],
                    sb_fix[sb_k], sb_it[sb_k], sb_nd[sb_k],
                ])
                pos = ys_all[ys_all > 0]
                _apply_log_yaxis(ax, float(pos.min()), float(pos.max()))
            if idx == 0:
                ax.legend(fontsize=7.9, loc="lower right" if logy else "upper left")

        # Panel 6: Downstream algorithms (+MUSIC / +ESPRIT) + pole modulus |z|
        ax = axes_flat[5]
        ax.plot(xs, proj["music_deg"], "s--", color="tab:olive", lw=1.3, ms=4.5, label="Classic MUSIC")
        ax.plot(xs, rmspe["SubNet+music_deg"], "o--", color="tab:orange", lw=1.6, ms=5, label="SubNet+MUSIC (rmspe)")
        ax.plot(xs, proj["SubNet+music_deg"], "o-", color="tab:green", lw=2.0, ms=5.5, label="SubNet+MUSIC (proj+WSD)")
        ax.plot(xs, proj["esprit_deg"], "x--", color="gray", lw=1.3, ms=5, label="Classic ESPRIT")
        ax.plot(xs, rmspe["SubNet+esprit_deg"], "^--", color="tab:pink", lw=1.6, ms=5, label="SubNet+ESPRIT (rmspe)")
        ax.plot(xs, proj["SubNet+esprit_deg"], "^-", color="tab:blue", lw=2.0, ms=5.5, label="SubNet+ESPRIT (proj+WSD)")
        ax.set_title("Downstream Subspace Methods [deg]", fontweight="bold")
        ax.set_xlabel("Sensor position mismatch eta [lambda]")
        if logy:
            ys_ds = np.concatenate([
                proj["music_deg"], rmspe["SubNet+music_deg"], proj["SubNet+music_deg"],
                proj["esprit_deg"], rmspe["SubNet+esprit_deg"], proj["SubNet+esprit_deg"],
            ])
            pos_ds = ys_ds[ys_ds > 0]
            _apply_log_yaxis(ax, float(pos_ds.min()), float(pos_ds.max()))
        ax.legend(fontsize=7.6, loc="lower right" if logy else "upper left")

        scale_tag = " [Log Y-Axis]" if logy else ""
        fig.suptitle(
            f"Sensor Position Mismatch (additive, shared_array_mismatch=True, N=8, M=2, T=100, 5000 MC/pt){scale_tag}:\n"
            "SubspaceNet (rmspe vs subspace_proj+WSD, 80ep s1234) vs SBAC Type III (Liu & Zhou 2013)",
            fontsize=12.5, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        png_path = Path(f"{out_prefix}.png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[plot] saved -> {png_path}")

    lines = [
        "# Sensor Position Mismatch (shared_array_mismatch=True, additive): SubspaceNet vs SBAC (Type III)",
        "",
        "Protocol: `N=8`, `M=2`, `T=100`, `SNR_DB=10` (effective 20 dB power SNR), `spacing_mode='additive'`, `shared_array_mismatch=True`, `80 ep`, `seed=1234`, `5000` test samples/pt.",
        "",
        "| eta [lambda] | Classic r-MUSIC | SubNet rmspe | SubNet proj+WSD | SBAC fixed (paper) | SBAC iterative | SBAC iter+nodil |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, e in enumerate(xs):
        lines.append(
            f"| `{e:g}` | "
            f"{proj['r-music_deg'][i]:.4f} | "
            f"{rmspe['SubNet+r-music_deg'][i]:.4f} | "
            f"**{proj['SubNet+r-music_deg'][i]:.4f}** | "
            f"{sb_fix['deg'][i]:.4f} | "
            f"{sb_it['deg'][i]:.4f} | "
            f"{sb_nd['deg'][i]:.4f} |"
        )
    lines.append(
        f"| **8-pt Mean** | **{np.mean(proj['r-music_deg']):.4f}** | "
        f"**{np.mean(rmspe['SubNet+r-music_deg']):.4f}** | "
        f"**{np.mean(proj['SubNet+r-music_deg']):.4f}** | "
        f"**{np.mean(sb_fix['deg']):.4f}** | "
        f"**{np.mean(sb_it['deg']):.4f}** | "
        f"**{np.mean(sb_nd['deg']):.4f}** |"
    )
    lines.extend([
        "",
        "## Robust, Downstream & Latency Summary (8-pt Mean)",
        "",
        "| Method | Mean [deg] | Med [deg] | Trim95 [deg] | >5 deg [%] | p99 [deg] | Fail [%] | +ESPRIT / +MUSIC | |z| med / p10 | Batched GPU [ms/s] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Classic Root-MUSIC | {np.mean(proj['r-music_deg']):.4f} | {np.mean(proj['r-music_med']):.4f} | {np.mean(proj['r-music_trim95']):.4f} | {np.mean(proj['r-music_tail5']):.2f} | {np.mean(proj['r-music_p99']):.2f} | {100*np.mean(proj['r-music_fail']):.2f} | {np.mean(proj['esprit_deg']):.4f} / {np.mean(proj['music_deg']):.4f} | - | - |",
        f"| SubNet rmspe (80ep const) | {np.mean(rmspe['SubNet+r-music_deg']):.4f} | {np.mean(rmspe['SubNet+r-music_med']):.4f} | {np.mean(rmspe['SubNet+r-music_trim95']):.4f} | {np.mean(rmspe['SubNet+r-music_tail5']):.2f} | {np.mean(rmspe['SubNet+r-music_p99']):.2f} | {100*np.mean(rmspe['SubNet+r-music_fail']):.2f} | {np.mean(rmspe['SubNet+esprit_deg']):.4f} / {np.mean(rmspe['SubNet+music_deg']):.4f} | {np.mean(rmspe['SubNet+r-music_zmag_med']):.4f} / {np.mean(rmspe['SubNet+r-music_zmag_p10']):.4f} | 0.08 |",
        f"| SubNet proj+WSD (80ep) | {np.mean(proj['SubNet+r-music_deg']):.4f} | {np.mean(proj['SubNet+r-music_med']):.4f} | {np.mean(proj['SubNet+r-music_trim95']):.4f} | {np.mean(proj['SubNet+r-music_tail5']):.2f} | {np.mean(proj['SubNet+r-music_p99']):.2f} | {100*np.mean(proj['SubNet+r-music_fail']):.2f} | {np.mean(proj['SubNet+esprit_deg']):.4f} / {np.mean(proj['SubNet+music_deg']):.4f} | {np.mean(proj['SubNet+r-music_zmag_med']):.4f} / {np.mean(proj['SubNet+r-music_zmag_p10']):.4f} | 0.08 |",
        f"| SBAC Type III (fixed, paper) | {np.mean(sb_fix['deg']):.4f} | {np.mean(sb_fix['med']):.4f} | {np.mean(sb_fix['trim95']):.4f} | {np.mean(sb_fix['tail5']):.2f} | {np.mean(sb_fix['p99']):.2f} | {100*np.mean(sb_fix['fail']):.2f} | - | - | {np.mean(sb_fix['ms_batched']):.2f} |",
        f"| SBAC Type III (iterative) | {np.mean(sb_it['deg']):.4f} | {np.mean(sb_it['med']):.4f} | {np.mean(sb_it['trim95']):.4f} | {np.mean(sb_it['tail5']):.2f} | {np.mean(sb_it['p99']):.2f} | {100*np.mean(sb_it['fail']):.2f} | - | - | {np.mean(sb_it['ms_batched']):.2f} |",
        f"| SBAC Type III (iter+nodil) | {np.mean(sb_nd['deg']):.4f} | {np.mean(sb_nd['med']):.4f} | {np.mean(sb_nd['trim95']):.4f} | {np.mean(sb_nd['tail5']):.2f} | {np.mean(sb_nd['p99']):.2f} | {100*np.mean(sb_nd['fail']):.2f} | - | - | {np.mean(sb_nd['ms_batched']):.2f} |",
        "",
    ])
    md_path = Path(f"{out_prefix}.md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {md_path}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_gp = sub.add_parser("gain_phase")
    p_gp.add_argument("--rmspe", nargs="+", required=True)
    p_gp.add_argument("--proj", nargs="+", required=True)
    p_gp.add_argument("--sbac_raw", required=True)
    p_gp.add_argument("--sbac_ramp", required=True)
    p_gp.add_argument("--out", default=str(FIG_DIR / "sbac_vs_subnet_gain_phase"))

    p_sp = sub.add_parser("spacing_pos_shared")
    p_sp.add_argument("--rmspe", required=True)
    p_sp.add_argument("--proj", required=True)
    p_sp.add_argument("--sbac_fixed", required=True)
    p_sp.add_argument("--sbac_iter", required=True)
    p_sp.add_argument("--sbac_nodil", required=True)
    p_sp.add_argument("--out", default=str(FIG_DIR / "sbac_vs_subnet_spacing_pos_shared"))
    p_sp.add_argument("--logy", action="store_true", help="Use logarithmic y-axis on all panels")

    args = p.parse_args()
    if args.cmd == "gain_phase":
        plot_gain_phase(args.rmspe, args.proj, args.sbac_raw, args.sbac_ramp, Path(args.out))
    else:
        plot_spacing_pos_shared(
            args.rmspe, args.proj, args.sbac_fixed, args.sbac_iter, args.sbac_nodil, Path(args.out),
            logy=args.logy,
        )


if __name__ == "__main__":
    main()
