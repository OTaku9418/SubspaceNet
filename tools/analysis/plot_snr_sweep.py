"""Plot SNR-RMSPE Mean curves & robust diagnostic panels for spacing_pos_shared.

Generates two clean English-labeled figures + a Markdown summary table:
  1. ``snr_sweep_main_spacing_pos_shared_eta=0p05.png``:
     Clean 2-panel side-by-side SNR vs RMSPE Mean [deg] (linear & log-y scale)
     comparing Classic Root-MUSIC, SubNet (rmspe & proj+WSD, both Matched-SNR
     and Single-Model Cross-SNR), and SBAC Type III (fixed & iterative_nodil).
  2. ``snr_sweep_diag_spacing_pos_shared_eta=0p05.png``:
     2x3 full diagnostic panel (RMSPE Mean, Median, Trim95, >5 deg Tail, p99,
     and Downstream +ESPRIT / +MUSIC).
  3. ``snr_sweep_spacing_pos_shared_eta=0p05.md``: Complete numeric tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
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


def generate_plots(
    subnet_json: str,
    sbac_fixed_json: str,
    sbac_nodil_json: str,
    cross_key: str,
    out_dir: Path,
):
    sn = _load(subnet_json)
    sb_fix = _load(sbac_fixed_json)
    sb_nd = _load(sbac_nodil_json)

    eta = float(sn["config"]["eta"])
    eta_tag = f"eta={eta:g}".replace(".", "p")
    m_rows = sn["matched"]
    c_rows = sn["cross"][cross_key]
    f_rows = sb_fix["rows"]
    n_rows = sb_nd["rows"]

    snrs = _arr(m_rows, lambda r: r["power_snr_db"])
    train_snr_lbl = cross_key.replace("train_", "").replace("dB", " dB")

    # Sanity check x-axis alignment
    np.testing.assert_allclose(snrs, _arr(c_rows, lambda r: r["power_snr_db"]))
    np.testing.assert_allclose(snrs, _arr(f_rows, lambda r: r["power_snr_db"]))
    np.testing.assert_allclose(snrs, _arr(n_rows, lambda r: r["power_snr_db"]))

    # --- Figure 1: Primary SNR-RMSPE Mean curves (Linear + Log-y) ---
    y_cls = _arr(m_rows, lambda r: r["classic"]["r-music"]["deg"])
    y_rm_m = _arr(m_rows, lambda r: r["rmspe_matched"]["r-music"]["deg"])
    y_pr_m = _arr(m_rows, lambda r: r["proj_matched"]["r-music"]["deg"])
    y_rm_c = _arr(c_rows, lambda r: r["rmspe_cross"]["r-music"]["deg"])
    y_pr_c = _arr(c_rows, lambda r: r["proj_cross"]["r-music"]["deg"])
    y_sb_f = _arr(f_rows, lambda r: r["SBAC_rmspe_deg"])
    y_sb_n = _arr(n_rows, lambda r: r["SBAC_rmspe_deg"])

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))
        for ax, use_log in zip(axes, (False, True)):
            ax.plot(snrs, y_cls, "s:", color="gray", lw=1.5, ms=5.5, label="Classic Root-MUSIC")
            ax.plot(snrs, y_rm_m, "o-", color="tab:orange", lw=2.0, ms=6, label="SubNet rmspe (matched SNR)")
            ax.plot(snrs, y_pr_m, "o-", color="tab:blue", lw=2.4, ms=6.5, label="SubNet proj+WSD (matched SNR)")
            ax.plot(snrs, y_rm_c, "o--", color="tab:orange", lw=1.5, ms=5, alpha=0.75,
                    label=f"SubNet rmspe (single @{train_snr_lbl})")
            ax.plot(snrs, y_pr_c, "o--", color="tab:blue", lw=1.7, ms=5.5, alpha=0.80,
                    label=f"SubNet proj+WSD (single @{train_snr_lbl})")
            ax.plot(snrs, y_sb_f, "^-.", color="tab:red", lw=1.9, ms=6, label="SBAC Type III (fixed, paper)")
            ax.plot(snrs, y_sb_n, "D-.", color="tab:green", lw=1.9, ms=5.5, label="SBAC Type III (iter+nodil)")

            ax.set_xticks(snrs)
            ax.set_xlabel("Actual Power SNR [dB]  (repo params.snr = SNR / 2)")
            ax.set_ylabel("RMSPE Mean [deg]")
            if use_log:
                ax.set_yscale("log")
                ax.set_title("SNR vs RMSPE Mean (Log Scale)", fontweight="bold")
            else:
                ax.set_title("SNR vs RMSPE Mean (Linear Scale)", fontweight="bold")
            ax.legend(fontsize=8.3, loc="upper right")

        fig.suptitle(
            f"SNR Sweep on spacing_pos_shared (eta={eta:g} lambda, additive, shared=True, N=8, M=2, T=100, 5000 MC/pt)\n"
            f"SubspaceNet (rmspe vs subspace_proj+WSD, 80ep s1234) vs SBAC Type III (Liu & Zhou 2013)",
            fontsize=11.8, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.91])
        out_dir.mkdir(parents=True, exist_ok=True)
        p_main = out_dir / f"snr_sweep_main_spacing_pos_shared_{eta_tag}_{cross_key}.png"
        fig.savefig(p_main)
        plt.close(fig)
        print(f"[plot] saved -> {p_main}")

    # --- Figure 2: 2x3 Full Diagnostics ---
    diag_specs = [
        ("RMSPE Mean [deg]", "deg", "SBAC_rmspe_deg", True),
        ("Median Error [deg]", "med", "SBAC_med", True),
        ("Trimmed-95% Mean [deg]", "trim95", "SBAC_trim95", True),
        ("Outlier Rate (>5 deg) [%]", "tail5", "SBAC_tail5", False),
        ("99th Percentile Error [deg]", "p99", "SBAC_p99", False),
    ]
    with plt.rc_context(RCP):
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
        axes_f = axes.ravel()
        for idx, (title, sn_k, sb_k, logy) in enumerate(diag_specs):
            ax = axes_f[idx]
            ax.plot(snrs, _arr(m_rows, lambda r, k=sn_k: r["classic"]["r-music"][k]),
                    "s:", color="gray", lw=1.4, ms=5, label="Classic Root-MUSIC")
            ax.plot(snrs, _arr(m_rows, lambda r, k=sn_k: r["rmspe_matched"]["r-music"][k]),
                    "o-", color="tab:orange", lw=1.9, ms=5.5, label="SubNet rmspe (matched)")
            ax.plot(snrs, _arr(m_rows, lambda r, k=sn_k: r["proj_matched"]["r-music"][k]),
                    "o-", color="tab:blue", lw=2.3, ms=6, label="SubNet proj+WSD (matched)")
            ax.plot(snrs, _arr(c_rows, lambda r, k=sn_k: r["rmspe_cross"]["r-music"][k]),
                    "o--", color="tab:orange", lw=1.4, ms=4.5, alpha=0.72,
                    label=f"SubNet rmspe (@{train_snr_lbl})")
            ax.plot(snrs, _arr(c_rows, lambda r, k=sn_k: r["proj_cross"]["r-music"][k]),
                    "o--", color="tab:blue", lw=1.6, ms=5, alpha=0.78,
                    label=f"SubNet proj+WSD (@{train_snr_lbl})")
            ax.plot(snrs, _arr(f_rows, lambda r, k=sb_k: r[k]),
                    "^-.", color="tab:red", lw=1.7, ms=5.5, label="SBAC (fixed)")
            ax.plot(snrs, _arr(n_rows, lambda r, k=sb_k: r[k]),
                    "D-.", color="tab:green", lw=1.7, ms=5, label="SBAC (iter+nodil)")
            ax.set_xticks(snrs)
            ax.set_xlabel("Actual Power SNR [dB]")
            ax.set_title(title, fontweight="bold")
            if logy:
                ax.set_yscale("log")
            if idx == 0:
                ax.legend(fontsize=7.6, loc="upper right")

        # Panel 6: Downstream +ESPRIT and +MUSIC (Matched-SNR)
        ax = axes_f[5]
        ax.plot(snrs, _arr(m_rows, lambda r: r["classic"]["esprit"]["deg"]),
                "x:", color="gray", lw=1.3, ms=5, label="Classic ESPRIT")
        ax.plot(snrs, _arr(m_rows, lambda r: r["rmspe_matched"]["esprit"]["deg"]),
                "^--", color="tab:orange", lw=1.6, ms=5, label="SubNet+ESPRIT (rmspe)")
        ax.plot(snrs, _arr(m_rows, lambda r: r["proj_matched"]["esprit"]["deg"]),
                "^-", color="tab:blue", lw=2.1, ms=5.5, label="SubNet+ESPRIT (proj+WSD)")
        ax.plot(snrs, _arr(m_rows, lambda r: r["classic"]["music"]["deg"]),
                "s:", color="tab:olive", lw=1.3, ms=4.5, label="Classic MUSIC")
        ax.plot(snrs, _arr(m_rows, lambda r: r["rmspe_matched"]["music"]["deg"]),
                "o--", color="tab:pink", lw=1.6, ms=5, label="SubNet+MUSIC (rmspe)")
        ax.plot(snrs, _arr(m_rows, lambda r: r["proj_matched"]["music"]["deg"]),
                "o-", color="tab:green", lw=2.1, ms=5.5, label="SubNet+MUSIC (proj+WSD)")
        ax.set_xticks(snrs)
        ax.set_xlabel("Actual Power SNR [dB]")
        ax.set_yscale("log")
        ax.set_title("Downstream Subspace Methods (Matched SNR)", fontweight="bold")
        ax.legend(fontsize=7.6, loc="upper right")

        fig.suptitle(
            f"SNR Sweep Full Diagnostics — spacing_pos_shared (eta={eta:g} lambda, shared=True, 5000 MC/pt)",
            fontsize=12.5, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p_diag = out_dir / f"snr_sweep_diag_spacing_pos_shared_{eta_tag}_{cross_key}.png"
        fig.savefig(p_diag)
        plt.close(fig)
        print(f"[plot] saved -> {p_diag}")

    # --- Markdown Report ---
    lines = [
        f"# SNR Sweep on `spacing_pos_shared` (`eta = {eta:g} lambda`, `shared_array_mismatch=True`)",
        "",
        "Protocol: `N=8`, `M=2`, `T=100`, `spacing_mode='additive'`, `shared_array_mismatch=True`, `80 ep`, `seed=1234`, `5000` test samples/SNR.",
        "Note: `power_snr_db = 2 * params.snr` (since `src/signal_creation.py` scales signal amplitude by `10**(params.snr/10)`).",
        "",
        f"## 1. RMSPE Mean [deg] across Power SNR (`single` trained at `{train_snr_lbl}`)",
        "",
        f"| Power SNR [dB] (`params.snr`) | Classic r-MUSIC | SubNet `rmspe` (matched) | SubNet `proj+WSD` (matched) | SubNet `rmspe` (@{train_snr_lbl}) | SubNet `proj+WSD` (@{train_snr_lbl}) | SBAC `fixed` | SBAC `iter+nodil` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, s in enumerate(snrs):
        lines.append(
            f"| `{s:g}` (`{s/2:g}`) | {y_cls[i]:.4f} | {y_rm_m[i]:.4f} | **{y_pr_m[i]:.4f}** | "
            f"{y_rm_c[i]:.4f} | {y_pr_c[i]:.4f} | {y_sb_f[i]:.4f} | {y_sb_n[i]:.4f} |"
        )
    lines.append(
        f"| **6-SNR Mean** | **{np.mean(y_cls):.4f}** | **{np.mean(y_rm_m):.4f}** | "
        f"**{np.mean(y_pr_m):.4f}** | **{np.mean(y_rm_c):.4f}** | **{np.mean(y_pr_c):.4f}** | "
        f"**{np.mean(y_sb_f):.4f}** | **{np.mean(y_sb_n):.4f}** |"
    )

    # Also include all cross-SNR keys if more than one mid-SNR was evaluated
    if len(sn["cross"]) > 1:
        lines.extend(["", "## 2. Cross-SNR Mid-Point Comparison (RMSPE Mean [deg])", ""])
        hdr = "| Power SNR [dB] |" + "".join(
            f" rmspe ({k}) | proj+WSD ({k}) |" for k in sn["cross"]
        )
        sep = "|---|" + " ---:| ---:|" * len(sn["cross"])
        lines.extend([hdr, sep])
        for i, s in enumerate(snrs):
            row_str = f"| `{s:g}` |"
            for k, rlist in sn["cross"].items():
                row_str += f" {rlist[i]['rmspe_cross']['r-music']['deg']:.4f} | {rlist[i]['proj_cross']['r-music']['deg']:.4f} |"
            lines.append(row_str)
        mean_str = "| **6-SNR Mean** |"
        for k, rlist in sn["cross"].items():
            mr = np.mean([r["rmspe_cross"]["r-music"]["deg"] for r in rlist])
            mp = np.mean([r["proj_cross"]["r-music"]["deg"] for r in rlist])
            mean_str += f" **{mr:.4f}** | **{mp:.4f}** |"
        lines.append(mean_str)

    # Downstream + |z| table
    lines.extend([
        "",
        "## 3. Matched-SNR Robust Metrics, Pole Radius `|z|`, and Downstream Algorithms (6-SNR Mean)",
        "",
        "| Method | Mean [deg] | Med [deg] | Trim95 [deg] | >5 deg [%] | p99 [deg] | Fail [%] | +ESPRIT / +MUSIC | |z| med / p10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Classic | {np.mean(y_cls):.4f} | {np.mean(_arr(m_rows, lambda r: r['classic']['r-music']['med'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['classic']['r-music']['trim95'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['classic']['r-music']['tail5'])):.2f} | {np.mean(_arr(m_rows, lambda r: r['classic']['r-music']['p99'])):.2f} | {100*np.mean(_arr(m_rows, lambda r: r['classic']['r-music']['fail'])):.2f} | {np.mean(_arr(m_rows, lambda r: r['classic']['esprit']['deg'])):.4f} / {np.mean(_arr(m_rows, lambda r: r['classic']['music']['deg'])):.4f} | - |",
        f"| SubNet `rmspe` (matched) | {np.mean(y_rm_m):.4f} | {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['r-music']['med'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['r-music']['trim95'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['r-music']['tail5'])):.2f} | {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['r-music']['p99'])):.2f} | {100*np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['r-music']['fail'])):.2f} | {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['esprit']['deg'])):.4f} / {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['music']['deg'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['r-music']['zmag_med'])):.4f} / {np.mean(_arr(m_rows, lambda r: r['rmspe_matched']['r-music']['zmag_p10'])):.4f} |",
        f"| SubNet `proj+WSD` (matched) | {np.mean(y_pr_m):.4f} | {np.mean(_arr(m_rows, lambda r: r['proj_matched']['r-music']['med'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['proj_matched']['r-music']['trim95'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['proj_matched']['r-music']['tail5'])):.2f} | {np.mean(_arr(m_rows, lambda r: r['proj_matched']['r-music']['p99'])):.2f} | {100*np.mean(_arr(m_rows, lambda r: r['proj_matched']['r-music']['fail'])):.2f} | {np.mean(_arr(m_rows, lambda r: r['proj_matched']['esprit']['deg'])):.4f} / {np.mean(_arr(m_rows, lambda r: r['proj_matched']['music']['deg'])):.4f} | {np.mean(_arr(m_rows, lambda r: r['proj_matched']['r-music']['zmag_med'])):.4f} / {np.mean(_arr(m_rows, lambda r: r['proj_matched']['r-music']['zmag_p10'])):.4f} |",
        f"| SubNet `rmspe` (@{train_snr_lbl}) | {np.mean(y_rm_c):.4f} | {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['r-music']['med'])):.4f} | {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['r-music']['trim95'])):.4f} | {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['r-music']['tail5'])):.2f} | {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['r-music']['p99'])):.2f} | {100*np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['r-music']['fail'])):.2f} | {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['esprit']['deg'])):.4f} / {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['music']['deg'])):.4f} | {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['r-music']['zmag_med'])):.4f} / {np.mean(_arr(c_rows, lambda r: r['rmspe_cross']['r-music']['zmag_p10'])):.4f} |",
        f"| SubNet `proj+WSD` (@{train_snr_lbl}) | {np.mean(y_pr_c):.4f} | {np.mean(_arr(c_rows, lambda r: r['proj_cross']['r-music']['med'])):.4f} | {np.mean(_arr(c_rows, lambda r: r['proj_cross']['r-music']['trim95'])):.4f} | {np.mean(_arr(c_rows, lambda r: r['proj_cross']['r-music']['tail5'])):.2f} | {np.mean(_arr(c_rows, lambda r: r['proj_cross']['r-music']['p99'])):.2f} | {100*np.mean(_arr(c_rows, lambda r: r['proj_cross']['r-music']['fail'])):.2f} | {np.mean(_arr(c_rows, lambda r: r['proj_cross']['esprit']['deg'])):.4f} / {np.mean(_arr(c_rows, lambda r: r['proj_cross']['music']['deg'])):.4f} | {np.mean(_arr(c_rows, lambda r: r['proj_cross']['r-music']['zmag_med'])):.4f} / {np.mean(_arr(c_rows, lambda r: r['proj_cross']['r-music']['zmag_p10'])):.4f} |",
        f"| SBAC Type III `fixed` | {np.mean(y_sb_f):.4f} | {np.mean(_arr(f_rows, lambda r: r['SBAC_med'])):.4f} | {np.mean(_arr(f_rows, lambda r: r['SBAC_trim95'])):.4f} | {np.mean(_arr(f_rows, lambda r: r['SBAC_tail5'])):.2f} | {np.mean(_arr(f_rows, lambda r: r['SBAC_p99'])):.2f} | {100*np.mean(_arr(f_rows, lambda r: r['SBAC_fail_rate'])):.2f} | - | - |",
        f"| SBAC Type III `iter+nodil` | {np.mean(y_sb_n):.4f} | {np.mean(_arr(n_rows, lambda r: r['SBAC_med'])):.4f} | {np.mean(_arr(n_rows, lambda r: r['SBAC_trim95'])):.4f} | {np.mean(_arr(n_rows, lambda r: r['SBAC_tail5'])):.2f} | {np.mean(_arr(n_rows, lambda r: r['SBAC_p99'])):.2f} | {100*np.mean(_arr(n_rows, lambda r: r['SBAC_fail_rate'])):.2f} | - | - |",
        "",
    ])
    p_md = out_dir / f"snr_sweep_spacing_pos_shared_{eta_tag}_{cross_key}.md"
    p_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {p_md}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subnet", required=True)
    p.add_argument("--sbac_fixed", required=True)
    p.add_argument("--sbac_nodil", required=True)
    p.add_argument("--cross_key", default="train_5dB",
                   help="Which mid-SNR cross-eval key to plot in main figure (e.g. train_5dB or train_10dB)")
    p.add_argument("--out_dir", default=str(FIG_DIR))
    args = p.parse_args()
    generate_plots(args.subnet, args.sbac_fixed, args.sbac_nodil, args.cross_key, Path(args.out_dir))


if __name__ == "__main__":
    main()
