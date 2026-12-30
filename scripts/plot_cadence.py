"""Render the published panels from the distributed data."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
DATA = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path.cwd()
def find_contrast(boot_cohort: dict, left: str, right: str, pop: str = "all_eligible") -> tuple[float, float, float]:
    # In african_gpu_bootstrap_contrasts.json, statistic is NLL(left) - NLL(right).
    # Held-out log-score gain of model A over model B = NLL(B) - NLL(A)!
    block = boot_cohort[pop]["contrasts"]
    for item in block:
        if item["left"] == left and item["right"] == right:
            # NLL(left) - NLL(right) -> logscore(left) - logscore(right) = -(mean), [-hi95, -lo95]
            return -float(item["mean"]), -float(item["hi95"]), -float(item["lo95"])
        if item["left"] == right and item["right"] == left:
            return float(item["mean"]), float(item["lo95"]), float(item["hi95"])
    raise KeyError(f"Contrast ({left}, {right}) not found in {pop}")


WIDTH_MM = 159.20
HEIGHT_MM = 154.00
FONT = "Times New Roman"

C_NAVY = "#091A32"      # L_gray ~0.088
C_CRIMSON = "#C81E3A"   # L_gray ~0.285
C_AZURE = "#2E86C1"     # L_gray ~0.460
C_AMBER = "#E68A00"     # L_gray ~0.565
C_ZERO = "#D2D9E2"
C_CHARCOAL = "#2B303A"
C_GRID = "#EDF2F7"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": C_CHARCOAL,
    "axes.linewidth": 0.70,
    "axes.labelcolor": "#1E242B",
    "xtick.color": C_CHARCOAL,
    "ytick.color": C_CHARCOAL,
    "xtick.major.width": 0.70,
    "ytick.major.width": 0.70,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TAG_COORDS = [
    ("a", 0.008, 0.974),
    ("b", 0.558, 0.974),
    ("c", 0.008, 0.456),
    ("d", 0.558, 0.456),
]


def bootstrap_ci(vals: np.ndarray, seed: int = 20261229, iters: int = 10000) -> tuple[float, float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0.0, 0.0, 0.0
    m = float(v.mean())
    if len(v) == 1:
        return m, m, m
    rng = np.random.default_rng(seed)
    # Reproduce the training script's animal multiplicities and percentile limits.
    idx = rng.integers(len(v), size=(iters, len(v)))
    counts = np.zeros((iters, len(v)), dtype="i4")
    np.add.at(counts, (np.arange(iters)[:, None], idx), 1)
    lo, hi = np.quantile(counts @ v / len(v), [0.025, 0.975])
    return m, float(lo), float(hi)


def mean_se(vals: np.ndarray) -> tuple[float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) <= 1:
        return (float(v.mean()) if len(v) else 0.0), 0.0
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def render(results_dir: Path | None = None) -> None:
    res_dir = results_dir or DATA
    anim_csv = res_dir / "african_gpu_animal_summary.csv"
    coh_csv = res_dir / "african_gpu_cohort_summary.csv"
    hor_csv = res_dir / "african_gpu_horizon_k_curve.csv"
    if not (anim_csv.is_file() and coh_csv.is_file() and hor_csv.is_file()):
        raise FileNotFoundError(f"Full GPU outputs not yet present at {res_dir}")

    scores_cpu = pd.read_csv(DATA / "african_cpu_outer_animal_all_scores.csv")
    matched_units = pd.read_json(DATA / "african_cpu_matched_curve_units.json", typ="series").to_dict()
    pooled_cpu = scores_cpu[(scores_cpu["status"] == "primary") & (scores_cpu["stratum"] == "pooled")].copy()

    boot = json.loads((res_dir / "african_gpu_bootstrap_contrasts.json").read_text(encoding="utf-8"))["cohorts"]
    gpu_anim = pd.read_csv(anim_csv, float_precision="round_trip")
    gpu_coh = pd.read_csv(coh_csv).set_index("cohort")
    gpu_k = pd.read_csv(hor_csv)

    # Compute held-out log-likelihood gains (lower NLL = higher log-score)
    gpu_anim["unit"] = gpu_anim["source"].astype(str) + "|" + gpu_anim["animal_id"].astype(str)
    gpu_anim["tcn_minus_rot_past31_nats"] = gpu_anim["M_tcn_seq32_rot_past31"] - gpu_anim["M_tcn_seq32"]
    gpu_anim["tcn_minus_rot_full_nats"] = gpu_anim["M_tcn_seq32_rot_full"] - gpu_anim["M_tcn_seq32"]
    gpu_anim["tcn_minus_clamp4_nats"] = gpu_anim["M_tcn_seq32_clamp4"] - gpu_anim["M_tcn_seq32"]

    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="#FFFFFF")
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.188, right=0.982, top=0.895, bottom=0.078,
        wspace=0.34, hspace=0.46,
        width_ratios=[1.02, 1.06],
        height_ratios=[1.08, 0.96],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    ledger_rows = []

    # -------- Panel a: Same-animal bimodal cadence scaling (16 s -> 3 h) --------
    ax_a.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_a.axvline(5.0, color=C_ZERO, linestyle=":", linewidth=0.55, zorder=1)
    ax_a.axvline(20.0, color=C_ZERO, linestyle=":", linewidth=0.55, zorder=1)
    ax_a.grid(True, color=C_GRID, linewidth=0.42, zorder=0)

    curve_specs = [
        ("MARA_HYENA", "Hyena (1 Hz)", C_CRIMSON, "o", "-"),
        ("MPALA_BABOON", "Baboon (1 Hz)", C_AZURE, "s", "-"),
        ("GNP_KUDU", "Kudu (3m–1h)", C_AMBER, "^", "-"),
        ("GNP_ELEPHANT", "Elephant (15m–3h)", C_NAVY, "D", "--"),
    ]
    for src, lbl, col, mk, ls in curve_specs:
        units_keep = set(matched_units.get(src, []))
        sub = pooled_cpu[(pooled_cpu["source"] == src) & (pooled_cpu["unit"].isin(units_keep))]
        dts = sorted(sub["dt"].unique())
        xs, means, ses = [], [], []
        for dt_val in dts:
            vals = sub[sub["dt"] == dt_val]["aligned_minus_mlp_nats"].values
            mu, se = mean_se(vals)
            xs.append(dt_val / 60.0)
            means.append(mu)
            ses.append(se)
            ledger_rows.append(dict(fig="Fig2", panel="a", item=f"{src}_{dt_val}s", series=lbl, mean=mu, lo=mu - se, hi=mu + se))
        xs = np.array(xs)
        means = np.array(means)
        ses = np.array(ses)
        ax_a.fill_between(xs, means - ses, means + ses, color=col, alpha=0.15, linewidth=0.0, zorder=2)
        ax_a.plot(xs, means, color=col, linestyle=ls, linewidth=1.30, marker=mk, markersize=3.4,
                  markerfacecolor=col, markeredgecolor=col, markeredgewidth=0.80, label=lbl, zorder=3)

    ax_a.set_xscale("log")
    ax_a.set_xticks([16.0 / 60.0, 1.0, 5.0, 20.0, 60.0, 180.0])
    ax_a.set_xticklabels(["16s", "1m", "5m", "20m", "1h", "3h"], fontsize=7.5)
    ax_a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_a.tick_params(axis="y", labelsize=7.9)
    ax_a.set_xlabel("Sampling interval (log scale)", fontsize=8.6, labelpad=2.5)
    ax_a.set_ylabel("TCN − Instant MLP (nats)", fontsize=8.5, labelpad=2.5)
    ax_a.set_title("Bimodal cadence & dead zone", fontsize=9.1, pad=23.0, loc="left")
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=2, frameon=False,
        fontsize=6.9, handlelength=1.25, handletextpad=0.25, columnspacing=0.65,
        labelspacing=0.20, borderaxespad=0.0,
    )

    # -------- Panel b: Width-128 GPU 1D-TCN vs Causal Transformer across aerial + high-res African cohorts --------
    b_targets = [
        ("TOLEDO_16S", "Hula bat (16 s)"),
        ("MARA_HYENA_16S", "Mara hyena (16 s)"),
        ("MARA_HYENA_1MIN", "Mara hyena (1 m)"),
        ("MARA_HYENA_5MIN", "Mara hyena (5 m)"),
        ("MPALA_BABOON_16S", "Mpala baboon (16 s)"),
        ("MPALA_BABOON_1MIN", "Mpala baboon (1 m)"),
        ("MPALA_BABOON_30MIN", "Mpala baboon (30 m)"),
        ("KENYA_HYENA_5MIN", "Kenya hyena (5 m)"),
        ("GNP_KUDU_3MIN", "GNP kudu (3 m)"),
        ("GNP_BUSHBUCK_3MIN", "GNP bushbuck (3 m)"),
    ]
    yb = np.arange(len(b_targets))[::-1]
    ax_b.axvline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_b.grid(axis="x", color=C_GRID, linewidth=0.42, zorder=0)

    tcn_ms, tr_ms = [], []
    for idx_b, (ckey, clbl) in enumerate(b_targets):
        yp = yb[idx_b]
        if ckey == "TOLEDO_16S":
            ref = pd.read_csv(DATA / "figure_source_ledgers/Fig1_source_ledger.csv")
            values = ref[ref["item"]=="Hula bat 16 s (132)"][["mean","ci_low","ci_high"]].to_numpy()
            (m_tcn,l_tcn,h_tcn),(m_tr,l_tr,h_tr) = values
        else:
            m_tcn, l_tcn, h_tcn = find_contrast(boot[ckey], "M_tcn_seq32", "M_mlp_instant", pop="all_eligible")
            m_tr, l_tr, h_tr = find_contrast(boot[ckey], "M_transformer_seq32", "M_mlp_instant", pop="all_eligible")
        ax_b.plot([l_tcn, h_tcn], [yp + 0.15, yp + 0.15], color=C_NAVY, linewidth=0.90, zorder=2)
        ax_b.plot([l_tr, h_tr], [yp - 0.15, yp - 0.15], color=C_AZURE, linewidth=0.90, zorder=2)
        tcn_ms.append(m_tcn)
        tr_ms.append(m_tr)
        ledger_rows.append(dict(fig="Fig2", panel="b", item=ckey, series="TCN-MLP", mean=m_tcn, lo=l_tcn, hi=h_tcn))
        ledger_rows.append(dict(fig="Fig2", panel="b", item=ckey, series="Trans-MLP", mean=m_tr, lo=l_tr, hi=h_tr))

    ax_b.plot(tcn_ms, yb + 0.15, linestyle="none", marker="o", markersize=3.4,
              markerfacecolor=C_NAVY, markeredgecolor=C_NAVY, markeredgewidth=0.80, label="1D-TCN (161k)", zorder=3)
    ax_b.plot(tr_ms, yb - 0.15, linestyle="none", marker="s", markersize=3.2,
              markerfacecolor=C_AZURE, markeredgecolor=C_AZURE, markeredgewidth=0.80, label="Transformer (205k)", zorder=3)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl in b_targets], fontsize=7.0)
    ax_b.tick_params(axis="x", labelsize=7.8)
    ax_b.tick_params(axis="y", length=2.0, pad=1.8)
    ax_b.set_xlabel("Gain over Instant MLP (nats)", fontsize=8.6, labelpad=2.5)
    ax_b.set_title("GPU TCN vs. Transformer", fontsize=9.1, pad=16.0, loc="left")
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=2, frameon=False,
        fontsize=6.9, handletextpad=0.22, columnspacing=0.60, borderaxespad=0.0,
    )

    # -------- Panel c: Pure-past rotation (rot_past31) vs full rotation (rot_full) & >4-step Clamp --------
    c_regimes = [
        ("Sub-min\n(16s–1m)", gpu_anim[gpu_anim["dt_seconds"] <= 60]),
        ("3–5 min\n(high-res)", gpu_anim[gpu_anim["dt_seconds"].between(180, 300)]),
        ("15 min\n(dead zone)", gpu_anim[gpu_anim["dt_seconds"] == 900]),
        ("30m–1h\n(macro loop)", gpu_anim[gpu_anim["dt_seconds"] >= 1800]),
    ]
    xc = np.arange(len(c_regimes))
    ax_c.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_c.grid(axis="y", color=C_GRID, linewidth=0.42, zorder=0)

    c_series = [
        ("tcn_minus_rot_past31_nats", "Past-31 rot.", C_NAVY, "o", -0.22, True),
        ("tcn_minus_rot_full_nats", "Full-32 rot.", C_CRIMSON, "D", 0.0, False),
        ("tcn_minus_clamp4_nats", ">4-Clamp", C_AMBER, "s", 0.22, True),
    ]
    for col_k, slbl, col, mk, off, solid in c_series:
        ms, ls, hs = [], [], []
        for rlbl, rdf in c_regimes:
            vals = rdf.groupby("unit")[col_k].mean().values
            mu, lo, hi = bootstrap_ci(vals)
            ms.append(mu)
            ls.append(lo)
            hs.append(hi)
            ledger_rows.append(dict(fig="Fig2", panel="c", item=rlbl.replace("\n", " "), series=slbl, mean=mu, lo=lo, hi=hi))
        for x0, l0, h0 in zip(xc + off, ls, hs):
            ax_c.plot([x0, x0], [l0, h0], color=col, linewidth=0.95, zorder=2)
        ax_c.plot(xc + off, ms, linestyle="none", marker=mk, markersize=3.7,
                  markerfacecolor=col if solid else "#FFFFFF", markeredgecolor=col,
                  markeredgewidth=0.85, label=slbl, zorder=3)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([r[0] for r in c_regimes], fontsize=7.3)
    ax_c.tick_params(axis="y", labelsize=7.9)
    ax_c.set_ylabel("Aligned − perturbed (nats)", fontsize=8.5, labelpad=2.5)
    ax_c.set_xlabel("GPU temporal regime", fontsize=8.6, labelpad=2.5)
    ax_c.set_title("Origin-fixed past-31 surgery", fontsize=9.1, pad=16.0, loc="left")
    ax_c.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3, frameon=False,
        fontsize=6.8, handletextpad=0.18, columnspacing=0.45, borderaxespad=0.0,
    )

    # -------- Panel d: Horizon profile K = 1, 2, 4, 8, 16, 32 --------
    ax_d.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_d.grid(True, color=C_GRID, linewidth=0.42, zorder=0)

    k_specs = [
        ("MARA_HYENA_16S", "Hyena 16 s", C_CRIMSON, "o", "-"),
        ("MPALA_BABOON_16S", "Baboon 16 s", C_AZURE, "s", "-"),
        ("MPALA_BABOON_30MIN", "Baboon 30 m", C_NAVY, "D", "--"),
    ]
    ks_vals = [1, 2, 4, 8, 16, 32]
    kx = np.arange(len(ks_vals))
    for ckey, clbl, col, mk, ls in k_specs:
        sub_k = gpu_k[(gpu_k["cohort"] == ckey) & (gpu_k["model"] == "M_tcn_seq32")].sort_values("K")
        if len(sub_k) == 0:
            continue
        mlp_base = float(gpu_coh.loc[ckey, "M_mlp_instant"])
        ys = mlp_base - sub_k["mean_nll"].values
        ax_d.plot(kx[:len(ys)], ys, color=col, linestyle=ls, linewidth=1.30, marker=mk, markersize=3.5,
                  markerfacecolor=col, markeredgecolor=col, markeredgewidth=0.80, label=clbl, zorder=3)
        for kv, yv in zip(sub_k["K"].values, ys):
            ledger_rows.append(dict(fig="Fig2", panel="d", item=f"{ckey}_K{int(kv)}", series=clbl, mean=float(yv)))

    ax_d.set_xticks(kx)
    ax_d.set_xticklabels([str(k) for k in ks_vals], fontsize=7.8)
    ax_d.tick_params(axis="y", labelsize=7.9)
    ax_d.set_xlabel("Retained observations K (steps)", fontsize=8.6, labelpad=2.5)
    ax_d.set_ylabel("TCN(K) − Instant MLP (nats)", fontsize=8.5, labelpad=2.5)
    ax_d.set_title("Context horizon accumulation", fontsize=9.1, pad=16.0, loc="left")
    ax_d.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3, frameon=False,
        fontsize=6.8, handlelength=1.2, handletextpad=0.22, columnspacing=0.48, borderaxespad=0.0,
    )

    for tag, x_fig, y_fig in TAG_COORDS:
        fig.text(x_fig, y_fig, tag, fontsize=11.5, fontweight="bold", fontfamily=FONT,
                 color="#111827", ha="left", va="top")

    pdf_p = FIG_DIR / "Fig2_Bimodal_Cadence_DeadZone_and_Encoder_Parity.pdf"
    png_p = FIG_DIR / "Fig2_Bimodal_Cadence_DeadZone_and_Encoder_Parity.png"
    fig.savefig(pdf_p, format="pdf", metadata={"CreationDate":None,"Creator":None,"Producer":None})
    fig.savefig(png_p, format="png", dpi=600)
    plt.close(fig)
    ledger = pd.DataFrame(ledger_rows)
    ledger["metric_unit"] = "nats"
    ledger["interval"] = ledger.panel.map({"a": "mean_plus_minus_se", "b": "ci95", "c": "ci95", "d": "point"})
    ledger.to_csv(FIG_DIR / "Fig2_source_ledger.csv", index=False, lineterminator="\n")
    print(f"SAVED Fig2: {pdf_p}")


