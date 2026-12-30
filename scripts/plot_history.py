"""Render the published panels from the distributed data."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
DATA = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path.cwd()
WIDTH_MM = 159.20
HEIGHT_MM = 154.00
FONT = "Times New Roman"

# Strictly luminance-monotonic & deuteranopia-safe 4-series OKLCH palette + light zero line
C_NAVY = "#091A32"      # L_gray ~0.088
C_CRIMSON = "#C81E3A"   # L_gray ~0.285
C_AZURE = "#2E86C1"     # L_gray ~0.460
C_AMBER = "#E68A00"     # L_gray ~0.565
C_ZERO = "#D2D9E2"      # Reference zero line (lw=0.55 < 0.80 pt)
C_CHARCOAL = "#2B303A"
C_GRID = "#EDF2F7"

LN11 = float(np.log(11.0))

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

GUILD_ORDER = [
    "Carnivore",
    "Collective_Primate",
    "Megaherbivore",
    "Woodland_Browser",
    "Migratory_Grazer",
]
GUILD_SHORT = {
    "Carnivore": "Carnivore",
    "Collective_Primate": "Primate",
    "Megaherbivore": "Elephant",
    "Woodland_Browser": "Browser",
    "Migratory_Grazer": "Grazer",
}
SHORT_COHORT = {
    "MARA_HYENA_16S": "Mara hyena (16 s)",
    "KENYA_HYENA_5MIN": "Kenya hyena (5 m)",
    "CAPETOWN_CARACAL_20MIN": "Cape caracal (20 m)",
    "MPALA_BABOON_16S": "Mpala baboon (16 s)",
    "LAIKIPIA_BABOON_15MIN": "Laikipia baboon (15 m)",
    "GNP_ELEPHANT_15MIN": "GNP elephant (15 m)",
    "ETOSHA_ELEPHANT_20MIN": "Etosha elephant (20 m)",
    "KRUGER_ELEPHANT_30MIN": "Kruger elephant (30 m)",
    "GNP_KUDU_3MIN": "GNP kudu (3 m)",
    "GNP_BUSHBUCK_3MIN": "GNP bushbuck (3 m)",
    "GNP_KUDU_30MIN": "GNP kudu (30 m)",
    "GNP_NYALA_30MIN": "GNP nyala (30 m)",
    "GNP_BUSHBUCK_60MIN": "GNP bushbuck (1 h)",
    "BOTSWANA_ZEBRA_1H": "Botswana zebra (1 h)",
    "KRUGER_BUFFALO_1H": "Kruger buffalo (1 h)",
    "KENYA_WILDEBEEST_1H": "Kenya wildebeest (1 h)",
}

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
    idx = rng.integers(0, len(v), size=(iters, len(v)))
    means = v[idx].mean(axis=1)
    return m, float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def stamp_tags(fig: plt.Figure) -> None:
    for tag, x_fig, y_fig in TAG_COORDS:
        fig.text(
            x_fig, y_fig, tag,
            fontsize=11.5, fontweight="bold", fontfamily=FONT,
            color="#111827", ha="left", va="top",
        )


def make_fig1() -> None:
    scores = pd.read_csv(DATA / "african_cpu_outer_animal_all_scores.csv")
    exp1 = pd.read_csv(DATA / "african_cpu_exp1_cross_guild_summary.csv")
    effects = json.loads((DATA / "african_cpu_effects.json").read_text(encoding="utf-8"))
    truncated = json.loads((DATA / "african_cpu_truncated.json").read_text(encoding="utf-8"))

    primary = scores[scores["status"] == "primary"].copy()
    pooled = primary[primary["stratum"] == "pooled"].copy()

    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="#FFFFFF")
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.195, right=0.982, top=0.895, bottom=0.078,
        wspace=0.34, hspace=0.46,
        width_ratios=[1.02, 1.06],
        height_ratios=[1.14, 0.92],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    ledger_rows = []

    # -------- Panel a: 8-system discrete gate screen vs Hula Valley aerial sequence encoders --------
    ref = pd.read_csv(DATA / "figure_source_ledgers/Fig1_source_ledger.csv")
    a_rows = []
    for name, group in ref[ref.panel=="a"].groupby("item",sort=False):
        a_rows.append((name, "gate" if len(group)==1 else "seq", *group[["mean","ci_low","ci_high"]].to_numpy().flat))
    ya = np.arange(len(a_rows))[::-1]
    ax_a.axvline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_a.grid(axis="x", color=C_GRID, linewidth=0.42, zorder=0)

    gate_x, gate_y = [], []
    tcn_x, tcn_y, tr_x, tr_y = [], [], [], []
    for yp, item in zip(ya, a_rows):
        lbl, kind = item[0], item[1]
        if kind == "gate":
            mu, lo, hi = item[2], item[3], item[4]
            ax_a.plot([lo, hi], [yp, yp], color=C_CRIMSON, linewidth=0.95, zorder=2)
            gate_x.append(mu)
            gate_y.append(yp)
            ledger_rows.append(dict(fig="Fig1", panel="a", item=lbl, series="Gate-DenseHabit" if lbl == "Hula bat deep gate" else "Gate-Mix", mean=mu, ci_low=lo, ci_high=hi))
        else:
            m_tcn, l_tcn, h_tcn, m_tr, l_tr, h_tr = item[2:]
            ax_a.plot([l_tcn, h_tcn], [yp + 0.15, yp + 0.15], color=C_NAVY, linewidth=0.95, zorder=2)
            ax_a.plot([l_tr, h_tr], [yp - 0.15, yp - 0.15], color=C_AZURE, linewidth=0.95, zorder=2)
            tcn_x.append(m_tcn)
            tcn_y.append(yp + 0.15)
            tr_x.append(m_tr)
            tr_y.append(yp - 0.15)
            ledger_rows.append(dict(fig="Fig1", panel="a", item=lbl, series="TCN-MLP", mean=m_tcn, ci_low=l_tcn, ci_high=h_tcn))
            ledger_rows.append(dict(fig="Fig1", panel="a", item=lbl, series="Trans-MLP", mean=m_tr, ci_low=l_tr, ci_high=h_tr))

    ax_a.plot(gate_x, gate_y, linestyle="none", marker="D", markersize=3.5,
              markerfacecolor="#FFFFFF", markeredgecolor=C_CRIMSON, markeredgewidth=0.95,
              label="Gate contrast", zorder=3)
    ax_a.plot(tcn_x, tcn_y, linestyle="none", marker="o", markersize=3.6,
              markerfacecolor=C_NAVY, markeredgecolor=C_NAVY, markeredgewidth=0.80,
              label="TCN − MLP", zorder=4)
    ax_a.plot(tr_x, tr_y, linestyle="none", marker="s", markersize=3.4,
              markerfacecolor=C_AZURE, markeredgecolor=C_AZURE, markeredgewidth=0.80,
              label="Trans. − MLP", zorder=4)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r[0] for r in a_rows], fontsize=7.3)
    ax_a.set_xlim(-0.014, 0.135)
    ax_a.tick_params(axis="x", labelsize=7.8)
    ax_a.tick_params(axis="y", length=2.2, pad=2.0)
    ax_a.set_xlabel("Held-out log-score gain (nats)", fontsize=8.6, labelpad=2.5)
    ax_a.set_title("Aerial bats & switching screen", fontsize=9.1, pad=16.0, loc="left")
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3, frameon=False,
        fontsize=6.9, handletextpad=0.2, columnspacing=0.55, borderaxespad=0.0,
    )

    # -------- Panel b: All 16 native African mammal cohorts (TCN - Gate 16/16 > 0 & TCN - MLP) --------
    exp1_s = exp1.copy()
    exp1_s["g_rank"] = exp1_s["guild"].map({g: i for i, g in enumerate(GUILD_ORDER)})
    exp1_s = exp1_s.sort_values(["g_rank", "dt", "cohort"]).reset_index(drop=True)
    yb = np.arange(len(exp1_s))[::-1]

    ax_b.axvline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_b.grid(axis="x", color=C_GRID, linewidth=0.42, zorder=0)

    b_mlp, b_lo, b_hi, b_gate, b_lbls = [], [], [], [], []
    for idx_r, row in exp1_s.iterrows():
        coh = row["cohort"]
        sub = pooled[pooled["cohort"] == coh]
        m1, l1, h1 = bootstrap_ci(sub["aligned_minus_mlp_nats"].values, seed=20261229 + idx_r)
        m2 = float(sub["aligned_minus_gate_nats"].mean())
        b_mlp.append(m1)
        b_lo.append(l1)
        b_hi.append(h1)
        b_gate.append(m2)
        b_lbls.append(SHORT_COHORT.get(coh, coh))
        ledger_rows.append(dict(fig="Fig1", panel="b", item=coh, series="TCN-MLP", mean=m1, ci_low=l1, ci_high=h1))
        ledger_rows.append(dict(fig="Fig1", panel="b", item=coh, series="TCN-Gate", mean=m2))

    for yp, l1, h1 in zip(yb, b_lo, b_hi):
        ax_b.plot([l1, h1], [yp, yp], color=C_NAVY, linewidth=0.90, zorder=2)
    ax_b.plot(b_mlp, yb, linestyle="none", marker="o", markersize=3.3,
              markerfacecolor=C_NAVY, markeredgecolor=C_NAVY, markeredgewidth=0.75,
              label="TCN − MLP", zorder=3)
    ax_b.plot(b_gate, yb, linestyle="none", marker="D", markersize=3.2,
              markerfacecolor="#FFFFFF", markeredgecolor=C_CRIMSON, markeredgewidth=0.90,
              label="TCN − 3-drawer", zorder=4)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(b_lbls, fontsize=6.9)
    ax_b.tick_params(axis="x", labelsize=7.8)
    ax_b.tick_params(axis="y", length=2.0, pad=1.8)
    ax_b.set_xlabel("Held-out log-score gain (nats)", fontsize=8.6, labelpad=2.5)
    ax_b.set_title("African guilds (16/16 > 3-drawer)", fontsize=9.1, pad=16.0, loc="left")
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, frameon=False,
        fontsize=7.0, handletextpad=0.25, columnspacing=0.75, borderaxespad=0.0,
    )

    # -------- Panel c: Oracle routing regret across evaluation regimes --------
    reg_metrics = [
        ("nll_pooled", "All 32\nstrata"),
        ("nll_native", "16 native\ncohorts"),
        ("nll_exante_active_transit", "Active\ntransit"),
        ("nll_highres_sub5min", "<5 min\nhigh-res"),
    ]
    reg_models = [
        ("M_local_dt", "Local", C_AMBER, "^", -0.24),
        ("M_cog_3drawer_gate", "3-drawer", C_CRIMSON, "D", -0.08),
        ("M_mlp_instant", "MLP", C_AZURE, "s", 0.08),
        ("M_tcn_seq32", "1D-TCN", C_NAVY, "o", 0.24),
    ]
    xc = np.arange(len(reg_metrics))
    ax_c.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_c.grid(axis="y", color=C_GRID, linewidth=0.42, zorder=0)

    per_reg = effects["regrets"]
    for m_key, m_lbl, col, mk, off in reg_models:
        ys = [float(per_reg[m_key][rk]) for rk, _ in reg_metrics]
        for x0, y0 in zip(xc + off, ys):
            ax_c.plot([x0, x0], [0.0, y0], color=col, linewidth=1.05, zorder=2)
        ax_c.plot(
            xc + off, ys, linestyle="none", marker=mk, markersize=3.7,
            markerfacecolor=col if m_key != "M_cog_3drawer_gate" else "#FFFFFF",
            markeredgecolor=col, markeredgewidth=0.85, label=m_lbl, zorder=3,
        )
        for (_, rlbl), y0 in zip(reg_metrics, ys):
            ledger_rows.append(dict(fig="Fig1", panel="c", item=rlbl.replace("\n", " "), series=m_lbl, mean=y0))

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in reg_metrics], fontsize=7.4)
    ax_c.set_ylim(-0.25, 5.45)
    ax_c.tick_params(axis="y", labelsize=7.9)
    ax_c.set_ylabel("Oracle regret (%)", fontsize=8.6, labelpad=2.5)
    ax_c.set_xlabel("African mammal evaluation regime", fontsize=8.6, labelpad=2.5)
    ax_c.set_title("Oracle regret (<5% routing gate)", fontsize=9.1, pad=16.0, loc="left")
    ax_c.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=4, frameon=False,
        fontsize=6.8, handletextpad=0.18, columnspacing=0.48, borderaxespad=0.0,
    )

    # -------- Panel d: Optimization truncation & anchor-parity ablation --------
    d_specs = [
        ("Pooled\n(N=358)", truncated["mean_nll_and_effects"]["pooled"]["aligned_minus_gate_nats"],
         effects["mean_nll_and_effects"]["pooled"]["aligned_minus_gate_nats"],
         truncated["mean_nll_and_effects"]["pooled"]["aligned_minus_mlp_nats"],
         effects["mean_nll_and_effects"]["pooled"]["aligned_minus_mlp_nats"]),
        ("Transit\n(ex-ante)", truncated["mean_nll_and_effects"]["exante_active_transit"]["aligned_minus_gate_nats"],
         effects["mean_nll_and_effects"]["exante_active_transit"]["aligned_minus_gate_nats"],
         truncated["mean_nll_and_effects"]["exante_active_transit"]["aligned_minus_mlp_nats"],
         effects["mean_nll_and_effects"]["exante_active_transit"]["aligned_minus_mlp_nats"]),
        ("Encamped\n(ex-ante)", truncated["mean_nll_and_effects"]["exante_encamped_satiated"]["aligned_minus_gate_nats"],
         effects["mean_nll_and_effects"]["exante_encamped_satiated"]["aligned_minus_gate_nats"],
         truncated["mean_nll_and_effects"]["exante_encamped_satiated"]["aligned_minus_mlp_nats"],
         effects["mean_nll_and_effects"]["exante_encamped_satiated"]["aligned_minus_mlp_nats"]),
    ]
    xd = np.arange(len(d_specs))
    ax_d.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_d.grid(axis="y", color=C_GRID, linewidth=0.42, zorder=0)

    g_4s = [s[1] for s in d_specs]
    g_cv = [s[2] for s in d_specs]
    m_4s = [s[3] for s in d_specs]
    m_cv = [s[4] for s in d_specs]

    ax_d.plot(xd - 0.16, g_4s, linestyle="none", marker="D", markersize=3.7,
              markerfacecolor="#FFFFFF", markeredgecolor=C_CRIMSON, markeredgewidth=0.90,
              label="4-step vs Gate", zorder=3)
    ax_d.plot(xd - 0.05, g_cv, linestyle="none", marker="o", markersize=3.8,
              markerfacecolor=C_CRIMSON, markeredgecolor=C_CRIMSON, markeredgewidth=0.85,
              label="Conv. vs Gate", zorder=4)
    ax_d.plot(xd + 0.07, m_4s, linestyle="none", marker="s", markersize=3.5,
              markerfacecolor="#FFFFFF", markeredgecolor=C_NAVY, markeredgewidth=0.90,
              label="4-step vs MLP", zorder=3)
    ax_d.plot(xd + 0.18, m_cv, linestyle="none", marker="^", markersize=3.9,
              markerfacecolor=C_NAVY, markeredgecolor=C_NAVY, markeredgewidth=0.85,
              label="Conv. vs MLP", zorder=4)
    for i in range(len(d_specs)):
        ax_d.plot([xd[i] - 0.16, xd[i] - 0.05], [g_4s[i], g_cv[i]], color=C_CRIMSON, linewidth=0.95, zorder=2)
        ax_d.plot([xd[i] + 0.07, xd[i] + 0.18], [m_4s[i], m_cv[i]], color=C_NAVY, linewidth=0.95, zorder=2)
        lbl = d_specs[i][0].replace("\n", " ")
        ledger_rows.append(dict(fig="Fig1", panel="d", item=lbl, series="4step_TCN-Gate", mean=g_4s[i]))
        ledger_rows.append(dict(fig="Fig1", panel="d", item=lbl, series="Conv_TCN-Gate", mean=g_cv[i]))
        ledger_rows.append(dict(fig="Fig1", panel="d", item=lbl, series="4step_TCN-MLP", mean=m_4s[i]))
        ledger_rows.append(dict(fig="Fig1", panel="d", item=lbl, series="Conv_TCN-MLP", mean=m_cv[i]))

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([s[0] for s in d_specs], fontsize=7.5)
    ax_d.set_ylim(-0.025, 0.058)
    ax_d.tick_params(axis="y", labelsize=7.9)
    ax_d.set_ylabel("TCN contrast (nats)", fontsize=8.6, labelpad=2.5)
    ax_d.set_xlabel("Optimization & anchor protocol", fontsize=8.6, labelpad=2.5)
    ax_d.set_title("Truncation & anchor ablation", fontsize=9.1, pad=22.0, loc="left")
    ax_d.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=2, frameon=False,
        fontsize=6.8, handletextpad=0.22, columnspacing=0.65, labelspacing=0.20, borderaxespad=0.0,
    )

    stamp_tags(fig)
    pdf_p = FIG_DIR / "Fig1_CrossTaxon_DiscreteGating_vs_ContinuousSequence.pdf"
    png_p = FIG_DIR / "Fig1_CrossTaxon_DiscreteGating_vs_ContinuousSequence.png"
    fig.savefig(pdf_p, format="pdf", metadata={"CreationDate":None,"Creator":None,"Producer":None})
    fig.savefig(png_p, format="png", dpi=600, pil_kwargs={"compress_level":4})
    plt.close(fig)
    ledger = pd.DataFrame(ledger_rows)
    ledger["metric_unit"] = np.where(ledger.panel == "c", "pct_regret", "nats")
    ledger.to_csv(FIG_DIR / "Fig1_source_ledger.csv", index=False, lineterminator="\n")
    print(f"SAVED Fig1: {pdf_p}")


def make_fig3() -> None:
    scores = pd.read_csv(DATA / "african_cpu_outer_animal_all_scores.csv")
    exp1 = pd.read_csv(DATA / "african_cpu_exp1_cross_guild_summary.csv")
    effects = json.loads((DATA / "african_cpu_effects.json").read_text(encoding="utf-8"))

    primary = scores[scores["status"] == "primary"].copy()
    pooled = primary[primary["stratum"] == "pooled"].copy()

    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="#FFFFFF")
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.175, right=0.982, top=0.895, bottom=0.078,
        wspace=0.31, hspace=0.46,
        width_ratios=[1.02, 1.02],
        height_ratios=[1.0, 1.0],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    ledger_rows = []

    # -------- Panel a: Ex-ante state shares across the 5 trophic guilds + All 358 --------
    groups_a = [*GUILD_ORDER, "ALL"]
    labels_a = [*[GUILD_SHORT[g] for g in GUILD_ORDER], "All (358)"]
    ya = np.arange(len(groups_a))[::-1]

    enc_sh, int_sh, act_sh = [], [], []
    for g in groups_a:
        sub = pooled if g == "ALL" else pooled[pooled["guild"] == g]
        by_u = sub.groupby("unit")[["encamped_fraction", "rho"]].mean()
        e_val = 100.0 * float(by_u["encamped_fraction"].mean())
        a_val = 100.0 * float(by_u["rho"].mean())
        i_val = max(0.0, 100.0 - e_val - a_val)
        enc_sh.append(e_val)
        int_sh.append(i_val)
        act_sh.append(a_val)
        for state, share in (("encamped", e_val), ("intermediate", i_val), ("active", a_val)):
            ledger_rows.append(dict(fig="Fig3", panel="a", item=g, series=state,
                                    metric_unit="pct_origins", estimate=share))

    enc_sh = np.array(enc_sh)
    int_sh = np.array(int_sh)
    act_sh = np.array(act_sh)

    ax_a.barh(ya, enc_sh, height=0.58, color=C_CRIMSON, edgecolor="#FFFFFF", linewidth=0.5, label="Encamped", zorder=2)
    ax_a.barh(ya, int_sh, left=enc_sh, height=0.58, color=C_AZURE, edgecolor="#FFFFFF", linewidth=0.5, label="Meander", zorder=2)
    ax_a.barh(ya, act_sh, left=enc_sh + int_sh, height=0.58, color=C_AMBER, edgecolor="#FFFFFF", linewidth=0.5, label="Transit", zorder=2)
    ax_a.grid(axis="x", color=C_GRID, linewidth=0.42, zorder=0)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(labels_a, fontsize=7.6)
    ax_a.set_xlim(0, 100)
    ax_a.tick_params(axis="x", labelsize=7.9)
    ax_a.set_xlabel("Ex-ante trajectory share (%)", fontsize=8.6, labelpad=2.5)
    ax_a.set_title("Post-satiation dilution (74.3%)", fontsize=9.1, pad=16.0, loc="left")
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3, frameon=False,
        fontsize=6.9, handletextpad=0.22, columnspacing=0.55, borderaxespad=0.0,
    )

    # -------- Panel b: Entropy-floor compression (Raw NLL % vs Predictable-info expansion %) --------
    ax_b.grid(True, color=C_GRID, linewidth=0.42, zorder=0)
    raw_pct = exp1["lift_vs_gate_pct"].values
    gate_info = LN11 - exp1["M_cog_3drawer_gate"].values
    tcn_info = exp1["information_gain_nats"].values
    info_exp_pct = 100.0 * (tcn_info - gate_info) / gate_info

    ax_b.plot([0, 7.5], [0, 7.5], color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_b.plot(raw_pct, info_exp_pct, linestyle="none", marker="o", markersize=4.0,
              markerfacecolor=C_NAVY, markeredgecolor=C_NAVY, markeredgewidth=0.80,
              label="16 native cohorts", zorder=3)

    pooled_effect = effects["mean_nll_and_effects"]["pooled"]
    p_raw = float(pooled_effect["lift_vs_gate_pct"])
    p_ginfo = LN11 - float(pooled_effect["M_cog_3drawer_gate"])
    p_iexp = 100.0 * (float(pooled_effect["information_gain_nats"]) - p_ginfo) / p_ginfo
    ax_b.plot([p_raw], [p_iexp], linestyle="none", marker="D", markersize=4.8,
              markerfacecolor=C_CRIMSON, markeredgecolor=C_CRIMSON, markeredgewidth=0.90,
              label="Pooled (2.1% vs 36.9%)", zorder=4)

    points = list(zip(exp1["cohort"], raw_pct, info_exp_pct))
    points.append(("pooled_358_units", p_raw, p_iexp))
    for coh, rx, iy in points:
        for metric, value in (("raw_nll_pct", rx), ("info_expansion_pct", iy)):
            ledger_rows.append(dict(fig="Fig3", panel="b", item=coh, series=metric,
                                    metric_unit="pct_gain", estimate=float(value)))

    ax_b.set_xlim(0.0, 7.2)
    ax_b.set_ylim(0.0, 82.0)
    ax_b.tick_params(axis="both", labelsize=7.9)
    ax_b.set_xlabel("Apparent raw NLL gain (%)", fontsize=8.6, labelpad=2.5)
    ax_b.set_ylabel("Information gain vs Gate (%)", fontsize=8.6, labelpad=2.5)
    ax_b.set_title("Entropy-floor compression", fontsize=9.1, pad=23.0, loc="left")
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=1, frameon=False,
        fontsize=6.9, handletextpad=0.25, labelspacing=0.18, borderaxespad=0.0,
    )

    # -------- Panel c: High-frequency active-transit amplification (Mpala 1 Hz baboon & global info) --------
    c_cohorts = [
        ("MPALA_BABOON_16S", "Baboon\n16 s"),
        ("MPALA_BABOON_1MIN", "Baboon\n1 min"),
        ("MPALA_BABOON_5MIN", "Baboon\n5 min"),
        ("MPALA_BABOON_15MIN", "Baboon\n15 min"),
    ]
    xc = np.arange(len(c_cohorts))
    ax_c.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_c.grid(axis="y", color=C_GRID, linewidth=0.42, zorder=0)

    state_defs = [
        ("exante_encamped_satiated", "Encamped", C_CRIMSON, "o", -0.20),
        ("pooled", "Pooled", C_AZURE, "s", 0.0),
        ("exante_active_transit", "Transit", C_AMBER, "^", 0.20),
    ]
    for st_k, st_l, col, mk, off in state_defs:
        ms, ls, hs = [], [], []
        for ci_idx, (coh, _) in enumerate(c_cohorts):
            sub = primary[(primary["cohort"] == coh) & (primary["stratum"] == st_k)]
            mu, lo, hi = bootstrap_ci(sub["aligned_minus_mlp_nats"].values, seed=20261500 + ci_idx)
            ms.append(mu)
            ls.append(lo)
            hs.append(hi)
            ledger_rows.append(dict(fig="Fig3", panel="c", item=coh, series=st_k,
                                    metric_unit="nats", estimate=mu, lo95=lo, hi95=hi))
        for x0, l0, h0 in zip(xc + off, ls, hs):
            ax_c.plot([x0, x0], [l0, h0], color=col, linewidth=0.95, zorder=2)
        ax_c.plot(xc + off, ms, linestyle="none", marker=mk, markersize=3.8,
                  markerfacecolor=col, markeredgecolor=col, markeredgewidth=0.80,
                  label=st_l, zorder=3)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in c_cohorts], fontsize=7.5)
    ax_c.tick_params(axis="y", labelsize=7.9)
    ax_c.set_ylabel("TCN − Instant MLP (nats)", fontsize=8.6, labelpad=2.5)
    ax_c.set_xlabel("High-frequency collective primate", fontsize=8.6, labelpad=2.5)
    ax_c.set_title("Active-transit lift (3.92×–9.40×)", fontsize=9.1, pad=16.0, loc="left")
    ax_c.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3, frameon=False,
        fontsize=6.9, handletextpad=0.2, columnspacing=0.55, borderaxespad=0.0,
    )

    # -------- Panel d: Onboard collar thermistor cool (<=Q25) vs hot (>=Q75) predictability --------
    therm_cohorts = [
        ("LAIKIPIA_BABOON_15MIN", "Laikipia\nbaboon"),
        ("KRUGER_ELEPHANT_30MIN", "Kruger\nelephant"),
        ("KRUGER_BUFFALO_1H", "Kruger\nbuffalo"),
        ("KENYA_WILDEBEEST_1H", "Kenya\nwildeb."),
        ("POOLED_THERM", "All\nthermal"),
    ]
    xd = np.arange(len(therm_cohorts))
    ax_d.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.55, zorder=1)
    ax_d.grid(axis="y", color=C_GRID, linewidth=0.42, zorder=0)

    therm_defs = [
        ("exante_thermal_cool_q25", "Cool (≤Q25)", C_AZURE, "o", -0.15),
        ("exante_thermal_hot_q75", "Hot (≥Q75)", C_CRIMSON, "^", 0.15),
    ]
    for tk, tl, col, mk, off in therm_defs:
        ms, ls, hs = [], [], []
        for ti_idx, (coh, _) in enumerate(therm_cohorts):
            if coh == "POOLED_THERM":
                sub = primary[primary["stratum"] == tk].groupby("unit")["information_gain_nats"].mean().values
            else:
                sub = primary[(primary["cohort"] == coh) & (primary["stratum"] == tk)]["information_gain_nats"].values
            mu, lo, hi = bootstrap_ci(sub, seed=20261600 + ti_idx)
            ms.append(mu)
            ls.append(lo)
            hs.append(hi)
            ledger_rows.append(dict(fig="Fig3", panel="d", item=coh, series=tk,
                                    metric_unit="nats", estimate=mu, lo95=lo, hi95=hi))
        for x0, l0, h0 in zip(xd + off, ls, hs):
            ax_d.plot([x0, x0], [l0, h0], color=col, linewidth=0.95, zorder=2)
        ax_d.plot(xd + off, ms, linestyle="none", marker=mk, markersize=3.9,
                  markerfacecolor=col, markeredgecolor=col, markeredgewidth=0.80,
                  label=tl, zorder=3)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in therm_cohorts], fontsize=7.2)
    ax_d.tick_params(axis="y", labelsize=7.9)
    ax_d.set_ylabel("Predictable info: ln(11) − NLL", fontsize=8.5, labelpad=2.5)
    ax_d.set_xlabel("Thermistor-instrumented cohort", fontsize=8.6, labelpad=2.5)
    ax_d.set_title("Collar thermal regimes (nats)", fontsize=9.1, pad=16.0, loc="left")
    ax_d.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, frameon=False,
        fontsize=7.0, handletextpad=0.25, columnspacing=0.70, borderaxespad=0.0,
    )

    stamp_tags(fig)
    pdf_p = FIG_DIR / "Fig3_Satiation_Dilution_Entropy_Compression_and_Thermal_Regimes.pdf"
    png_p = FIG_DIR / "Fig3_Satiation_Dilution_Entropy_Compression_and_Thermal_Regimes.png"
    fig.savefig(pdf_p, format="pdf", metadata={"CreationDate":None,"Creator":None,"Producer":None})
    fig.savefig(png_p, format="png", dpi=600, pil_kwargs={"compress_level":4})
    plt.close(fig)
    pd.DataFrame(ledger_rows).to_csv(FIG_DIR / "Fig3_source_ledger.csv", index=False, lineterminator="\n")
    print(f"SAVED Fig3: {pdf_p}")


