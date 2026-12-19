"""
StartupLens results explorer (Streamlit).

Reads the CSV files written by run_exploratory_analysis.py (folder `results/`) and lets you
explore them. It does not train anything and it does not score individual companies: the study is an
exploratory analysis of RECORDED labels, not a predictor of closure or future failure.

Run:  python -m streamlit run app.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve

BASE = Path(__file__).resolve().parent
RES = BASE / "results"

INK, PAPER, TEAL, ROSE, AMBER, GREY = "#1B2A41", "#F7F9FB", "#1F7A8C", "#A23B5C", "#B7862B", "#8A94A6"
SETS = ["FS1_basic", "FS2_basic+amount", "FS3_basic+amount+history"]
NAMES = {"FS1_basic": "Basic company info", "FS2_basic+amount": "+ funding amount",
         "FS3_basic+amount+history": "+ funding history", "FS3s_simpler(rounds only)": "+ rounds only (simpler)",
         "FS3r_rounds+span": "+ rounds and span"}
SET_COLOR = {"FS1_basic": GREY, "FS2_basic+amount": TEAL, "FS3_basic+amount+history": ROSE}
OPS = {"Threshold 0.5": "threshold 0.5", "Threshold chosen inside training folds": "threshold tuned inside training folds"}
REQUIRED = ["model_comparison_primary.csv", "oof_predictions_primary.csv", "repeats_summary.csv",
            "repeats_AP_differences_by_seed.csv", "bootstrap_AP_differences.csv", "sensitivity_analyses.csv",
            "evaluation_by_anchor_band.csv", "cohort_selection_groups.csv", "closed_rate_by_anchor_year.csv",
            "missingness_vs_outcome.csv", "feature_verification.csv", "correlations_spearman_all.csv",
            "correlations_spearman_multiround.csv", "vif_funding_features.csv", "coefficients_FS3_folds.csv",
            "coefficients_FS3s_folds.csv", "coefficients_FS1_folds.csv", "tuning_choices_primary.csv"]
PAGES = ["Summary", "Data and cohort", "Compare feature sets", "Try a threshold", "Time check", "Coefficients", "Limits"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,600&family=Public+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: 'Public Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.block-container {{ max-width: 1080px; padding-top: 2.2rem; }}
h1, h2, h3 {{ font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important; color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-size: 2.25rem !important; line-height: 1.15 !important; font-weight: 600 !important; margin-bottom: .35rem !important; }}
h2 {{ font-size: 1.55rem !important; font-weight: 600 !important; margin-top: 1.6rem !important; }}
h3 {{ font-size: 1.2rem !important; font-weight: 600 !important; }}
p, li {{ line-height: 1.6; }}
.prose {{ max-width: 68ch; }}
.lede {{ font-family: 'Newsreader', Georgia, serif; font-size: 1.25rem; line-height: 1.5; color: {INK}; max-width: 62ch; }}
.callout {{ border-left: 4px solid {GREY}; background: rgba(27,42,65,.045); padding: .75rem 1rem; margin: 1rem 0; max-width: 78ch; border-radius: 2px; }}
.callout.warn {{ border-left-color: {AMBER}; background: rgba(183,134,43,.10); }}
.callout.finding {{ border-left-color: {TEAL}; background: rgba(31,122,140,.08); }}
.callout.closed {{ border-left-color: {ROSE}; background: rgba(162,59,92,.07); }}
.stat {{ padding: .2rem 0 .6rem 0; }}
.stat-v {{ font-family: 'Newsreader', Georgia, serif; font-size: 2.1rem; font-weight: 600; color: {INK}; line-height: 1.1; }}
.stat-l {{ font-size: .92rem; color: {INK}; font-weight: 500; }}
.stat-n {{ font-size: .82rem; color: #55607a; }}
.muted {{ color: #55607a; font-size: .9rem; }}
section[data-testid="stSidebar"] {{ background: #EEF2F6; }}
</style>
"""


# ---------------------------------------------------------------- data ---------------------------------
@st.cache_data(show_spinner=False)
def load(name):
    return pd.read_csv(RES / name)


def need_files():
    missing = [f for f in REQUIRED if not (RES / f).exists()]
    if missing:
        st.error(f"The results folder is missing {len(missing)} file(s): {', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''}")
        st.markdown("Create them by running the analysis stages once, in this order:")
        st.code("\n".join(f"python run_exploratory_analysis.py --data company_anchor.csv --stage {s}" for s in
                          ["assess", "primary", "sens", "repeats --seeds 42,43,44,45,46,47", "repeats_summary"]), language="powershell")
        st.stop()


def pct(x, d=1): return f"{100 * x:.{d}f}%"
def f3(x): return f"{x:.3f}"


def pretty(name):
    if "__" in name:
        name = name.split("__", 1)[1]
    return (name.replace("country_name_", "country: ").replace("cat_", "industry: ")
                .replace("missingindicator_", "was missing: ").replace("infrequent_sklearn", "other countries"))


def callout(text, kind=""):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def stat(label, value, note=""):
    return f'<div class="stat"><div class="stat-v">{value}</div><div class="stat-l">{label}</div><div class="stat-n">{note}</div></div>'


def conf_metrics(y, p, thr):
    pred = p >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, accuracy=(tp + tn) / len(y),
                flagged=tp + fp, flagged_share=(tp + fp) / len(y))


def base_ax(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#9aa5b8")
    ax.tick_params(colors=INK, labelsize=9); ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK)
    ax.set_facecolor(PAPER)


def new_fig(w=7.5, h=3.6, **kw):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=PAPER, **kw)
    return fig, ax


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ---------------------------------------------------------------- figures -------------------------------
def confusion_fig(cm):
    fig, axs = plt.subplots(1, len(cm), figsize=(3.6 * len(cm), 3.1), facecolor=PAPER)
    axs = np.atleast_1d(axs)
    for ax, (title, r) in zip(axs, cm.items()):
        m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="GnBu", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{int(v):,}", ha="center", va="center", color=INK, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], ["called operating", "called closed"], fontsize=8, color=INK)
        ax.set_yticks([0, 1], ["operating", "closed"], fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK)
        for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout()
    return fig


def ruler_fig(base, ap, ay):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.4, 4.8), facecolor=PAPER, gridspec_kw={"height_ratios": [1, 1.2], "hspace": 0.95})
    for ax, lo, hi in ((a1, 0.17, 0.32), (a2, 0.284, 0.299)):
        ax.set_xlim(lo, hi); ax.set_ylim(-1.9, 1.7); ax.set_yticks([]); base_ax(ax); ax.spines["left"].set_visible(False)
        ax.axhline(0, color="#9aa5b8", lw=1.2, zorder=1)
    a1.scatter([base], [0], s=90, color=GREY, zorder=3); a1.annotate(f"chance\n{base:.3f}", (base, 0), (0, 14), textcoords="offset points", ha="center", fontsize=9, color=INK)
    a1.scatter([ay], [0], s=90, color=AMBER, zorder=3); a1.annotate(f"year of last round only\n{ay:.3f}", (ay, 0), (0, -36), textcoords="offset points", ha="center", fontsize=9, color=INK)
    xs = [ap[s] for s in SETS]
    a1.scatter(xs, [0] * 3, s=90, color=[SET_COLOR[s] for s in SETS], zorder=3); a1.annotate("the three feature sets\n(zoomed below)", (np.mean(xs), 0), (0, 14), textcoords="offset points", ha="center", fontsize=9, color=INK)
    a1.set_xlabel("Average precision on held-out folds (higher is better)", fontsize=9)
    for k, s in enumerate(SETS):
        a2.scatter([ap[s]], [0], s=110, color=SET_COLOR[s], zorder=3)
        a2.annotate(f"{NAMES[s]}\n{ap[s]:.3f}", (ap[s], 0), (0, 16 if k % 2 == 0 else -34), textcoords="offset points", ha="center", fontsize=9, color=INK)
    a2.set_xlabel("Zoom: the whole funding effect spans this narrow range", fontsize=9)
    return fig


def pr_fig(oof, y):
    fig, ax = new_fig(7, 4)
    for s in SETS:
        pr, rc, _ = precision_recall_curve(y, oof[s]); keep = rc >= 0.01
        ax.plot(rc[keep], pr[keep], color=SET_COLOR[s], lw=1.8, label=f"{NAMES[s]} (AP {average_precision_score(y, oof[s]):.3f})")
    ax.axhline(y.mean(), color=INK, ls="--", lw=1, label=f"always operating / chance (AP {y.mean():.3f})")
    ax.set_ylim(0, 0.8); ax.set_xlabel("Recall: share of closed companies found"); ax.set_ylabel("Precision: share of flags that are closed")
    ax.legend(fontsize=8, frameon=False); base_ax(ax); fig.tight_layout()
    return fig


# ---------------------------------------------------------------- pages ---------------------------------
def page_summary(cmp, rep, sens):
    base = cmp[cmp.model == "always operating"].iloc[0]
    n, closed = int(base.TN + base.FN_closed_missed), int(base.FN_closed_missed)
    st.markdown("# Do funding records help tell closed startups from operating ones?")
    st.markdown(f'<p class="lede">An exploratory study of {n:,} startups. {closed:,} of them ({pct(closed / n)}) are recorded as closed. '
                'We ask whether funding amount and funding history improve classification beyond basic company facts.</p>', unsafe_allow_html=True)
    callout("<b>Read this first.</b> These are recorded labels at a status date we inferred (December 2015), not confirmed. "
            "Closure dates are unknown. Nothing here shows that closure can be predicted in advance.", "warn")

    r5 = rep[rep.operating_point == "threshold 0.5"].set_index("feature_set")
    ap = {s: float(r5.loc[s, "average_precision_mean"]) for s in SETS}
    ay = float(sens[sens.analysis == "time reference"].average_precision.iloc[0])
    chance = closed / n
    d21, d32 = ap[SETS[1]] - ap[SETS[0]], ap[SETS[2]] - ap[SETS[1]]
    st.markdown("## What we found")
    show(ruler_fig(chance, ap, ay))
    callout(f"<b>Funding amount helps a little.</b> Average precision moves from {ap[SETS[0]]:.3f} to {ap[SETS[1]]:.3f} ({d21:+.3f}) and the gain held in every one of the repeated splits. "
            f"<b>Funding history adds almost nothing</b> beyond amount ({d32:+.3f}). The year of the last funding round alone reaches {ay:.3f}, so timing explains almost as much as the funding variables.", "finding")

    c = st.columns(4)
    lr = cmp[(cmp.model == "Logistic Regression") & (cmp.operating_point == "threshold 0.5") & (cmp.feature_set == SETS[1])].iloc[0]
    c[0].markdown(stat("Always predicting operating", pct(base.accuracy), "accuracy, but finds 0 closed companies"), unsafe_allow_html=True)
    c[1].markdown(stat("Closed companies found", pct(lr.recall), f"{int(lr.TP_closed_found):,} of {closed:,} (with funding amount)"), unsafe_allow_html=True)
    c[2].markdown(stat("Flags that are false alarms", pct(lr.FP_false_alarms / lr.n_flagged, 0), f"{int(lr.FP_false_alarms):,} operating companies flagged"), unsafe_allow_html=True)
    c[3].markdown(stat("Better than chance by", f"{ap[SETS[2]] / chance:.1f}x", "average precision vs base rate"), unsafe_allow_html=True)
    st.markdown('<p class="muted">Figures from Logistic Regression at the 0.5 cut-off, split seed 42. Average precision is the mean over 6 different splits.</p>', unsafe_allow_html=True)
    st.markdown("## Why accuracy is not used to judge this")
    st.markdown(f'<div class="prose">Because only {pct(chance)} of companies are closed, a rule that always says "operating" is right {pct(base.accuracy)} of the time while finding none of them. '
                "The models score lower on accuracy because they deliberately flag many companies in order to find closed ones. Precision, recall, average precision and the confusion matrix show the real trade-off.</div>", unsafe_allow_html=True)


def page_data(grp, byyear, miss, ver, corr_all, corr_multi, vif):
    st.markdown("# Data and cohort")
    st.markdown('<div class="prose">The analysis uses the training cohort from the preparation step. Check what that selection does before relying on it.</div>', unsafe_allow_html=True)
    st.markdown("## Who is in the cohort")
    g = grp.copy(); g["closed_rate"] = g.closed_rate.map(lambda v: pct(v)); g["pct_one_round"] = g.pct_one_round.map(lambda v: pct(v, 0))
    g["median_total_funding"] = g.median_total_funding.map(lambda v: f"${v:,.0f}")
    g = g.rename(columns={"group": "Group", "n": "Companies", "closed": "Closed", "closed_rate": "Closed rate", "median_anchor_year": "Median anchor year",
                          "median_age": "Median age (yrs)", "pct_one_round": "One funding round", "median_total_funding": "Median total funding"})
    st.dataframe(g, hide_index=True)
    callout("<b>The cohort is not a random sample.</b> Companies whose last round was too recent to observe are excluded; they are mostly operating (5.5% closed vs 18.9% in the cohort). "
            "Absolute rates, including precision, do not carry over to them. The two rules that use later information remove only closed companies, but very few (36).", "warn")
    st.markdown("## Closed rate depends on when the last round happened")
    fig, ax = new_fig(8, 3.4)
    ax.bar(byyear.anchor_year, byyear.closed_rate * 100, color=INK, width=0.75); ax.set_xlabel("Year of last recorded funding round (anchor)")
    ax.set_ylabel("% recorded closed"); base_ax(ax); fig.tight_layout(); show(fig)
    st.markdown('<div class="prose">Earlier anchors had longer to close before the status date, and closure dates are unknown, so "closed" means "closed at some point before the snapshot". This is why the time check page matters.</div>', unsafe_allow_html=True)

    st.markdown("## The columns used and what they represent")
    meaning = {"country_name": "Country of the company", "company_age_years_at_anchor": "Years from founding to the last recorded funding round",
               "legacy_funding_total_usd": "Total recorded funding up to the last round (USD, log scale in the model)", "legacy_funding_known": "1 if the funding total is recorded",
               "legacy_funding_rounds": "Number of recorded funding rounds", "months_first_to_last_round": "Months between first and last recorded round (0 for one round)",
               "avg_months_between_rounds": "Span divided by (rounds minus 1); cannot be calculated for one-round companies, so it is treated as missing"}
    v = ver.copy(); v.insert(1, "What it is", v.column.map(meaning))
    v = v[["column", "What it is", "pct_missing", "n_distinct"]].rename(columns={"column": "Column", "pct_missing": "% missing", "n_distinct": "Distinct values"})
    st.dataframe(v, hide_index=True)
    callout("<b>Industry tags.</b> The 15 most common tags are used. Companies with no tag at all are not an industry; they are closed 35.7% of the time versus 17.9% for the rest, which is a data-completeness signal.", "warn")

    st.markdown("## Missing values are not neutral")
    m = miss.copy(); m["closed_rate"] = m.closed_rate.map(lambda v: pct(v)); m["value"] = m.value.map({True: "yes", False: "no"})
    m = m.pivot(index="feature", columns="value", values="closed_rate").reset_index()
    st.dataframe(m.rename(columns={"feature": "Condition", "yes": "Closed rate if yes", "no": "Closed rate if no"}), hide_index=True)

    st.markdown("## Funding variables overlap heavily")
    pick = st.radio("Which companies", ["All companies", "Multi-round companies only"], horizontal=True)
    cm = (corr_all if pick == "All companies" else corr_multi).set_index(corr_all.columns[0])
    fig, ax = new_fig(5.6, 4.1)
    im = ax.imshow(cm.values, cmap="BrBG", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=30, ha="right", fontsize=8); ax.set_yticks(range(len(cm)), cm.index, fontsize=8)
    for (i, j), val in np.ndenumerate(cm.values): ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=INK)
    for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(); show(fig)
    st.markdown('<div class="prose">The average gap is exactly span divided by (rounds minus 1). Rounds and span move together almost perfectly when one-round companies are included. Variance inflation factors among multi-round companies are below.</div>', unsafe_allow_html=True)
    st.dataframe(vif.rename(columns={vif.columns[0]: "Variable", vif.columns[1]: "VIF"}), hide_index=True)


def page_compare(cmp, oof, rep, diffs, boot, tuning):
    st.markdown("# Compare feature sets")
    st.markdown('<div class="prose">The same companies and the same four held-out folds are used for every feature set. Settings and cut-offs were chosen inside the training folds only.</div>', unsafe_allow_html=True)
    op_label = st.radio("Decision rule", list(OPS), horizontal=True)
    op = OPS[op_label]
    base = cmp[cmp.model == "always operating"].iloc[0]; lr = cmp[(cmp.model == "Logistic Regression") & (cmp.operating_point == op)].set_index("feature_set")
    rows = [dict(zip(["Feature set", "Accuracy", "Precision", "Recall", "F1", "Closed found", "Closed missed", "False alarms", "Average precision"],
                     ["Always operating (reference)", pct(base.accuracy), "0.0%", "0.0%", "0.000", "0", f"{int(base.FN_closed_missed):,}", "0", f3(base.average_precision)]))]
    for s in SETS:
        r = lr.loc[s]
        rows.append(dict(zip(rows[0].keys(), [NAMES[s], pct(r.accuracy), pct(r.precision), pct(r.recall), f3(r.f1), f"{int(r.TP_closed_found):,}", f"{int(r.FN_closed_missed):,}", f"{int(r.FP_false_alarms):,}", f3(r.average_precision)])))
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    cm = {NAMES[s]: dict(tp=lr.loc[s, "TP_closed_found"], fn=lr.loc[s, "FN_closed_missed"], fp=lr.loc[s, "FP_false_alarms"], tn=lr.loc[s, "TN"]) for s in SETS}
    st.markdown("### Confusion matrices")
    show(confusion_fig(cm))
    st.markdown('<p class="muted">Cell colour shows the share of each true group (rows), so the two rows are comparable; numbers are company counts.</p>', unsafe_allow_html=True)
    y = oof.y_closed.values
    st.markdown("### Precision and recall across all cut-offs")
    show(pr_fig(oof, y))
    callout("The three curves lie almost on top of each other. All sit above the dashed line (chance), so the models do carry some signal, but the funding variables change the curve very little.", "finding")

    st.markdown("## Is the difference real or noise?")
    r5 = rep[rep.operating_point == "threshold 0.5"].copy()
    t = pd.DataFrame({"Feature set": r5.feature_set.map(NAMES), "Splits": r5.n_splits, "Average precision (mean)": r5.average_precision_mean.map(f3), "Spread (SD)": r5.average_precision_std.map(f3),
                      "ROC-AUC (mean)": r5.roc_auc_mean.map(f3)})
    st.dataframe(t, hide_index=True)
    fig, ax = new_fig(7, 3.2)
    for k, (col, lab) in enumerate([("FS2-FS1", "Amount vs basic"), ("FS3-FS2", "History vs amount")]):
        ax.scatter(diffs[col], np.full(len(diffs), k) + np.linspace(-.12, .12, len(diffs)), color=TEAL if k == 0 else ROSE, s=40, zorder=3)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks([0, 1], ["Amount vs basic", "History vs amount"]); ax.set_ylim(-.6, 1.6)
    ax.set_xlabel("Change in average precision, one dot per random split"); base_ax(ax); fig.tight_layout(); show(fig)
    b = boot.copy(); b["comparison"] = b.comparison.str.replace("FS3_basic+amount+history", "History model").str.replace("FS2_basic+amount", "Amount model").str.replace("FS1_basic", "Basic model").str.replace("FS3s_simpler(rounds only)", "Rounds-only model")
    b["Reading"] = np.where(b.ci_includes_zero, "no clear difference", "difference is not zero")
    st.dataframe(b.assign(mean_AP_difference=b.mean_AP_difference.map(lambda v: f"{v:+.4f}"), interval=b.apply(lambda r: f"{r.ci95_low:+.4f} to {r.ci95_high:+.4f}", axis=1))
                 [["comparison", "mean_AP_difference", "interval", "Reading"]].rename(columns={"comparison": "Comparison (second minus first)", "mean_AP_difference": "Average precision change", "interval": "95% interval"}), hide_index=True)
    st.markdown('<p class="muted">The interval resamples companies only. It ignores variation from refitting the model and the time structure, so treat it as a rough guide.</p>', unsafe_allow_html=True)

    st.markdown("## Other checks")
    rf = cmp[cmp.model.str.startswith("Random Forest")]
    s2 = rf.set_index("feature_set")
    st.markdown("**Random Forest (fixed settings, no tuning).** Average precision: " + ", ".join(f"{NAMES[s]} {s2.loc[s, 'average_precision']:.3f}" for s in SETS) +
                ". The pattern is the same: amount helps slightly, history adds little.")
    other = cmp[(cmp.model == "Logistic Regression") & (cmp.operating_point == "threshold 0.5") & cmp.feature_set.isin(["FS3s_simpler(rounds only)", "FS3r_rounds+span"])]
    st.markdown("**Simpler versions of the history set** (to reduce overlap between rounds, span and gap): " + ", ".join(f"{NAMES[r.feature_set]} {r.average_precision:.3f}" for r in other.itertuples()) + ".")
    with st.expander("Settings chosen inside the training folds"):
        st.dataframe(tuning.rename(columns={"feature_set": "Feature set", "chosen_C": "Regularisation (C) per fold", "tuned_thresholds": "Cut-off per fold"}), hide_index=True)


def page_threshold(oof):
    st.markdown("# Try a threshold")
    callout("<b>Exploration only.</b> These are the pooled held-out scores. Picking a cut-off by looking at them is optimistic. The honest cut-offs are the ones chosen inside the training folds on the compare page.", "warn")
    y = oof.y_closed.values
    fs = st.selectbox("Feature set", SETS, format_func=lambda s: NAMES[s])
    p = oof[fs].values
    tab1, tab2 = st.tabs(["By score cut-off", "By share of companies flagged"])
    with tab1:
        thr = st.slider("Call a company closed when its score is at least", 0.20, 0.80, 0.50, 0.01)
        m = conf_metrics(y, p, thr)
        _readout(m, y)
        grid = np.arange(0.20, 0.801, 0.01); rows = [conf_metrics(y, p, t) for t in grid]
        fig, ax = new_fig(7.5, 3.4)
        ax.plot(grid, [r["precision"] for r in rows], color=ROSE, lw=1.8, label="Precision")
        ax.plot(grid, [r["recall"] for r in rows], color=TEAL, lw=1.8, label="Recall")
        ax.plot(grid, [r["flagged_share"] for r in rows], color=GREY, lw=1.5, ls="--", label="Share of companies flagged")
        ax.axvline(thr, color=INK, lw=1); ax.set_xlabel("Score cut-off"); ax.legend(fontsize=8, frameon=False); base_ax(ax); fig.tight_layout(); show(fig)
    with tab2:
        share = st.slider("Flag the highest-scoring", 1, 60, 10, 1, format="%d%%")
        k = int(round(len(y) * share / 100)); top = np.argsort(-p)[:k]
        pred = np.zeros(len(y), bool); pred[top] = True
        m = conf_metrics(y, pred.astype(float), 0.5)
        _readout(m, y)
        st.markdown(f'<p class="muted">Lift: the flagged group is {m["precision"] / y.mean():.1f} times as likely to be closed as a randomly chosen company.</p>', unsafe_allow_html=True)


def _readout(m, y):
    c = st.columns(4)
    c[0].markdown(stat("Closed found", f"{m['tp']:,}", f"of {int(y.sum()):,} ({pct(m['recall'])})"), unsafe_allow_html=True)
    c[1].markdown(stat("Closed missed", f"{m['fn']:,}", ""), unsafe_allow_html=True)
    c[2].markdown(stat("False alarms", f"{m['fp']:,}", f"precision {pct(m['precision'])}"), unsafe_allow_html=True)
    c[3].markdown(stat("Companies flagged", pct(m["flagged_share"], 0), f"accuracy {pct(m['accuracy'])}"), unsafe_allow_html=True)
    per = m["fp"] / m["tp"] if m["tp"] else float("nan")
    st.markdown(f'<div class="prose">At this setting the model flags {m["flagged"]:,} companies. It finds {m["tp"]:,} closed ones and raises about {per:.1f} false alarms for every closed company found.</div>', unsafe_allow_html=True)


def page_time(bands, sens):
    st.markdown("# Time check")
    st.markdown('<div class="prose">Companies whose last round was earlier had more time to close. If the funding variables mostly track timing, their apparent benefit should shrink when we compare companies funded in the same period.</div>', unsafe_allow_html=True)
    ay = sens[sens.analysis == "time reference"].iloc[0]
    callout(f"<b>A model that only knows the year of the last round reaches average precision {ay.average_precision:.3f}</b>, close to the basic model. Timing is a strong competing explanation. (Single untuned run.)", "warn")
    st.markdown("## Performance inside periods of similar age")
    order = list(dict.fromkeys(bands.band))
    pv = bands.pivot(index="band", columns="feature_set", values="average_precision").loc[order, SETS]
    info = bands.drop_duplicates("band").set_index("band").loc[order]
    fig, ax = new_fig(8, 3.6); w = 0.26; x = np.arange(len(order))
    for k, s in enumerate(SETS): ax.bar(x + (k - 1) * w, pv[s], w, color=SET_COLOR[s], label=NAMES[s])
    ax.set_xticks(x, [f"{b}\n{pct(info.loc[b, 'closed_rate'])} closed" for b in order], fontsize=8); ax.set_ylabel("Average precision"); ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
    base_ax(ax); fig.tight_layout(); show(fig)
    t = pv.rename(columns=NAMES).round(3).reset_index().rename(columns={"band": "Year of last round"}); t.insert(1, "Companies", info.n.values)
    st.dataframe(t, hide_index=True)
    callout("Inside each period the three feature sets are almost identical. The small overall gain from funding amount is therefore partly about <i>when</i> companies were funded, not only <i>how</i> they were funded.", "finding")

    st.markdown("## Does the conclusion depend on the cohort rules?")
    st.markdown('<p class="muted">Untuned Logistic Regression, same method for every row. Read the direction, not the exact values.</p>', unsafe_allow_html=True)
    s = sens[sens.analysis.isin(["cohort rule", "feature handling"])].copy()
    s["variant"] = s.variant.replace({"primary": "Primary cohort", "no_censoring_rule": "No recent-company exclusion", "keep_contradicted_closed": "Keep 'closed but funded later'",
                                      "anchor_2011_2012": "Last round in 2011-2012 only", "anchor_to_2010": "Last round up to 2010 only"})
    pv2 = s.pivot_table(index=["variant", "n", "closed_rate"], columns="feature_set", values="average_precision").reset_index()
    pv2["Funding gain (history vs basic)"] = (pv2[SETS[2]] - pv2[SETS[0]]).map(lambda v: f"{v:+.3f}")
    pv2 = pv2.rename(columns={**NAMES, "variant": "Variant", "n": "Companies", "closed_rate": "Closed rate"})
    for c in NAMES.values():
        if c in pv2: pv2[c] = pv2[c].map(f3)
    st.dataframe(pv2[["Variant", "Companies", "Closed rate"] + [NAMES[x] for x in SETS] + ["Funding gain (history vs basic)"]], hide_index=True)


def page_coef(cfs, vif):
    st.markdown("# Coefficients")
    callout("<b>These are associations learned by the model, not causes.</b> They describe patterns in recorded labels. When variables overlap, as rounds, span and gap do, individual coefficients become unstable and should not be read one by one.", "warn")
    pick = st.radio("Model", ["With funding history", "Simpler (rounds only)", "Basic only"], horizontal=True)
    df = {"With funding history": cfs["FS3"], "Simpler (rounds only)": cfs["FS3s"], "Basic only": cfs["FS1"]}[pick].copy()
    df = df.rename(columns={df.columns[0]: "name"})
    df["Variable"] = df.name.map(pretty)
    funding_key = ("amount__", "known__", "rounds__", "span__", "gap__")
    df["is_funding"] = df.name.str.startswith(funding_key)
    only = st.toggle("Show funding variables only", value=False) if pick != "Basic only" else False
    if only: df = df[df.is_funding]
    else:
        top = df.reindex(df.mean_coef.abs().sort_values(ascending=False).index).head(14).index
        df = df[df.index.isin(top) | df.is_funding]
    df = df.sort_values("mean_coef")
    df["Stability"] = np.where((df.folds_same_sign == 4) & (df.sd_across_folds < df.mean_coef.abs()), "consistent", "unstable")
    fig, ax = new_fig(8, max(3.2, 0.34 * len(df) + 1)); cols = np.where(df.mean_coef > 0, ROSE, TEAL)
    bars = ax.barh(df.Variable, df.mean_coef, xerr=df.sd_across_folds, color=cols, alpha=.85, error_kw=dict(ecolor=INK, lw=1))
    for b, f in zip(bars, df.is_funding): b.set_edgecolor(INK if f else "none"); b.set_linewidth(2 if f else 0)
    ax.axvline(0, color=INK, lw=1); ax.set_xlabel("Coefficient (log-odds); bar = mean over 4 folds, whisker = spread across folds")
    base_ax(ax); fig.tight_layout(); show(fig)
    st.markdown('<p class="muted">Rose pushes the model toward "closed", teal toward "operating". Outlined bars are funding variables. Numeric variables are standardised, so a coefficient is the change for one standard deviation.</p>', unsafe_allow_html=True)
    out = df[["Variable", "mean_coef", "sd_across_folds", "folds_same_sign", "odds_ratio", "Stability"]].iloc[::-1].copy()
    out["mean_coef"] = out.mean_coef.map(lambda v: f"{v:+.3f}"); out["sd_across_folds"] = out.sd_across_folds.map(f3); out["odds_ratio"] = out.odds_ratio.map(lambda v: f"{v:.2f}")
    st.dataframe(out.rename(columns={"mean_coef": "Coefficient", "sd_across_folds": "Spread across folds", "folds_same_sign": "Folds with same sign (of 4)", "odds_ratio": "Odds ratio"}), hide_index=True)
    callout("The largest coefficients are for country, industry and missing-data markers, not for funding. Funding variables have small coefficients, and rounds and span point in opposite directions even though they are almost the same measurement. That is the instability to expect from overlapping variables.", "finding")


def page_limits():
    st.markdown("# Limits")
    c = st.columns(2)
    with c[0]:
        st.markdown("### Checked in the data")
        st.markdown("- Every requested column exists, with the missing-value shares shown on the data page.\n- The cohort is not a random sample, and its closed rate depends on when the last round happened.\n"
                    "- Rounds, span and gap overlap heavily.\n- The same companies and folds were used for each feature set, with tuning inside training folds.\n"
                    "- Results held across six different random splits and several cohort rules.")
    with c[1]:
        st.markdown("### Assumed, not confirmed")
        st.markdown("- The status date (December 2015) is inferred from the latest funding date in the legacy record.\n- Closure dates are unavailable.\n- The anchor is the last recorded round, so this is not forward-looking prediction.\n"
                    "- The recent-company exclusion depends on the inferred date; two rules use information from after the snapshot.\n- Company matching between sources and alias merges are unverified.\n"
                    "- Unknown country and unknown category are data-completeness markers whose meaning is uncertain.")
    callout("<b>What this study can and cannot say.</b> It describes how recorded funding characteristics relate to recorded status. It does not show that closure within any time window, or future failure, can be predicted, and the models should not be used to judge individual companies.", "closed")
    st.markdown("### Re-run the analysis")
    st.code("python run_exploratory_analysis.py --data company_anchor.csv --stage primary\npython -m streamlit run app.py", language="powershell")


# ---------------------------------------------------------------- main ----------------------------------
def main():
    st.set_page_config(page_title="StartupLens results explorer", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    need_files()
    with st.sidebar:
        st.markdown("### StartupLens")
        st.caption("Funding records and recorded startup status: exploratory results")
        page = st.radio("Page", PAGES, label_visibility="collapsed")
        st.caption("Reads the files in the results folder. It does not train models or score companies.")
    cmp, oof = load("model_comparison_primary.csv"), load("oof_predictions_primary.csv")
    if page == "Summary": page_summary(cmp, load("repeats_summary.csv"), load("sensitivity_analyses.csv"))
    elif page == "Data and cohort":
        page_data(load("cohort_selection_groups.csv"), load("closed_rate_by_anchor_year.csv"), load("missingness_vs_outcome.csv"), load("feature_verification.csv"),
                  load("correlations_spearman_all.csv"), load("correlations_spearman_multiround.csv"), load("vif_funding_features.csv"))
    elif page == "Compare feature sets":
        page_compare(cmp, oof, load("repeats_summary.csv"), load("repeats_AP_differences_by_seed.csv"), load("bootstrap_AP_differences.csv"), load("tuning_choices_primary.csv"))
    elif page == "Try a threshold": page_threshold(oof)
    elif page == "Time check": page_time(load("evaluation_by_anchor_band.csv"), load("sensitivity_analyses.csv"))
    elif page == "Coefficients":
        page_coef({k: load(f"coefficients_{k}_folds.csv") for k in ("FS3", "FS3s", "FS1")}, load("vif_funding_features.csv"))
    else: page_limits()


main()
