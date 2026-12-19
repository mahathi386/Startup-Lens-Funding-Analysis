#!/usr/bin/env python3
"""
Exploratory analysis: do recorded funding characteristics improve classification of recorded
closed vs operating startups, compared with basic company characteristics alone?

Stages (run in order; each writes to results/ so they can be run separately):
    assess    verify columns, describe cohort-selection effects, collinearity
    primary   nested-CV comparison of the feature sets (same companies, same stratified 4-fold splits)
    sens      sensitivity analyses (cohort rules, extra features, time bands, bootstrap)
    repeats   repeat the primary comparison with other random splits
    figures   figures from saved results
Usage:  python run_exploratory_analysis.py --data company_anchor.csv --stage primary
EXPLORATORY ANALYSIS OF RECORDED LABELS. It does not estimate closure within 36 months or future failure.
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "y_closed"
N_INDUSTRIES = 15
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SEED = 42

# ---------------------------------------------------------------- explicit feature list ------------
AGE, CTRY = "company_age_years_at_anchor", "country_name"
AMT, KNOWN = "legacy_funding_total_usd", "legacy_funding_known"
RNDS, SPAN, GAP = "legacy_funding_rounds", "months_first_to_last_round", "avg_months_between_rounds"
FEATURE_BLOCKS = {                       # block -> raw columns it needs
    "country": [CTRY], "age": [AGE], "amount": [AMT, KNOWN],
    "rounds": [RNDS], "span": [SPAN], "gap": [GAP],
}
FEATURE_SETS = {                         # each set extends the previous one
    "FS1_basic":              ["country", "industry", "age"],
    "FS2_basic+amount":       ["country", "industry", "age", "amount"],
    "FS3_basic+amount+history": ["country", "industry", "age", "amount", "rounds", "span", "gap"],
    "FS3s_simpler(rounds only)": ["country", "industry", "age", "amount", "rounds"],
    "FS3r_rounds+span":       ["country", "industry", "age", "amount", "rounds", "span"],
}
MAIN_SETS = ["FS1_basic", "FS2_basic+amount", "FS3_basic+amount+history"]
# Columns that must NEVER enter X: identifiers, labels, zombie flag, cohort-selection fields, post-snapshot / outcome fields
FORBIDDEN = {
    "master_company_id", "canonical_name", "domain", "y_closed", "y_closed_or_zombie", "zombie_candidate",
    "in_training_cohort", "exclusion_reason", "label_conflict", "status_snapshot_date", "months_observed_after_anchor",
    "post_snapshot_rounds_n", "alive_confirmed_after_snapshot", "closed_but_funded_after_snapshot", "horizon_months",
    "anchor_date", "anchor_year", "last_funding_date", "first_funding_date", "founded_date",
}


def _log10(x): return np.log10(np.clip(x, 1, None))
def _log1p(x): return np.log1p(np.clip(x, 0, None))
def _cap8(x): return np.clip(x, 1, 8)


def num_block(func, indicator):
    """stateless transform -> learned scaling (mean 0) -> impute missing with 0 (= training mean) + optional 'was missing' flag."""
    return Pipeline([("f", FunctionTransformer(func, feature_names_out="one-to-one")), ("s", StandardScaler()),
                     ("i", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=indicator))])


def build_pre(blocks, industries, age_indicator=True, extra=()):
    t = []
    if "country" in blocks:
        t.append(("country", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                       ("o", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                                                           sparse_output=False))]), [CTRY]))
    if "industry" in blocks: t.append(("industry", "passthrough", list(industries)))
    if "age" in blocks: t.append(("age", num_block(lambda x: x, age_indicator), [AGE]))
    if "amount" in blocks:
        t.append(("amount", num_block(_log10, False), [AMT])); t.append(("known", "passthrough", [KNOWN]))
    if "rounds" in blocks: t.append(("rounds", Pipeline([("f", FunctionTransformer(_cap8, feature_names_out="one-to-one")), ("s", StandardScaler())]), [RNDS]))
    if "span" in blocks: t.append(("span", num_block(_log1p, False), [SPAN]))
    if "gap" in blocks: t.append(("gap", num_block(_log1p, True), [GAP]))   # indicator = gap not calculable (one-round)
    for e in extra: t.append((e, "passthrough", [e]))
    return ColumnTransformer(t, remainder="drop")


def raw_columns(blocks, industries, extra=()):
    cols = []
    for b in blocks:
        cols += industries if b == "industry" else FEATURE_BLOCKS[b]
    cols += list(extra)
    assert not (set(cols) & FORBIDDEN), f"forbidden columns in X: {set(cols) & FORBIDDEN}"
    return cols


def lr_pipe(blocks, industries, age_indicator=True, extra=(), C=1.0):
    return Pipeline([("pre", build_pre(blocks, industries, age_indicator, extra)),
                     ("clf", LogisticRegression(class_weight="balanced", C=C, max_iter=3000))])


# ---------------------------------------------------------------- data --------------------------------
def load(path):
    a = pd.read_csv(path)
    a["exclusion_reason"] = a.exclusion_reason.fillna("")
    a[CTRY] = a[CTRY].astype(object).where(a[CTRY].notna(), np.nan)
    a[KNOWN] = a[KNOWN].astype(int)
    for c in [c for c in a.columns if c.startswith("cat_")] + ["category_known", "founded_date_missing"]:
        a[c] = a[c].astype(int)
    return a


def cohort(a, variant="primary"):
    er = a.exclusion_reason
    m = {"primary": a.in_training_cohort,
         "no_censoring_rule": ~(er.str.contains("alias_group") | er.str.contains("closed_status_contradicted")),
         "keep_contradicted_closed": ~(er.str.contains("censored") | er.str.contains("alias_group")),
         "anchor_2011_2012": a.in_training_cohort & a.anchor_year.isin([2011, 2012]),
         "anchor_to_2010": a.in_training_cohort & (a.anchor_year <= 2010)}[variant]
    return a[m].reset_index(drop=True)


def top_industries(c, k=N_INDUSTRIES):
    # chosen by prevalence only (no outcome used), once, on the analysis cohort
    return c[[x for x in c.columns if x.startswith("cat_")]].mean().sort_values(ascending=False).head(k).index.tolist()


# ---------------------------------------------------------------- metrics -----------------------------
def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[int(np.argmax(f1))])


def summarize(y, p, folds, thr):
    pred = np.zeros(len(y), int)
    for (_, te), t in zip(folds, thr): pred[te] = p[te] >= t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    k = int(round(0.10 * len(y))); top = np.argsort(-p)[:k]
    ap_f = [average_precision_score(y[te], p[te]) for _, te in folds]
    return dict(accuracy=(tp + tn) / len(y), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred, zero_division=0),
                TP_closed_found=int(tp), FN_closed_missed=int(fn), FP_false_alarms=int(fp), TN=int(tn),
                n_flagged=int(pred.sum()), average_precision=average_precision_score(y, p),
                AP_fold_mean=np.mean(ap_f), AP_fold_sd=np.std(ap_f, ddof=1), roc_auc=roc_auc_score(y, p),
                precision_top10pct=y[top].mean(), recall_top10pct=y[top].sum() / y.sum())


def baseline_row(y):
    n, pos = len(y), int(y.sum())
    return dict(accuracy=1 - pos / n, precision=0.0, recall=0.0, f1=0.0, TP_closed_found=0, FN_closed_missed=pos,
                FP_false_alarms=0, TN=n - pos, n_flagged=0, average_precision=pos / n, AP_fold_mean=pos / n,
                AP_fold_sd=0.0, roc_auc=0.5, precision_top10pct=pos / n, recall_top10pct=0.10)


# ---------------------------------------------------------------- nested evaluation -------------------
def nested_lr(X, y, folds, blocks, industries, seed, age_indicator=True, extra=()):
    """Outer folds = evaluation only. Inside each outer-training part: choose C by inner 3-fold CV (average precision)
    and choose the F1-maximising threshold from inner out-of-fold predictions. Test fold never touched."""
    cols = raw_columns(blocks, industries, extra)
    p = np.full(len(y), np.nan); thr, Cs, coefs = [], [], []
    for k, (tr, te) in enumerate(folds):
        Xtr, Xte, ytr = X.iloc[tr][cols], X.iloc[te][cols], y[tr]
        gs = GridSearchCV(lr_pipe(blocks, industries, age_indicator, extra), {"clf__C": C_GRID}, scoring="average_precision",
                          cv=StratifiedKFold(3, shuffle=True, random_state=seed + k), n_jobs=1, refit=True).fit(Xtr, ytr)
        inner = cross_val_predict(clone(gs.best_estimator_), Xtr, ytr, method="predict_proba",
                                  cv=StratifiedKFold(3, shuffle=True, random_state=seed + 100 + k))[:, 1]
        thr.append(best_f1_threshold(ytr, inner)); Cs.append(gs.best_params_["clf__C"])
        p[te] = gs.best_estimator_.predict_proba(Xte)[:, 1]
        names = gs.best_estimator_.named_steps["pre"].get_feature_names_out()
        coefs.append(pd.Series(gs.best_estimator_.named_steps["clf"].coef_[0], index=names, name=f"fold{k+1}"))
    return p, thr, Cs, pd.concat(coefs, axis=1)


def quick_lr(X, y, folds, blocks, industries, C=0.1, age_indicator=True, extra=()):
    """Untuned (fixed C) pooled out-of-fold probabilities - used only for sensitivity checks."""
    cols = raw_columns(blocks, industries, extra)
    p = np.zeros(len(y))
    for tr, te in folds:
        m = lr_pipe(blocks, industries, age_indicator, extra, C).fit(X.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(X.iloc[te][cols])[:, 1]
    return p


def rf_oof(X, y, folds, blocks, industries):
    cols = raw_columns(blocks, industries); p = np.zeros(len(y))
    for tr, te in folds:
        pipe = Pipeline([("pre", build_pre(blocks, industries)),
                         ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=25, class_weight="balanced_subsample",
                                                         n_jobs=1, random_state=0))]).fit(X.iloc[tr][cols], y[tr])
        p[te] = pipe.predict_proba(X.iloc[te][cols])[:, 1]
    return p


# ---------------------------------------------------------------- stages ------------------------------
def stage_assess(a, out):
    c = cohort(a)
    need = [CTRY, AGE, AMT, KNOWN, RNDS, SPAN, GAP, TARGET, "in_training_cohort"]
    rows = []
    for col in need[:-2]:
        s = c[col]
        rows.append(dict(column=col, present=col in a.columns, dtype=str(s.dtype), pct_missing=round(100 * s.isna().mean(), 1),
                         min=s.min() if s.dtype != object else None, median=s.median() if s.dtype != object else None,
                         max=s.max() if s.dtype != object else None, n_distinct=s.nunique()))
    pd.DataFrame(rows).to_csv(out / "feature_verification.csv", index=False)
    g = a.exclusion_reason.map(lambda s: "IN COHORT" if s == "" else ("censored (<36m before snapshot)" if "censored" in s else s))
    grp = a.assign(group=g).groupby("group").agg(n=(TARGET, "size"), closed=(TARGET, "sum"), closed_rate=(TARGET, "mean"),
          median_anchor_year=("anchor_year", "median"), median_age=(AGE, "median"), pct_one_round=(RNDS, lambda s: (s == 1).mean()),
          median_total_funding=(AMT, "median")).round(3)
    grp.to_csv(out / "cohort_selection_groups.csv")
    c.groupby("anchor_year")[TARGET].agg(n="size", closed_rate="mean").round(3).to_csv(out / "closed_rate_by_anchor_year.csv")
    miss = []
    for nm, col in [("age missing", c[AGE].isna()), ("funding total unknown", c[KNOWN] == 0), ("country missing", c[CTRY].isna()),
                    ("no category tag", c.category_known == 0), ("one-round company", c[RNDS] == 1)]:
        for v, gg in c.groupby(col)[TARGET]: miss.append(dict(feature=nm, value=bool(v), n=len(gg), closed_rate=round(gg.mean(), 3)))
    pd.DataFrame(miss).to_csv(out / "missingness_vs_outcome.csv", index=False)
    d = pd.DataFrame({"log10_total": np.log10(c[AMT]), "rounds": c[RNDS], "span_months": c[SPAN], "avg_gap_months": c[GAP], "age": c[AGE]})
    d.corr(method="spearman").round(2).to_csv(out / "correlations_spearman_all.csv")
    d[d.rounds > 1].corr(method="spearman").round(2).to_csv(out / "correlations_spearman_multiround.csv")
    m = d.dropna(subset=["log10_total", "span_months", "avg_gap_months"]); m = m[m.rounds > 1]
    z = (m[["log10_total", "rounds", "span_months", "avg_gap_months"]] - m[["log10_total", "rounds", "span_months", "avg_gap_months"]].mean()) / m[["log10_total", "rounds", "span_months", "avg_gap_months"]].std()
    vif = {col: 1 / (1 - LinearRegression().fit(z.drop(columns=col), z[col]).score(z.drop(columns=col), z[col])) for col in z.columns}
    pd.Series(vif, name="VIF_multiround_companies").round(2).to_csv(out / "vif_funding_features.csv")
    print(pd.DataFrame(rows).to_string(index=False)); print(grp.to_string()); print(pd.Series(vif).round(2).to_dict())
    print("rounds one vs multi closed rate:", c[c[RNDS] == 1][TARGET].mean().round(3), c[c[RNDS] > 1][TARGET].mean().round(3))


def stage_primary(a, out):
    c = cohort(a); y = c[TARGET].values; ind = top_industries(c)
    json.dump(ind, open(out / "industry_columns.json", "w"))
    folds = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(c, y))
    rows, oof, coefs, info = [], pd.DataFrame({"company": c.master_company_id, "y_closed": y, "anchor_year": c.anchor_year}), {}, []
    rows.append(dict(model="always operating", feature_set="(reference)", operating_point="predict 0 for everyone", **baseline_row(y)))
    for name in FEATURE_SETS:
        t0 = time.time()
        p, thr, Cs, cf = nested_lr(c, y, folds, FEATURE_SETS[name], ind, SEED)
        oof[name] = p; coefs[name] = cf; info.append(dict(feature_set=name, chosen_C=str(Cs), tuned_thresholds=str(np.round(thr, 3).tolist())))
        rows.append(dict(model="Logistic Regression", feature_set=name, operating_point="threshold 0.5", **summarize(y, p, folds, [0.5] * 4)))
        rows.append(dict(model="Logistic Regression", feature_set=name, operating_point="threshold tuned inside training folds", **summarize(y, p, folds, thr)))
        print(name, "done", round(time.time() - t0), "s | C:", Cs, "| thr:", np.round(thr, 3))
    for name in MAIN_SETS:
        p = rf_oof(c, y, folds, FEATURE_SETS[name], ind); oof["RF_" + name] = p
        rows.append(dict(model="Random Forest (fixed settings)", feature_set=name, operating_point="threshold 0.5", **summarize(y, p, folds, [0.5] * 4)))
    pd.DataFrame(rows).to_csv(out / "model_comparison_primary.csv", index=False)
    oof.to_csv(out / "oof_predictions_primary.csv", index=False)
    pd.DataFrame(info).to_csv(out / "tuning_choices_primary.csv", index=False)
    pd.DataFrame({"fold": range(1, 5), "n_test": [len(te) for _, te in folds], "closed_in_test": [int(y[te].sum()) for _, te in folds]}).to_csv(out / "fold_sizes.csv", index=False)
    for name in ("FS3_basic+amount+history", "FS3s_simpler(rounds only)", "FS1_basic"):
        cf = coefs[name]; s = pd.DataFrame({"mean_coef": cf.mean(axis=1), "sd_across_folds": cf.std(axis=1),
                                            "folds_same_sign": cf.apply(lambda r: int(max((r > 0).sum(), (r < 0).sum())), axis=1),
                                            "n_folds_present": cf.notna().sum(axis=1)})
        s["odds_ratio"] = np.exp(s.mean_coef); s.sort_values("mean_coef", key=abs, ascending=False).to_csv(out / f"coefficients_{name.split('_')[0]}_folds.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).drop(columns=["AP_fold_mean", "TN"]).round(3).to_string(index=False))


def paired_bootstrap(y, pa, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0: continue
        d.append(average_precision_score(y[i], pb[i]) - average_precision_score(y[i], pa[i]))
    return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)


def stage_sens(a, out):
    base = cohort(a); ind = top_industries(base); oof = pd.read_csv(out / "oof_predictions_primary.csv"); y0 = oof.y_closed.values
    res = []
    # (1) cohort-rule variants: same untuned LR (C=0.1), same splits within each variant
    for var in ["primary", "no_censoring_rule", "keep_contradicted_closed", "anchor_2011_2012", "anchor_to_2010"]:
        c = cohort(a, var); y = c[TARGET].values; folds = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(c, y)); r = {}
        for name in MAIN_SETS:
            p = quick_lr(c, y, folds, FEATURE_SETS[name], ind); s = summarize(y, p, folds, [0.5] * 4)
            r[name] = s; res.append(dict(analysis="cohort rule", variant=var, n=len(c), closed_rate=round(y.mean(), 3), feature_set=name,
                                         average_precision=s["average_precision"], roc_auc=s["roc_auc"], precision_top10pct=s["precision_top10pct"], recall_top10pct=s["recall_top10pct"]))
        print(var, len(c), {k: round(v["average_precision"], 3) for k, v in r.items()})
    # (2) extra features / age handling, on the primary cohort
    c = base; y = c[TARGET].values; folds = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(c, y))
    for label, kw in [("add category_known flag", dict(extra=("category_known",))), ("age: no missing indicator", dict(age_indicator=False))]:
        for name in MAIN_SETS:
            p = quick_lr(c, y, folds, FEATURE_SETS[name], ind, **kw); s = summarize(y, p, folds, [0.5] * 4)
            res.append(dict(analysis="feature handling", variant=label, n=len(c), closed_rate=round(y.mean(), 3), feature_set=name,
                            average_precision=s["average_precision"], roc_auc=s["roc_auc"], precision_top10pct=s["precision_top10pct"], recall_top10pct=s["recall_top10pct"]))
    # (3) time reference: anchor year alone (diagnostic, NOT a feature of the main models)
    ay = np.zeros(len(y))
    for tr, te in folds:
        m = Pipeline([("s", StandardScaler()), ("l", LogisticRegression(class_weight="balanced"))]).fit(c.loc[tr, ["anchor_year"]], y[tr])
        ay[te] = m.predict_proba(c.loc[te, ["anchor_year"]])[:, 1]
    s = summarize(y, ay, folds, [0.5] * 4)
    res.append(dict(analysis="time reference", variant="anchor_year ONLY", n=len(c), closed_rate=round(y.mean(), 3), feature_set="(anchor year)",
                    average_precision=s["average_precision"], roc_auc=s["roc_auc"], precision_top10pct=s["precision_top10pct"], recall_top10pct=s["recall_top10pct"]))
    pd.DataFrame(res).to_csv(out / "sensitivity_analyses.csv", index=False)
    # (4) evaluation inside anchor-year bands, using the primary (nested) out-of-fold predictions
    bands = {"<=2008": oof.anchor_year <= 2008, "2009-2010": oof.anchor_year.between(2009, 2010), "2011": oof.anchor_year == 2011, "2012": oof.anchor_year == 2012}
    br = []
    for b, m in bands.items():
        yy = y0[m.values]
        for name in MAIN_SETS:
            br.append(dict(band=b, n=int(m.sum()), closed_rate=round(yy.mean(), 3), feature_set=name, average_precision=average_precision_score(yy, oof.loc[m, name]), roc_auc=roc_auc_score(yy, oof.loc[m, name])))
    pd.DataFrame(br).to_csv(out / "evaluation_by_anchor_band.csv", index=False)
    # (5) paired bootstrap of AP differences (resamples companies; ignores model-fitting variability)
    bt = []
    for a_, b_ in [("FS1_basic", "FS2_basic+amount"), ("FS2_basic+amount", "FS3_basic+amount+history"), ("FS1_basic", "FS3_basic+amount+history"), ("FS2_basic+amount", "FS3s_simpler(rounds only)")]:
        m_, lo, hi = paired_bootstrap(y0, oof[a_].values, oof[b_].values)
        bt.append(dict(comparison=f"{b_} minus {a_}", mean_AP_difference=m_, ci95_low=lo, ci95_high=hi, ci_includes_zero=bool(lo <= 0 <= hi)))
    pd.DataFrame(bt).to_csv(out / "bootstrap_AP_differences.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(res).round(3).to_string(index=False)); print(pd.DataFrame(br).round(3).to_string(index=False)); print(pd.DataFrame(bt).round(4).to_string(index=False))


def stage_repeats(a, out, seeds):
    c = cohort(a); y = c[TARGET].values; ind = top_industries(c); rows = []
    for sd in seeds:
        folds = list(StratifiedKFold(4, shuffle=True, random_state=sd).split(c, y))
        for name in ["FS1_basic", "FS2_basic+amount", "FS3_basic+amount+history", "FS3s_simpler(rounds only)"]:
            p, thr, Cs, _ = nested_lr(c, y, folds, FEATURE_SETS[name], ind, sd)
            for op, t in [("threshold 0.5", [0.5] * 4), ("tuned threshold", thr)]:
                rows.append(dict(seed=sd, feature_set=name, operating_point=op, **{k: v for k, v in summarize(y, p, folds, t).items() if k in ("precision", "recall", "f1", "average_precision", "roc_auc", "TP_closed_found", "FP_false_alarms")}))
        print("seed", sd, "done", flush=True)
    new = pd.DataFrame(rows); f = out / "repeats_raw.csv"
    new = pd.concat([pd.read_csv(f), new]) if f.exists() else new
    new.drop_duplicates(["seed", "feature_set", "operating_point"], keep="last").to_csv(f, index=False)


def stage_summarise_repeats(out):
    r = pd.read_csv(out / "repeats_raw.csv")
    s = r.groupby(["feature_set", "operating_point"]).agg(n_splits=("seed", "nunique"), **{f"{m}_{f}": (m, f) for m in ("average_precision", "roc_auc", "precision", "recall", "f1") for f in ("mean", "std")}).round(3)
    s.to_csv(out / "repeats_summary.csv"); pd.set_option("display.width", 250, "display.max_columns", 30); print(s.to_string())
    w = r[r.operating_point == "threshold 0.5"].pivot(index="seed", columns="feature_set", values="average_precision")
    d = pd.DataFrame({"FS2-FS1": w["FS2_basic+amount"] - w["FS1_basic"], "FS3-FS2": w["FS3_basic+amount+history"] - w["FS2_basic+amount"], "FS3-FS1": w["FS3_basic+amount+history"] - w["FS1_basic"]})
    d.round(4).to_csv(out / "repeats_AP_differences_by_seed.csv"); print(d.round(4).to_string())


def stage_figures(a, out, figs):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    oof = pd.read_csv(out / "oof_predictions_primary.csv"); y = oof.y_closed.values; cmp_ = pd.read_csv(out / "model_comparison_primary.csv")
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for name, col in zip(MAIN_SETS, ["#7f7f7f", "#1f77b4", "#d62728"]):
        pr, rc, _ = precision_recall_curve(y, oof[name]); keep = rc >= 0.01; ax.plot(rc[keep], pr[keep], color=col, label=f"{name} (AP {average_precision_score(y, oof[name]):.3f})")
    ax.axhline(y.mean(), color="k", ls="--", lw=1, label=f"always-operating / chance (AP {y.mean():.3f})")
    ax.set_ylim(0, 0.8); ax.set_xlabel("Recall (closed companies found; curve shown from 1%)"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall: three feature sets, same companies and folds"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs / "precision_recall_curves.png", dpi=160); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, name in zip(axs, MAIN_SETS):
        r = cmp_[(cmp_.feature_set == name) & (cmp_.operating_point == "threshold tuned inside training folds")].iloc[0]
        m = np.array([[r.TN, r.FP_false_alarms], [r.FN_closed_missed, r.TP_closed_found]]); ax.imshow(m, cmap="Blues")
        for (i, j), v in np.ndenumerate(m): ax.text(j, i, f"{int(v):,}", ha="center", va="center", color="white" if v > m.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred. operating", "pred. closed"]); ax.set_yticks([0, 1], ["operating", "closed"]); ax.set_title(name, fontsize=9)
    fig.suptitle("Confusion matrices (threshold chosen inside training folds)", fontsize=10); fig.tight_layout(); fig.savefig(figs / "confusion_matrices.png", dpi=160); plt.close(fig)
    allc = pd.read_csv(out / "coefficients_FS3_folds.csv", index_col=0)
    fund = [i for i in allc.index if i.split("__")[0] in ("amount", "known", "rounds", "span", "gap")]
    cf = allc.loc[list(dict.fromkeys(allc.head(12).index.tolist() + fund))].sort_values("mean_coef")
    lab = [i.split("__", 1)[1].replace("country_name_", "country: ").replace("cat_", "industry: ").replace("missingindicator_", "MISSING: ") if "__" in i else i for i in cf.index]
    isf = cf.index.isin(fund)
    fig, ax = plt.subplots(figsize=(9, 6.2))
    bars = ax.barh(lab, cf.mean_coef, xerr=cf.sd_across_folds, color=np.where(cf.mean_coef > 0, "#d62728", "#1f77b4"), alpha=.8)
    for b, f in zip(bars, isf): b.set_edgecolor("black" if f else "none"); b.set_linewidth(2.0 if f else 0)
    ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Coefficient (log-odds)\nbars = mean of 4 folds, whiskers = SD across folds"); ax.set_title("Funding-history model: largest coefficients + all funding variables (black outline)\nAssociations, not causes", fontsize=10)
    fig.tight_layout(); fig.savefig(figs / "coefficients_FS3.png", dpi=160); plt.close(fig)
    r = pd.read_csv(out / "closed_rate_by_anchor_year.csv"); fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(r.anchor_year, r.closed_rate * 100, color="#555"); ax.set_xlabel("Year of last recorded funding round (anchor)"); ax.set_ylabel("% recorded closed"); ax.set_title("Cohort: recorded-closed rate falls for later anchors\n(earlier anchors had longer to close)", fontsize=9); fig.tight_layout(); fig.savefig(figs / "closed_rate_by_anchor_year.png", dpi=160); plt.close(fig)
    print("figures saved")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="company_anchor.csv"); ap.add_argument("--out", default="results")
    ap.add_argument("--stage", required=True, choices=["assess", "primary", "sens", "repeats", "repeats_summary", "figures"]); ap.add_argument("--seeds", default="43,44,45,46,47")
    g = ap.parse_args(); out = Path(g.out); out.mkdir(exist_ok=True, parents=True); figs = out.parent / "figures"; figs.mkdir(exist_ok=True)
    a = load(g.data)
    {"assess": lambda: stage_assess(a, out), "primary": lambda: stage_primary(a, out), "sens": lambda: stage_sens(a, out),
     "repeats": lambda: stage_repeats(a, out, [int(s) for s in g.seeds.split(",")]), "repeats_summary": lambda: stage_summarise_repeats(out),
     "figures": lambda: stage_figures(a, out, figs)}[g.stage]()
