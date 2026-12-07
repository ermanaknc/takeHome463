"""Export results to LaTeX for the report.

Reads the CSV files in outputs/tables/ (and a few structural counts from the raw data)
and writes:
  report/generated/numbers.tex  -> one LaTeX macro per number used in the text
  report/generated/tab_*.tex    -> LaTeX tables

No number in the report is typed by hand: every number comes from this script.
Run from the project root:  .venv/bin/python src/make_report_tables.py
"""
import re
from pathlib import Path

import pandas as pd

from preprocessing import load_data

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
OUT = ROOT / "report" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

macros = {}


def signed(x):
    """Format a difference with sign; tiny values are shown as 0.000 instead of -0.000."""
    return "0.000" if abs(x) < 0.0005 else f"{x:+.3f}"


def num(name, value, fmt="{:,}"):
    """Register a LaTeX macro \\name with a formatted value."""
    assert name.isalpha(), f"LaTeX macro names may only contain letters: {name}"
    text = re.sub(r"^-(0\.0+)$", r"\1", fmt.format(value)).replace(",", "{,}")  # no negative zero
    macros[name] = text


def esc(text):
    """Escape characters that have a special meaning in LaTeX."""
    text = str(text)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        if a == "\\":
            continue
        text = text.replace(a, b)
    return text


def write_table(name, header, rows, colspec, caption, label, note=None, size=r"\small"):
    lines = [r"\begin{table}[H]", r"\centering", size,
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {note}}}")
    lines.append(r"\end{table}")
    text = re.sub(r"(?<![\w.])-(0\.0+)(?![\d])", r"\1", "\n".join(lines))  # no negative zero
    (OUT / f"{name}.tex").write_text(text + "\n")


# ---------------------------------------------------------------- Q1(a) audit
X, y = load_data()
df = X.assign(y=y)
n = len(df)
summary = pd.read_csv(TABLES / "q1a_summary.csv", index_col=0)["value"]

num("NRows", n)
num("NFeatures", X.shape[1])
num("NNumeric", int(summary["n_numeric"]))
num("NCategorical", int(summary["n_categorical"]))
num("NYes", int(y.sum()))
num("NNo", int((y == 0).sum()))
num("PctYes", y.mean() * 100, "{:.1f}")
num("PctNo", (1 - y.mean()) * 100, "{:.1f}")
num("ImbalanceRatio", (y == 0).sum() / y.sum(), "{:.2f}")
num("NEmptyCells", int(X.isna().sum().sum()))
num("NUnknownCells", int((X == "unknown").sum().sum()))
num("NDuplicates", int(df.duplicated().sum()))

unknown_names = {"poutcome": "Poutcome", "contact": "Contact", "education": "Education", "job": "Job"}
for col, mname in unknown_names.items():
    k = int((X[col] == "unknown").sum())
    num(f"Unknown{mname}", k)
    num(f"UnknownPct{mname}", k / n * 100, "{:.1f}")

not_contacted = X["pdays"] == -1
num("NNotContacted", int(not_contacted.sum()))
num("PctNotContacted", not_contacted.mean() * 100, "{:.1f}")
num("NPoutUnknownContacted", int(((X["poutcome"] == "unknown") & ~not_contacted).sum()))
num("NBalanceNeg", int((X["balance"] < 0).sum()))
num("PctBalanceNeg", (X["balance"] < 0).mean() * 100, "{:.1f}")
num("BalanceMin", int(X["balance"].min()))
num("BalanceMax", int(X["balance"].max()))
num("SkewBalance", X["balance"].skew(), "{:.2f}")
num("SkewPrevious", X["previous"].skew(), "{:.2f}")
prev_sorted = sorted(X["previous"].unique())
num("PreviousMax", int(prev_sorted[-1]))
num("PreviousSecond", int(prev_sorted[-2]))
num("CampaignMax", int(X["campaign"].max()))
num("NCampaignOverTwenty", int((X["campaign"] > 20).sum()))
num("NDurationZero", int((X["duration"] == 0).sum()))
num("PctDefaultNo", (X["default"] == "no").mean() * 100, "{:.1f}")
num("PctMonthDec", (X["month"] == "dec").mean() * 100, "{:.2f}")
num("NMonthBlocks", int((X["month"] != X["month"].shift()).sum()))

# Audit table (Q1e): statistics are computed, issue/handling text summarises Q1(a)/(c).
handling = {
    "age": ("values above 70 flagged by the IQR rule, but realistic", "kept; median imputation, scaling"),
    "job": ("missing values hidden as `unknown'", "`unknown' kept as its own category; one-hot"),
    "marital": ("--", "one-hot"),
    "education": ("missing values hidden as `unknown'", "`unknown' kept as its own category; one-hot"),
    "default": (f"almost constant ({macros['PctDefaultNo']}\\% `no')", "kept; one-hot"),
    "balance": ("negative values, strongly right-skewed", "kept; median imputation, scaling"),
    "housing": ("--", "one-hot"),
    "loan": ("--", "one-hot"),
    "contact": ("missing values hidden as `unknown'", "`unknown' kept as its own category; one-hot"),
    "day": ("a calendar position, not an amount", "kept as numeric"),
    "month": ("rows in time order, no year column", "one-hot"),
    "duration": ("known only after the call (target leakage)", "removed"),
    "campaign": ("right-skewed, extreme values", "kept; median imputation, scaling"),
    "pdays": (r"sentinel $-1$ = no earlier contact", "0/1 flag + training median of the real values"),
    "previous": (f"extreme value {macros['PreviousMax']} (second largest {macros['PreviousSecond']})",
                 "kept; median imputation, scaling"),
    "poutcome": ("`unknown' mostly means `no earlier contact'", "`unknown' kept as its own category; one-hot"),
    "y": (f"imbalanced ({macros['PctNo']}\\% / {macros['PctYes']}\\%)", "stratified split; Macro-F1"),
}
numeric_cols = X.select_dtypes("number").columns
rows = []
for col in list(X.columns) + ["y"]:
    s = df[col]
    if col == "y":
        ctype = "target"
    elif col in numeric_cols:
        ctype = "numeric"
    else:
        ctype = "binary" if s.nunique() == 2 else "categorical"
    unk = 0.0 if pd.api.types.is_numeric_dtype(s) else (s == "unknown").mean() * 100  # object or string dtype
    rng = f"{s.min():,}--{s.max():,}".replace(",", "{,}") if col in numeric_cols else "--"
    issue, action = handling[col]
    rows.append([r"\texttt{" + esc(col) + "}", ctype, f"{s.nunique():,}".replace(",", "{,}"),
                 f"{unk:.1f}" if unk > 0 else "0", rng, issue, action])
write_table(
    "tab_audit",
    ["Column", "Type", "Unique", r"Unknown (\%)", "Range", "Issue found (Q1a)", "Handling (Q1c)"],
    rows, r"l l r r r p{3.7cm} p{3.3cm}",
    f"Audit of the Bank Marketing dataset (all {macros['NRows']} rows). No column has empty cells.",
    "tab:audit", size=r"\scriptsize\setlength{\tabcolsep}{4pt}")

# ---------------------------------------------------------------- Q1(b) split
split = pd.read_csv(TABLES / "q1b_final_split.csv", index_col=0)
for part, mname in [("train", "Train"), ("validation", "Val"), ("test", "Test")]:
    num(f"N{mname}", int(split.loc[part, "n_rows"]))
    num(f"NYes{mname}", int(split.loc[part, "n_yes"]))
rows = [[esc(p), f"{int(r.n_rows):,}".replace(",", "{,}"), f"{r['share_%']:.1f}",
         f"{int(r.n_no):,}".replace(",", "{,}"), f"{int(r.n_yes):,}".replace(",", "{,}"),
         f"{r['yes_rate_%']:.3f}", f"{r.deviation_pp:.3f}"] for p, r in split.iterrows()]
write_table("tab_split",
            ["Partition", "Rows", r"Share (\%)", "no", "yes", r"yes-rate (\%)", "Deviation (pp)"],
            rows, "l r r r r r r",
            "Final stratified split (seed 42). Deviation = $|$yes-rate of the partition $-$ overall yes-rate$|$.",
            "tab:split")

dev = pd.read_csv(TABLES / "q1b_deviation_full.csv")
rows = []
for part in ["train", "validation", "test"]:
    for method in ["stratified", "random"]:
        r = dev[(dev.partition == part) & (dev.method == method)].iloc[0]
        rows.append([part, method, f"{r['mean']:.3f}", f"{r['std']:.3f}", f"{r['max']:.3f}"])
write_table("tab_deviation", ["Partition", "Method", "Mean (pp)", "Std (pp)", "Max (pp)"], rows,
            "l l r r r",
            "Deviation of the class proportion for stratified and random splitting over 100 seeds (full data).",
            "tab:deviation")
r = dev[(dev.partition == "test") & (dev.method == "random")].iloc[0]
num("DevRandTestMean", r["mean"], "{:.2f}")
num("DevRandTestMax", r["max"], "{:.2f}")
r = dev[(dev.partition == "test") & (dev.method == "stratified")].iloc[0]
num("DevStratTestMax", r["max"], "{:.3f}")

size = pd.read_csv(TABLES / "q1b_deviation_by_size.csv")
rows = []
for n_size in sorted(size.sample_size.unique()):
    rr = size[(size.sample_size == n_size) & (size.method == "random")].iloc[0]
    sr = size[(size.sample_size == n_size) & (size.method == "stratified")].iloc[0]
    rows.append([f"{n_size:,}".replace(",", "{,}"), f"{int(rr.test_rows):,}".replace(",", "{,}"),
                 f"{rr.mean_dev_pp:.2f}", f"{rr.max_dev_pp:.2f}", str(int(rr.runs_with_zero_yes)),
                 f"{sr.mean_dev_pp:.2f}", f"{sr.max_dev_pp:.2f}", str(int(sr.runs_with_zero_yes))])
write_table("tab_size",
            [r"$n$", "Test rows", "Mean", "Max", "Zero-yes", "Mean", "Max", "Zero-yes"],
            [r"\multicolumn{2}{c}{} & \multicolumn{3}{c}{Random} & \multicolumn{3}{c}{Stratified} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}"]
            + rows, "r r r r r r r r",
            "Test-set deviation (pp) and number of runs (of 100) with no `yes' example in the test set, by dataset size.",
            "tab:size")
small = size[(size.sample_size == size.sample_size.min())]
rr = small[small.method == "random"].iloc[0]
sr = small[small.method == "stratified"].iloc[0]
num("SmallN", int(rr.sample_size))
num("SmallTestRows", int(rr.test_rows))
num("SmallRandMax", rr.max_dev_pp, "{:.1f}")
num("SmallRandZero", int(rr.runs_with_zero_yes))
num("SmallStratMax", sr.max_dev_pp, "{:.1f}")

bins = pd.read_csv(TABLES / "q1b_train_yes_rate_by_row_order.csv")
num("YesRateFirstBin", bins.yes_rate_pct.iloc[0], "{:.1f}")
num("YesRateLastBin", bins.yes_rate_pct.iloc[-1], "{:.1f}")

# ---------------------------------------------------------------- Q1(c) preprocessing
learned = pd.read_csv(TABLES / "q1c_learned_numeric_params.csv", index_col=0)
num("PdaysMedian", int(learned.loc["pdays", "learned_median"]))
num("LearnedMeanAge", learned.loc["age", "learned_mean"], "{:.3f}")
num("ValMeanAge", learned.loc["age", "val_mean"], "{:.3f}")
features = pd.read_csv(TABLES / "q1c_feature_names.csv")["feature"]
num("NOutFeatures", len(features))
num("NOneHot", int(features.str.startswith("cat__").sum()))
cats = pd.read_csv(TABLES / "q1c_learned_categories.csv", index_col=0)
num("NUnseenCategories", int(cats.unseen_in_val.sum()))

# ---------------------------------------------------------------- Q1(d) leakage
leak = pd.read_csv(TABLES / "q1d_leakage_results.csv", index_col=0)
names = {"Correct pipeline (reference)": "Valid",
         "Exp. 1: preprocessing fitted on all rows": "InvalidPre",
         "Exp. 2: 'duration' included": "InvalidDur"}
rows = []
for proc, r in leak.iterrows():
    m = names[proc]
    num(f"Auc{m}", r.roc_auc_mean, "{:.3f}")
    num(f"Fone{m}", r.macro_f1_mean, "{:.3f}")
    num(f"AucDiff{m}", r.roc_auc_diff, "{:+.3f}")
    num(f"FoneDiff{m}", r.macro_f1_diff, "{:+.3f}")
    label = "valid" if r.label == "VALID" else "invalid"
    rows.append([esc(proc.replace("Exp. 1: ", "").replace("Exp. 2: ", "").replace("'", "")), label,
                 f"{r.roc_auc_mean:.3f} $\\pm$ {r.roc_auc_std:.3f}", signed(r.roc_auc_diff),
                 f"{r.macro_f1_mean:.3f} $\\pm$ {r.macro_f1_std:.3f}", signed(r.macro_f1_diff)])
write_table("tab_leakage",
            ["Procedure", "Label", "ROC-AUC", r"$\Delta$", "Macro-F1", r"$\Delta$"], rows,
            "l c c r c r",
            r"Leakage demonstration: Logistic Regression with stratified 5-fold CV on the training partition (mean $\pm$ std over folds). $\Delta$ = difference from the valid reference.",
            "tab:leakage")

# ---------------------------------------------------------------- Q2 classification
import json as _json

def f3(x):
    return f"{x:.3f}"

def fint(x):
    return f"{int(x):,}".replace(",", "{,}")

cvb = pd.read_csv(TABLES / "q2_cv_best.csv").set_index(["model", "threshold"])
mkey = {"Dummy": "Dummy", "Logistic Regression": "LR", "Naive Bayes": "NB", "k-NN": "KNN"}
rows = []
for model in ["Dummy", "Logistic Regression", "Naive Bayes", "k-NN"]:
    for variant in ["default", "tuned"]:
        if (model, variant) not in cvb.index:
            continue
        r = cvb.loc[(model, variant)]
        tag = mkey[model] + ("Def" if variant == "default" else "Tuned")
        num(f"CvFone{tag}", r.macro_f1_mean, "{:.3f}")
        num(f"CvAuc{tag}", r.roc_auc_mean, "{:.3f}")
        if variant == "tuned":
            num(f"Thr{mkey[model]}", r.chosen_threshold, "{:.2f}")
        rows.append([model if variant == "default" else "", "0.5" if variant == "default" else "tuned",
                     esc(r.best_params), f"{r.chosen_threshold:.2f}" if model != "Dummy" else "--",
                     f"{r.macro_f1_mean:.3f} $\\pm$ {r.macro_f1_std:.3f}",
                     f"{r.roc_auc_mean:.3f} $\\pm$ {r.roc_auc_std:.3f}"])
write_table("tab_q2_cv", ["Model", "Threshold", "Selected hyperparameters", "Thr.", "CV Macro-F1", "CV ROC-AUC"],
            rows, "l l l r c c",
            "Hyperparameter selection with stratified 5-fold CV on the training partition (mean $\\pm$ std over folds). Each model's grid was searched once with the default threshold 0.5 and once with a threshold tuned for Macro-F1 by inner 5-fold CV.", "tab:q2cv", size=r"\footnotesize\setlength{\tabcolsep}{4pt}")

# number of bins actually used by the selected Naive Bayes preprocessing (refitted on the training partition)
import warnings as _w
from preprocessing import NUMERIC, load_splits, make_nb_preprocessor
with open(ROOT / "outputs" / "q2_selected_params.json") as _f:
    _nb_bins = _json.load(_f)["Naive Bayes"]["params"]["pre__columns__num__bins__n_bins"]
with _w.catch_warnings():
    _w.simplefilter("ignore")
    _tr, _, _ = load_splits()
    _pre = make_nb_preprocessor(n_bins=_nb_bins).fit(X.loc[_tr])
_used = dict(zip(NUMERIC, _pre.named_steps["columns"].named_transformers_["num"].named_steps["bins"].n_bins_))
num("NbBins", _nb_bins)
for _c, _name in [("campaign", "Campaign"), ("pdays", "Pdays"), ("previous", "Previous")]:
    num(f"NbBinsUsed{_name}", int(_used[_c]))
val = pd.read_csv(TABLES / "q2_validation_metrics.csv").set_index("model")
rows = []
for model in ["Dummy", "Logistic Regression", "Naive Bayes", "k-NN"]:
    r = val.loc[model]
    k = mkey[model]
    for col, name in [("accuracy", "Acc"), ("macro_f1", "Fone"), ("roc_auc", "Auc"), ("pr_auc", "Prauc"),
                      ("recall_yes", "RecYes"), ("precision_yes", "PrecYes"), ("f1_yes", "FoneYes")]:
        num(f"Val{name}{k}", r[col], "{:.3f}")
    rows.append([model, f3(r.accuracy), f3(r.macro_f1), f3(r.roc_auc), f3(r.pr_auc),
                 f3(r.precision_no), f3(r.recall_no), f3(r.f1_no),
                 f3(r.precision_yes), f3(r.recall_yes), f3(r.f1_yes)])
write_table("tab_q2_val",
            ["Model", "Acc.", "Macro-F1", "ROC-AUC", "PR-AUC", "P", "R", "F1", "P", "R", "F1"],
            [r"\multicolumn{5}{c}{} & \multicolumn{3}{c}{class \texttt{no}} & \multicolumn{3}{c}{class \texttt{yes}} \\ \cmidrule(lr){6-8}\cmidrule(lr){9-11}"] + rows,
            "l r r r r r r r r r r",
            "Validation results of the selected models (decision thresholds as in Table~\\ref{tab:q2cv}). P = precision, R = recall. ROC-AUC and PR-AUC are computed from predicted probabilities.",
            "tab:q2val", size=r"\footnotesize\setlength{\tabcolsep}{4pt}")
yv = pd.read_csv(TABLES / "q1b_final_split.csv", index_col=0).loc["validation"]
num("ValYesShare", yv["yes_rate_%"] / 100, "{:.3f}")

imb = pd.read_csv(TABLES / "q2_imbalance_intervention.csv").set_index("version")
rows = []
for v, r in imb.iterrows():
    k = v[0]
    num(f"Imb{k}Acc", r.accuracy, "{:.3f}")
    num(f"Imb{k}Fone", r.macro_f1, "{:.3f}")
    num(f"Imb{k}Rec", r.recall_yes, "{:.3f}")
    num(f"Imb{k}Prec", r.precision_yes, "{:.3f}")
    num(f"Imb{k}FN", int(r["missed_yes (FN)"]))
    num(f"Imb{k}FP", int(r["false_alarms (FP)"]))
    num(f"Imb{k}Thr", r.threshold, "{:.2f}")
    cw, thr = [x.strip() for x in v.split(":")[1].split(",")]
    rows.append([v[0], cw, f"{r.threshold:.2f}", f3(r.accuracy), f3(r.macro_f1), f3(r.recall_yes),
                 f3(r.precision_yes), fint(r["missed_yes (FN)"]), fint(r["false_alarms (FP)"])])
write_table("tab_q2_imb", ["", "class\\_weight", "Thr.", "Acc.", "Macro-F1", "Recall yes", "Prec. yes",
                           "Missed yes", "False alarms"],
            rows, "c l r r r r r r r",
            "Controlled class-imbalance intervention on the validation partition: Logistic Regression with the selected $C$, where only \\texttt{class\\_weight} and the decision threshold change. Tuned thresholds come from inner CV on the training partition.", "tab:q2imb", size=r"\small")

seg = pd.read_csv(TABLES / "q2e_segment_errors.csv", index_col=0)
keep = ["previously_contacted = no", "previously_contacted = yes", "contact = unknown", "poutcome = success",
        "month = mar", "month = sep", "month = oct", "month = dec", "month = may", "month = jul",
        "housing = yes", "campaign_group = 4+", "age_group = 60+", "job = student"]
rows = []
for k in keep:
    r = seg.loc[k]
    col, val_ = [x.strip() for x in k.split("=")]
    rows.append([f"\\texttt{{{esc(col)}}} = {esc(val_)}", fint(r.n), fint(r.n_yes), f3(r.recall_yes),
                 f3(r.false_alarm_rate), f3(r.mean_proba)])
write_table("tab_q2_seg", ["Segment", "Clients", "Yes", "Recall yes", "False-alarm rate", "Mean prob."],
            rows, "l r r r r r",
            "Errors of Logistic Regression by client segment (validation partition). Recall yes = share of \\texttt{yes} clients that are found; false-alarm rate = share of \\texttt{no} clients predicted as \\texttt{yes}.",
            "tab:q2seg", size=r"\small")
def seg_num(name, key, col, fmt="{:.2f}"):
    num(name, seg.loc[key, col], fmt)
seg_num("SegNotContRec", "previously_contacted = no", "recall_yes")
seg_num("SegContRec", "previously_contacted = yes", "recall_yes")
num("SegContactUnkYes", int(seg.loc["contact = unknown", "n_yes"]))
num("SegContactUnkN", int(seg.loc["contact = unknown", "n"]))
seg_num("SegContactUnkProba", "contact = unknown", "mean_proba", "{:.3f}")
num("SegSuccessN", int(seg.loc["poutcome = success", "n"]))
num("SegSuccessYes", int(seg.loc["poutcome = success", "n_yes"]))
seg_num("SegSuccessFar", "poutcome = success", "false_alarm_rate")
seg_num("SegMayRec", "month = may", "recall_yes")
seg_num("SegJulRec", "month = jul", "recall_yes")

prof = pd.read_csv(TABLES / "q2e_outcome_profiles.csv", index_col=0)
for o in ["TP", "FN", "FP", "TN"]:
    num(f"N{o}", int(prof.loc[o, "n"]))
num("FnShareContacted", prof.loc["FN", "share_previously_contacted"] * 100, "{:.0f}")
num("FnShareNotContacted", (1 - prof.loc["FN", "share_previously_contacted"]) * 100, "{:.0f}")
num("TpShareContacted", prof.loc["TP", "share_previously_contacted"] * 100, "{:.0f}")
num("FpShareSuccess", prof.loc["FP", "share_poutcome_success"] * 100, "{:.0f}")
num("FnShareContactUnk", prof.loc["FN", "share_contact_unknown"] * 100, "{:.0f}")
num("FnShareHousing", prof.loc["FN", "share_housing_loan"] * 100, "{:.0f}")
num("TpShareHousing", prof.loc["TP", "share_housing_loan"] * 100, "{:.0f}")

ex = pd.read_csv(TABLES / "q2e_examples.csv")
rows = []
for _, r in ex.iterrows():
    rows.append(["FN" if r.error.startswith("FN") else "FP", str(r.row), f"{r.proba:.3f}", str(r.age), esc(r.job),
                 fint(r.balance), r.housing, esc(r.contact), r.month, str(r.campaign), str(r.pdays), str(r.previous),
                 esc(r.poutcome)])
write_table("tab_q2_examples",
            ["Error", "Row", "Prob.", "Age", "Job", "Balance", "Housing", "Contact", "Month", "Camp.", "pdays",
             "prev.", "poutcome"],
            rows, "l r r r l r l l l r r r l",
            "The six missed clients (FN) with the lowest predicted probability of \\texttt{yes} and the six false alarms (FP) with the highest (Logistic Regression, validation partition).", "tab:q2ex",
            size=r"\scriptsize\setlength{\tabcolsep}{3pt}")
fn = ex[ex.error.str.startswith("FN")]
fp = ex[ex.error.str.startswith("FP")]
num("ExFnNotContacted", int((fn.pdays == -1).sum()))
num("ExFnContactUnk", int((fn.contact == "unknown").sum()))
num("ExFnHousing", int((fn.housing == "yes").sum()))
num("ExFnBlueCollar", int((fn.job == "blue-collar").sum()))
num("ExFpSuccess", int((fp.poutcome == "success").sum()))
num("ExFpRetired", int((fp.job == "retired").sum()))
num("ExFnMaxProba", fn.proba.max(), "{:.3f}")
num("ExFpMinProba", fp.proba.min(), "{:.3f}")

wi = pd.read_csv(TABLES / "q2e_previous_what_if.csv").set_index("previous")
for v, name in [(275, "TwoSeventyFive"), (58, "FiftyEight"), (1, "One")]:
    num(f"WhatIf{name}", wi.loc[v, "predicted_probability"], "{:.2f}")

mp = pd.read_csv(TABLES / "q2e_month_position.csv", index_col=0)["median_relative_position"]
for _m, _n in [("oct", "Oct"), ("dec", "Dec"), ("sep", "Sep"), ("may", "May")]:
    num(f"MonthPos{_n}", mp[_m], "{:.2f}")
for _m, _n in [("mar", "Mar"), ("sep", "Sep"), ("oct", "Oct"), ("dec", "Dec")]:
    seg_num(f"SegFar{_n}", f"month = {_m}", "false_alarm_rate")

# ---------------------------------------------------------------- Q3 regression (Ames)
import numpy as np
from ames import MAX_LIVING_AREA, ames_feature_types, read_ames_raw

def fd(x):
    """Whole dollars with a thin thousands separator."""
    return f"{x:,.0f}".replace(",", "{,}")

def money(name, value):
    num(name, value, "{:,.0f}")

araw = read_ames_raw()
num("AmesRows", len(araw))
num("AmesCols", araw.shape[1])
_feat = araw.drop(columns=["Order", "PID", "SalePrice"]).copy()
_feat["MS SubClass"] = _feat["MS SubClass"].astype(str)
_anum, _acat = ames_feature_types(_feat)
num("AmesFeatures", _feat.shape[1])
num("AmesNumeric", len(_anum))
num("AmesCategorical", len(_acat))
num("AmesMaxArea", MAX_LIVING_AREA)
_big = araw[araw["Gr Liv Area"] > MAX_LIVING_AREA]
num("AmesRemoved", len(_big))
num("AmesRemovedPartial", int((_big["Sale Condition"] == "Partial").sum()))
num("AmesSkewPrice", araw["SalePrice"].skew(), "{:.2f}")
num("AmesSkewLogPrice", np.log(araw["SalePrice"]).skew(), "{:.2f}")
money("AmesMinPrice", araw["SalePrice"].min())
money("AmesMaxPrice", araw["SalePrice"].max())
money("AmesMedianPrice", araw["SalePrice"].median())

miss = pd.read_csv(TABLES / "q3a_missing.csv", index_col=0)
num("AmesDefaultMissingCells", int(miss["missing_default_read"].sum()))
num("AmesEmptyCells", int(miss["missing_empty_cells"].sum()))
num("AmesPoolDefault", int(miss.loc["Pool QC", "missing_default_read"]))
num("AmesLotFrontageMissing", int(miss.loc["Lot Frontage", "missing_empty_cells"]))
num("AmesGarageYrMissing", int(miss.loc["Garage Yr Blt", "missing_empty_cells"]))
num("AmesGarageTypeNA", int(miss.loc["Garage Type", "NA_means_not_present"]))
num("AmesMasVnrDefault", int(miss.loc["Mas Vnr Type", "missing_default_read"]))
num("AmesMasVnrEmpty", int(miss.loc["Mas Vnr Type", "missing_empty_cells"]))
keep = ["Pool QC", "Alley", "Fence", "Fireplace Qu", "Mas Vnr Type", "Garage Type", "Garage Yr Blt", "Lot Frontage"]
rows = [[esc(k), fint(miss.loc[k, "missing_default_read"]), fint(miss.loc[k, "missing_empty_cells"]),
         fint(miss.loc[k, "NA_means_not_present"])] for k in keep]
write_table("tab_q3_missing", ["Column", "Missing (default read)", "Empty cells", "``NA'' = not present"], rows,
            "l r r r", "Missing values in the Ames data (selected columns). By default pandas reads the text \\texttt{NA} (feature not present) and \\texttt{None} as missing; in fact only empty cells are missing.",
            "tab:q3missing", size=r"\small")

asplit = pd.read_csv(TABLES / "q3a_split.csv", index_col=0)
for part, nm in [("train", "Train"), ("validation", "Val"), ("test", "Test"), ("all", "All")]:
    num(f"Ames{nm}Rows", int(asplit.loc[part, "n_rows"]))
    money(f"Ames{nm}Median", asplit.loc[part, "median_price"])

pairs = pd.read_csv(TABLES / "q3a_high_corr_pairs.csv")
for _, r in pairs.iterrows():
    nm = {"Garage Cars": "Garage", "Year Built": "Year", "Gr Liv Area": "Area"}[r.feature_1]
    num(f"AmesCorr{nm}", r.r, "{:.2f}")
ct = pd.read_csv(TABLES / "q3a_corr_with_target.csv", index_col=0)["corr_with_price"]
num("AmesCorrQual", ct["Overall Qual"], "{:.2f}")
num("AmesCorrLivArea", ct["Gr Liv Area"], "{:.2f}")

cvb3 = pd.read_csv(TABLES / "q3_cv_best.csv")
q3key = {"Dummy (mean)": "Dummy", "OLS": "Ols", "Ridge": "Ridge", "Lasso": "Lasso", "Random Forest": "Rf"}
rows = []
for _, r in cvb3.iterrows():
    k = q3key[r.model]
    tk = {"price": "Price", "log": "Log", "-": ""}[r.target]
    money(f"CvRmse{k}{tk}", r.rmse_mean)
    num(f"CvRtwo{k}{tk}", r.r2_mean, "{:.3f}")
    rows.append([esc(r.model), r.target if r.target != "-" else "price", esc(r.best_params),
                 f"{fd(r.rmse_mean)} $\\pm$ {fd(r.rmse_std)}", fd(r.mae_mean), f"{r.r2_mean:.3f}",
                 r"\checkmark" if r.selected else ""])
write_table("tab_q3_cv", ["Model", "Target", "Best setting", "CV RMSE (US\\$)", "CV MAE (US\\$)", "CV $R^2$", "Sel."],
            rows, "l l l r r r c",
            "Ames: 5-fold CV on the training partition (mean $\\pm$ std over folds), errors in US dollars. For each model the best setting with each target is shown; \\checkmark\\ marks the target selected for that model.",
            "tab:q3cv", size=r"\scriptsize\setlength{\tabcolsep}{3pt}")
sel = pd.read_json(ROOT / "outputs" / "q3_selected_params.json")
num("RidgeAlpha", sel["Ridge"]["params"]["model__alpha"], "{:.1f}")
num("LassoAlpha", sel["Lasso"]["params"]["model__alpha"], "{:g}")

cc = pd.read_csv(TABLES / "q3_complexity_curves.csv")
tree = cc[cc.model == "Decision tree"].set_index("complexity")
for d, nm in [(1, "One"), (5, "Five"), (20, "Twenty")]:
    money(f"TreeTrain{nm}", tree.loc[d, "train_rmse"])
    money(f"TreeCv{nm}", tree.loc[d, "cv_rmse"])
money("TreeCvMin", tree["cv_rmse"].min())
rr = cc[cc.model == "Ridge"].reset_index(drop=True)
money("RidgeCurveCvMin", rr["cv_rmse"].min())
money("RidgeCurveCvMaxAlpha", rr["cv_rmse"].iloc[-1])
money("RidgeCurveCvMinAlpha", rr["cv_rmse"].iloc[0])
money("RidgeCurveTrainMinAlpha", rr["train_rmse"].iloc[0])
num("RidgeCurveSmallestAlpha", rr["complexity"].iloc[0], "{:g}")
num("RidgeCurveLargestAlpha", rr["complexity"].iloc[-1], "{:.0e}")

dc = pd.read_csv(TABLES / "q3_tree_depth_check.csv").set_index("depth")
rows = []
for d in [1, 5, 10, 15, 20]:
    r = dc.loc[d]
    rows.append([str(d), fd(r.n_leaves), f"{r.share_single_house_leaves * 100:.0f}",
                 "--" if pd.isna(r.share_predictions_changed) else f"{r.share_predictions_changed * 100:.0f}",
                 f"{r.within_training_range * 100:.0f}", fd(r.cv_rmse)])
write_table("tab_q3_depth", ["Depth", "Leaves", r"Single-house leaves (\%)", r"Predictions changed (\%)",
                             r"Within training range (\%)", "CV RMSE (US\\$)"],
            rows, "r r r r r r",
            "Single regression tree: structure and held-out predictions for each depth (means over the 5 CV folds). ``Predictions changed'' is relative to the previous depth.", "tab:q3depth", size=r"\footnotesize\setlength{\tabcolsep}{3pt}")
num("DepthTwentySingle", dc.loc[20, "share_single_house_leaves"] * 100, "{:.0f}")
num("DepthTwentyChanged", dc.loc[20, "share_predictions_changed"] * 100, "{:.0f}")
num("DepthTenChanged", dc.loc[10, "share_predictions_changed"] * 100, "{:.0f}")
num("DepthWithinRange", dc["within_training_range"].min() * 100, "{:.0f}")

cs = pd.read_csv(TABLES / "q3_coef_summary.csv", index_col=0)
num("NCoefTotal", int(cs.loc["OLS", "nonzero_coefficients"]))
num("NCoefLasso", int(cs.loc["Lasso", "nonzero_coefficients"]))
num("NCoefLassoZero", int(cs.loc["OLS", "nonzero_coefficients"] - cs.loc["Lasso", "nonzero_coefficients"]))
for m in ["OLS", "Ridge", "Lasso"]:
    num(f"CoefSum{m.capitalize()}", cs.loc[m, "sum_abs_coefficients"], "{:.1f}")
    num(f"CoefMax{m.capitalize()}", cs.loc[m, "largest_abs_coefficient"], "{:.2f}")
rows = [[m, str(int(cs.loc[m, "nonzero_coefficients"])), f"{cs.loc[m, 'largest_abs_coefficient']:.3f}",
         f"{cs.loc[m, 'sum_abs_coefficients']:.2f}"] for m in ["OLS", "Ridge", "Lasso"]]
write_table("tab_q3_coef", ["Model", "Non-zero coefficients", "Largest $|\\beta|$", "Sum of $|\\beta|$"], rows,
            "l r r r", "Coefficients of the linear models (log target, standardised numeric features, unscaled one-hot columns, selected $\\alpha$).",
            "tab:q3coef", size=r"\small")

pc = pd.read_csv(TABLES / "q3_correlated_pair_coefs.csv", index_col=0)
lp = pd.read_csv(TABLES / "q3_lasso_pair_path.csv", index_col=0)
rows = []
for f in pc.index:
    rows.append([esc(f), f"{pc.loc[f, 'OLS']:.4f}", f"{pc.loc[f, 'Ridge']:.4f}", f"{pc.loc[f, 'Lasso']:.4f}",
                 f"{lp.loc[f, 'last_alpha_nonzero']:.3g}"])
write_table("tab_q3_pairs", ["Feature", "OLS", "Ridge", "Lasso", "Lasso: last $\\alpha$ with $\\beta \\neq 0$"],
            [rows[0], rows[1], r"\midrule", rows[2], rows[3], r"\midrule", rows[4], rows[5]], "l r r r r",
            "Coefficients of the three highly correlated pairs at the selected $\\alpha$ (log target), and the largest $\\alpha$ on the Lasso path at which each coefficient is still not zero.",
            "tab:q3pairs", size=r"\small")
num("LassoDropTotRms", lp.loc["TotRms AbvGrd", "last_alpha_nonzero"], "{:.3g}")
num("LassoDropGarageYr", lp.loc["Garage Yr Blt", "last_alpha_nonzero"], "{:.3g}")
num("LassoDropGarageArea", lp.loc["Garage Area", "last_alpha_nonzero"], "{:.3g}")
num("LassoKeepLivArea", lp.loc["Gr Liv Area", "last_alpha_nonzero"], "{:.3g}")
num("LassoKeepYearBuilt", lp.loc["Year Built", "last_alpha_nonzero"], "{:.3g}")
num("LassoKeepGarageCars", lp.loc["Garage Cars", "last_alpha_nonzero"], "{:.3g}")
num("LivAreaCoefSel", lp.loc["Gr Liv Area", "coef_at_alpha_0.0001"], "{:.3f}")
num("LivAreaCoefMid", lp.loc["Gr Liv Area", "coef_at_alpha_0.01"], "{:.3f}")
num("TotRmsCoefMid", lp.loc["TotRms AbvGrd", "coef_at_alpha_0.01"], "{:.3f}")
# living-area features on the Lasso path (notebook 09): Gr Liv Area takes over from 1st/2nd Flr SF
la = pd.read_csv(TABLES / "q3_living_area_path.csv").set_index("feature")
_c0, _c1 = la.columns[0], "alpha=0.0003"
for f, nm in [("Gr Liv Area", "LivArea"), ("1st Flr SF", "FirstFlr"), ("2nd Flr SF", "SecondFlr"), ("TotRms AbvGrd", "TotRms")]:
    num(f"Path{nm}Sel", la.loc[f, _c0], "{:.3f}"); num(f"Path{nm}Step", la.loc[f, _c1], "{:.3f}")
num("PathStepAlpha", float(_c1.split("=")[1]), "{:g}")

lin = cvb3[cvb3.target == "log"].set_index("model")["rmse_mean"]
num("CvGapLassoRidge", round(lin["Lasso"]) - round(lin["Ridge"]), "{:,.0f}")  # as in the table

# Random Forest: CV RMSE difference between max_depth=None and 20 (selected target and max_features)
gr = pd.read_csv(TABLES / "q3_grid_random.csv").set_index(["target", "params"])["rmse_mean"]
num("RfDepthGap", abs(gr[("price", "max_depth=20, max_features=0.33")]
                      - gr[("price", "max_depth=None, max_features=0.33")]), "{:.1f}")

vm = pd.read_csv(TABLES / "q3_validation_metrics.csv").set_index("model")
num("ValGapLassoRidge", round(vm.loc["Ridge", "val_rmse"]) - round(vm.loc["Lasso", "val_rmse"]), "{:,.0f}")
rows = []
for m in vm.index:
    r = vm.loc[m]
    k = q3key[m]
    money(f"ValRmse{k}", r.val_rmse); money(f"ValMae{k}", r.val_mae); num(f"ValRtwo{k}", r.val_r2, "{:.3f}")
    rows.append([esc(m), r.target, fd(r.cv_rmse), fd(r.val_mae), fd(r.val_rmse), f"{r.val_r2:.3f}"])
write_table("tab_q3_val", ["Model", "Target", "CV RMSE", "Val. MAE", "Val. RMSE", "Val. $R^2$"], rows,
            "l l r r r r", "Ames validation results of the selected models (errors in US dollars). CV RMSE taken from Table~\\ref{tab:q3cv}.", "tab:q3val", size=r"\small")
_med = asplit.loc["validation", "median_price"]
num("RidgeMaePct", vm.loc["Ridge", "val_mae"] / _med * 100, "{:.0f}")
num("RidgeRmsePct", vm.loc["Ridge", "val_rmse"] / _med * 100, "{:.0f}")

bl = pd.read_csv(TABLES / "q3_residuals_by_price_level.csv")
rows = []
for _, r in bl.iterrows():
    rows.append([esc(r.model), esc(r.grp), fd(r.mean_residual), fd(r.sd_residual), f"{r.mean_abs_relative_error * 100:.1f}"])
write_table("tab_q3_level", ["Model", "Predicted-price group", "Mean residual", "SD of residuals", r"Mean $|$error$|$ (\%)"],
            rows[:5] + [r"\midrule"] + rows[5:], "l l r r r",
            "Validation residuals (actual $-$ predicted, US dollars) for each quintile of the predicted price.",
            "tab:q3level", size=r"\small")
_r = bl[bl.model == "Ridge"].set_index("grp"); _f = bl[bl.model == "Random Forest"].set_index("grp")
money("RidgeSdLow", _r.loc["1 (lowest)", "sd_residual"]); money("RidgeSdHigh", _r.loc["5 (highest)", "sd_residual"])
num("RidgeRelMin", _r["mean_abs_relative_error"].min() * 100, "{:.0f}")
num("RidgeRelMax", _r["mean_abs_relative_error"].max() * 100, "{:.0f}")
money("RfResLow", _f.loc["1 (lowest)", "mean_residual"]); money("RfResHigh", _f.loc["5 (highest)", "mean_residual"])
money("RidgeResLow", _r.loc["1 (lowest)", "mean_residual"]); money("RidgeResHigh", _r.loc["5 (highest)", "mean_residual"])

ex3 = pd.read_csv(TABLES / "q3_expensive_houses.csv", index_col=0)
money("TopResRidge", ex3.loc["Ridge", "mean_residual_top10pct"])
money("TopResRf", ex3.loc["Random Forest", "mean_residual_top10pct"])
money("MaxPredRf", ex3.loc["Random Forest", "max_prediction"])
money("MaxPredRidge", ex3.loc["Ridge", "max_prediction"])
money("MaxTrainPrice", ex3.loc["Ridge", "max_training_price"])

lr5 = pd.read_csv(TABLES / "q3_largest_residuals.csv", index_col=0)
rows = []
for i, r in lr5.iterrows():
    rows.append([str(i), fd(r.actual_price), fd(r.predicted_price), fd(r.residual), f"{r.residual_pct:.1f}",
                 fd(r["Gr Liv Area"]), str(r["Overall Qual"]), str(r["Overall Cond"]), str(r["Year Built"]),
                 esc(r.Neighborhood), esc(str(r["Sale Type"]).strip()), esc(r["Sale Condition"])])
write_table("tab_q3_top5", ["Row", "Actual", "Predicted", "Residual", r"\%", "Area", "Qual", "Cond", "Built",
                            "Neighb.", "Sale type", "Sale cond."],
            rows, "r r r r r r r r r l l l",
            "The five largest validation residuals of Ridge (US dollars; \\% = residual as a share of the actual price).",
            "tab:q3top5", size=r"\scriptsize\setlength{\tabcolsep}{3pt}")
num("TopFiveNonNormal", int((lr5["Sale Condition"] != "Normal").sum()))
part5 = lr5[lr5["Sale Condition"] == "Partial"]
num("TopNPartial", len(part5)); num("TopNAbnorml", int((lr5["Sale Condition"] == "Abnorml").sum()))
macros["TopPartialRes"] = " and ".join(fd(v) for v in part5["residual"])
money("TopOneActual", lr5.iloc[0]["actual_price"]); money("TopOnePred", lr5.iloc[0]["predicted_price"])

sc = pd.read_csv(TABLES / "q3_residuals_by_sale_condition.csv").set_index("cond")
rows = [[esc(c), str(int(r.n)), fd(r.mean_residual), fd(r.mean_abs_residual)] for c, r in sc.iterrows()]
write_table("tab_q3_sale", ["Sale condition", "Houses", "Mean residual", "Mean $|$residual$|$"], rows, "l r r r",
            "Ridge validation residuals for each sale condition (US dollars).", "tab:q3sale", size=r"\small")
for c, nm in [("Normal", "Normal"), ("Partial", "Partial"), ("Abnorml", "Abnorml"), ("Family", "Family")]:
    money(f"SaleMae{nm}", sc.loc[c, "mean_abs_residual"]); num(f"SaleN{nm}", int(sc.loc[c, "n"]))

# Q3: one final evaluation of all finalized candidates on the Ames test partition (notebook 11)
tm = pd.read_csv(TABLES / "q3_test_metrics.csv").set_index("model")
money("TestMaeRidge", tm.loc["Ridge", "test_mae"]); money("TestRmseRidge", tm.loc["Ridge", "test_rmse"])
num("TestRtwoRidge", tm.loc["Ridge", "test_r2"], "{:.3f}"); money("TestRmseDummy", tm.loc["Dummy (mean)", "test_rmse"])
num("TestMaePct", tm.loc["Ridge", "test_mae"] / asplit.loc["test", "median_price"] * 100, "{:.0f}")
for m in tm.index:
    money(f"TestRmse{q3key[m]}", tm.loc[m, "test_rmse"])
num("TestGapLassoRidge", round(tm.loc["Lasso", "test_rmse"]) - round(tm.loc["Ridge", "test_rmse"]), "{:,.0f}")
rows = [[esc(m), fd(r.cv_rmse), fd(r.val_rmse), fd(r.test_mae), fd(r.test_rmse), f"{r.test_r2 + 0.0:.3f}".replace("-0.000", "0.000")]
        for m, r in tm.iterrows()]
write_table("tab_q3_test", ["Model", "CV RMSE", "Val. RMSE", "Test MAE", "Test RMSE", "Test $R^2$"], rows,
            "l r r r r r", "Ames: single final evaluation of all finalised candidates on the test partition (errors in US dollars). The models are fitted on the training partition; CV and validation RMSE are taken from Table~\\ref{tab:q3val}.",
            "tab:q3test", size=r"\small")

# ---------------------------------------------------------------- Q4 trees and ensembles
from preprocessing import feature_names as _feature_names, make_preprocessor as _make_pre

q4key = {"Logistic Regression": "LR", "Decision Tree": "DT", "Random Forest": "RF", "AdaBoost": "Ada",
         "Gradient Boosting": "GB"}
_tr4, _, _ = load_splits()
_y4 = y.loc[_tr4]
num("QfTrainYesRate", _y4.mean(), "{:.3f}")


def pm(m, s):
    return f"{m:.3f} $\\pm$ {s:.3f}"


def short(params):
    """Short hyperparameter names for narrow tables."""
    for a, b in [("criterion=", ""), ("max_depth=", "depth "), ("min_samples_leaf=", "leaf "), ("ccp_alpha=", "ccp "),
                 ("n_estimators=", "trees "), ("learning_rate=", "lr "), ("max_features=", "features ")]:
        params = params.replace(a, b)
    return esc(params)


# Q4(b) single tree: Gini vs entropy, threshold 0.5 vs tuned
cb = pd.read_csv(TABLES / "q4_dt_criterion_best.csv")
for _i, _r in cb.iterrows():  # exact values from the full grids (the summary file is rounded to 4 decimals)
    _g = pd.read_csv(TABLES / f"q4_grid_decision_tree_{_r.threshold}.csv")
    _b = _g[_g.criterion == _r.criterion].sort_values("mean_test_macro_f1").iloc[-1]
    assert abs(_b.mean_test_macro_f1 - _r.cv_macro_f1) < 1e-4
    cb.loc[_i, ["ccp_alpha", "cv_macro_f1", "cv_macro_f1_std", "train_macro_f1", "cv_roc_auc"]] = [
        _b.ccp_alpha, _b.mean_test_macro_f1, _b.std_test_macro_f1, _b.mean_train_macro_f1, _b.mean_test_roc_auc]
cb["max_depth"] = cb["max_depth"].map(lambda v: "None" if pd.isna(v) else str(int(v)))
rows = []
for _, r in cb.iterrows():
    tag = ("Def" if r.threshold == "default" else "Tuned") + r.criterion.capitalize()
    num(f"QfDtCv{tag}", r.cv_macro_f1, "{:.3f}")
    num(f"QfDtStd{tag}", r.cv_macro_f1_std, "{:.3f}")
    rows.append(["0.5" if r.threshold == "default" else "tuned", r.criterion, str(r.max_depth),
                 str(int(r.min_samples_leaf)), f"{r.ccp_alpha:g}", pm(r.cv_macro_f1, r.cv_macro_f1_std),
                 f3(r.train_macro_f1), f3(r.cv_roc_auc)])
write_table("tab_q4_dt", ["Thr.", "Criterion", "Depth", "Min. leaf", "ccp\\_alpha",
                          "CV Macro-F1", "Train Macro-F1", "CV ROC-AUC"], rows, "l l r r r c r r",
            "Single decision tree: best setting for each splitting criterion, once with the default threshold 0.5 and once with a tuned threshold (stratified 5-fold CV on the training partition, mean $\\pm$ std over folds).",
            "tab:q4dt", size=r"\footnotesize\setlength{\tabcolsep}{4pt}")
_t = cb[cb.threshold == "tuned"].set_index("criterion")
num("QfDtCritGap", abs(round(_t.loc["entropy", "cv_macro_f1"], 3) - round(_t.loc["gini", "cv_macro_f1"], 3)), "{:.3f}")  # gap of the shown values

sel4 = _json.load(open(ROOT / "outputs" / "q4_selected_params.json"))
_dt = sel4["Decision Tree"]
macros["QfDtCrit"] = _dt["params"]["model__criterion"]
num("QfDtCcp", _dt["params"]["model__ccp_alpha"], "{:g}")
num("QfDtLeaf", _dt["params"]["model__min_samples_leaf"])
num("QfDtThr", _dt["threshold"], "{:.2f}")

g = pd.read_csv(TABLES / "q4_grid_decision_tree_tuned.csv")
g["max_depth"] = g["max_depth"].map(lambda v: "None" if pd.isna(v) else str(int(v)))
# unrestricted tree: no depth limit, min_samples_leaf = 1, no pruning (Gini)
u = g[(g.criterion == "gini") & (g.max_depth == "None") & (g.min_samples_leaf == 1) & (g.ccp_alpha == 0)].iloc[0]
num("QfDtFullTrain", u.mean_train_macro_f1, "{:.3f}")
num("QfDtFullCv", u.mean_test_macro_f1, "{:.3f}")
ge = g[g.criterion == _dt["params"]["model__criterion"]]
for a, nm in [(0.0, "Zero"), (0.003, "Big"), (0.01, "Max")]:
    b = ge[ge.ccp_alpha == a].sort_values("mean_test_macro_f1").iloc[-1]
    num(f"QfDtCcp{nm}Cv", b.mean_test_macro_f1, "{:.3f}")
    num(f"QfDtCcp{nm}Train", b.mean_train_macro_f1, "{:.3f}")
b3 = g[g.max_depth == "3"].sort_values("mean_test_macro_f1").iloc[-1]
num("QfDtDepthThreeCv", b3.mean_test_macro_f1, "{:.3f}")

# small depth-3 tree: decision paths of all leaves
pt = pd.read_csv(TABLES / "q4_dt_small_tree_paths.csv")
rows = []
for i, r in pt.iterrows():
    cond = r.path.replace(" AND ", r" $\wedge$ ").replace("<=", r"$\le$").replace(">", "$>$")
    rows.append([str(i + 1), esc(cond).replace(r"\$", "$").replace(r"\textbackslash{}", "\\"),
                 fint(r.train_rows), f3(r.yes_rate)])
write_table("tab_q4_paths", ["Leaf", "Decision path (one-hot columns: $>0.5$ = yes)", "Train rows", "Yes-rate"],
            rows, "r l r r",
            "All decision paths of the depth-3 tree in Figure~\\ref{fig:q4tree}, ordered by the share of \\texttt{yes} clients in the leaf (training partition).", "tab:q4paths", size=r"\scriptsize\setlength{\tabcolsep}{4pt}")
for i, r in pt.iterrows():
    w = "ABCDEFGH"[i]
    num(f"QfPathRows{w}", int(r.train_rows))
    num(f"QfPathRate{w}", r.yes_rate * 100, "{:.1f}")

# Q4(c-d) ensembles
eb = pd.read_csv(TABLES / "q4_ensemble_cv_best.csv").set_index("model")
for _m, _f in [("Random Forest", "random_forest"), ("AdaBoost", "adaboost"), ("Gradient Boosting", "gradient_boosting")]:
    _b = pd.read_csv(TABLES / f"q4_grid_{_f}.csv").sort_values("mean_test_macro_f1").iloc[-1]
    assert abs(_b.mean_test_macro_f1 - eb.loc[_m, "cv_macro_f1"]) < 1e-4
    eb.loc[_m, ["cv_macro_f1", "cv_macro_f1_std", "train_macro_f1"]] = [
        _b.mean_test_macro_f1, _b.std_test_macro_f1, _b.mean_train_macro_f1]
rows = []
for m, r in eb.iterrows():
    k = q4key[m]
    num(f"QfCv{k}", r.cv_macro_f1, "{:.3f}"); num(f"QfCvStd{k}", r.cv_macro_f1_std, "{:.3f}")
    num(f"QfCvTrain{k}", r.train_macro_f1, "{:.3f}"); num(f"QfThr{k}", r.threshold, "{:.2f}")
    rows.append([m, short(r.best_params), f"{r.threshold:.2f}",
                 pm(r.cv_macro_f1, r.cv_macro_f1_std), f3(r.train_macro_f1), f3(r.cv_roc_auc)])
_d = cb[(cb.threshold == "tuned") & (cb.criterion == _dt["params"]["model__criterion"])].iloc[0]
rows.insert(0, ["Decision Tree", short(f"criterion={_d.criterion}, max_depth={_d.max_depth}, "
                                      f"min_samples_leaf={int(_d.min_samples_leaf)}, ccp_alpha={_d.ccp_alpha:g}"),
                f"{_dt['threshold']:.2f}", pm(_d.cv_macro_f1, _d.cv_macro_f1_std), f3(_d.train_macro_f1),
                f3(_d.cv_roc_auc)])
write_table("tab_q4_cv", ["Model", "Selected hyperparameters", "Thr.", "CV Macro-F1", "Train Macro-F1", "CV ROC-AUC"],
            rows, "l l r c r r",
            "Selected tree models (stratified 5-fold CV on the training partition, tuned threshold). The Logistic Regression selected in Q2 is the non-tree reference (Table~\\ref{tab:q2cv}).", "tab:q4cv",
            size=r"\scriptsize\setlength{\tabcolsep}{3pt}")

rfg = pd.read_csv(TABLES / "q4_grid_random_forest.csv")
rfg["max_depth"] = rfg["max_depth"].map(lambda v: "None" if pd.isna(v) else str(int(v)))
for dpt, nm in [("5", "Five"), ("10", "Ten"), ("20", "Twenty"), ("None", "None")]:
    b = rfg[rfg.max_depth == dpt].sort_values("mean_test_macro_f1").iloc[-1]
    num(f"QfRfDepth{nm}Cv", b.mean_test_macro_f1, "{:.3f}")
    num(f"QfRfDepth{nm}Train", b.mean_train_macro_f1, "{:.3f}")
_n = rfg.groupby("n_estimators")["mean_test_macro_f1"].max()
num("QfRfTreesSpread", _n.max() - _n.min(), "{:.4f}")
_f = rfg.groupby("max_features")["mean_test_macro_f1"].max()
num("QfRfFeatSpread", _f.max() - _f.min(), "{:.3f}")

tc = pd.read_csv(TABLES / "q4_rf_tree_correlation.csv")
rows = [[esc(r.max_features), f3(r.mean_tree_correlation), f3(r.mean_single_tree_roc_auc), f3(r.forest_roc_auc)]
        for _, r in tc.iterrows()]
write_table("tab_q4_corr", ["max\\_features", "Mean tree correlation", "Single-tree ROC-AUC", "Forest ROC-AUC"],
            rows, "l r r r",
            "Random Forest with 100 trees (selected \\texttt{max\\_depth}) on the first CV split: mean pairwise correlation between the trees' predicted probabilities on the held-out fold, mean ROC-AUC of one tree, and ROC-AUC of the forest. \\texttt{max\\_features} = 1.0 means bagging without random feature selection.",
            "tab:q4corr", size=r"\small")
tci = tc.set_index("max_features")
for key, nm in [("1 (one feature)", "One"), ("sqrt", "Sqrt"), ("1.0", "All")]:
    num(f"QfCorr{nm}", tci.loc[key, "mean_tree_correlation"], "{:.2f}")
    num(f"QfSingleAuc{nm}", tci.loc[key, "mean_single_tree_roc_auc"], "{:.3f}")
    num(f"QfForestAuc{nm}", tci.loc[key, "forest_roc_auc"], "{:.3f}")

gbg = pd.read_csv(TABLES / "q4_grid_gradient_boosting.csv")
lrs, nes = sorted(gbg.learning_rate.unique()), sorted(gbg.n_estimators.unique())
rows = []
for lr in lrs:
    cells = []
    for ne in nes:
        r = gbg[(gbg.learning_rate == lr) & (gbg.n_estimators == ne)].iloc[0]
        cells.append(f"{r.mean_test_macro_f1:.3f} ({r.mean_train_macro_f1:.3f})")
    rows.append([f"{lr:g}"] + cells)
write_table("tab_q4_gb", ["learning\\_rate"] + [f"{ne} trees" for ne in nes], rows, "l c c c",
            "Gradient Boosting: CV Macro-F1 (training Macro-F1 in parentheses) for each combination of learning rate and number of trees (tuned threshold).", "tab:q4gb", size=r"\small")
_r = gbg[(gbg.learning_rate == max(lrs)) & (gbg.n_estimators == max(nes))].iloc[0]
num("QfGbFastCv", _r.mean_test_macro_f1, "{:.3f}"); num("QfGbFastTrain", _r.mean_train_macro_f1, "{:.3f}")
_r = gbg[(gbg.learning_rate == min(lrs)) & (gbg.n_estimators == max(nes))].iloc[0]
num("QfGbSlowCv", _r.mean_test_macro_f1, "{:.3f}")
_r = gbg[(gbg.learning_rate == min(lrs)) & (gbg.n_estimators == min(nes))].iloc[0]
num("QfGbSlowFewCv", _r.mean_test_macro_f1, "{:.3f}")

adg = pd.read_csv(TABLES / "q4_grid_adaboost.csv")
_a = adg[adg.learning_rate == adg.learning_rate.max()].set_index("n_estimators")["mean_test_macro_f1"]
num("QfAdaHalf", _a.loc[sorted(_a.index)[-2]], "{:.4f}"); num("QfAdaFull", _a.loc[max(_a.index)], "{:.4f}")
num("QfAdaHalfN", sorted(_a.index)[-2]); num("QfAdaFullN", max(_a.index))
num("QfAdaStd", adg.sort_values("rank_test_macro_f1").iloc[0].std_test_macro_f1, "{:.3f}")
num("QfAdaLr", sel4["AdaBoost"]["params"]["model__learning_rate"], "{:g}")
num("QfGbLr", sel4["Gradient Boosting"]["params"]["model__learning_rate"], "{:g}")
num("QfGbN", sel4["Gradient Boosting"]["params"]["model__n_estimators"])
num("QfRfN", sel4["Random Forest"]["params"]["model__n_estimators"])
num("QfRfDepth", sel4["Random Forest"]["params"]["model__max_depth"])

st = pd.read_csv(TABLES / "q4_ensemble_staged.csv")
for m, k in [("Random Forest", "RF"), ("AdaBoost", "Ada"), ("Gradient Boosting", "GB")]:
    d = st[st.model == m].set_index("n_trees")
    num(f"QfSt{k}HeldOne", d.loc[1, "held_out_roc_auc"], "{:.3f}")
    num(f"QfSt{k}HeldEnd", d.loc[d.index.max(), "held_out_roc_auc"], "{:.3f}")
    num(f"QfSt{k}TrainEnd", d.loc[d.index.max(), "train_roc_auc"], "{:.3f}")
    num(f"QfSt{k}HeldMax", d["held_out_roc_auc"].max(), "{:.3f}")
    num(f"QfSt{k}HeldMaxN", int(d["held_out_roc_auc"].idxmax()))
    num(f"QfSt{k}HeldHundred", d.loc[100, "held_out_roc_auc"], "{:.3f}")
num("QfStN", int(st.n_trees.max()))

# Q4(e) validation comparison
vc = pd.read_csv(TABLES / "q4_validation_comparison.csv").set_index("model")
rows = []
for m, r in vc.iterrows():
    k = q4key[m]
    for col, nm in [("macro_f1", "Fone"), ("accuracy", "Acc"), ("roc_auc", "Auc"), ("pr_auc", "Prauc"),
                    ("recall_yes", "RecYes")]:
        num(f"QfVal{nm}{k}", r[col], "{:.3f}")
    num(f"QfTrainTime{k}", r.train_time_s, "{:.2f}")
    num(f"QfInferTime{k}", r.inference_time_s, "{:.3f}")
    rows.append([m.replace("Logistic Regression", "Logistic Regr. (Q2)"), f"{r.threshold:.2f}", f3(r.macro_f1), f3(r.accuracy),
                 f3(r.roc_auc), f3(r.pr_auc), f3(r.recall_yes), f"{r.train_time_s:.2f}", f"{r.inference_time_s:.3f}"])
write_table("tab_q4_val", ["Model", "Thr.", "Macro-F1", "Acc.", "ROC-AUC", "PR-AUC", "Recall yes",
                           "Train (s)", "Infer. (s)"], rows, "l r r r r r r r r",
            "Validation comparison of the selected tree models and the Q2 reference. Times measured with \\texttt{n\\_jobs} = 1 where supported: median of 3 fits on the training partition and of 5 predictions on the validation partition.",
            "tab:q4val", size=r"\footnotesize\setlength{\tabcolsep}{3pt}")
num("QfGainGbDt", vc.loc["Gradient Boosting", "macro_f1"] - vc.loc["Decision Tree", "macro_f1"], "{:.3f}")
num("QfTimeRatioGbDt", vc.loc["Gradient Boosting", "train_time_s"] / vc.loc["Decision Tree", "train_time_s"], "{:.0f}")
num("QfInferRatioRfGb", vc.loc["Random Forest", "inference_time_s"] / vc.loc["Gradient Boosting", "inference_time_s"],
    "{:.0f}")

# importance ranks: built-in (training) vs permutation (validation)
rk = pd.read_csv(TABLES / "q4_importance_ranks.csv", header=[0, 1], index_col=0)
trees4 = ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]
rows = []
for f, r in rk.iterrows():
    rows.append([esc(f)] + [str(int(r[("built-in rank", m)])) for m in trees4]
                + [str(int(r[("permutation rank", m)])) for m in trees4])
write_table("tab_q4_ranks", ["Feature", "DT", "RF", "Ada", "GB", "DT", "RF", "Ada", "GB"],
            [r"& \multicolumn{4}{c}{built-in (training)} & \multicolumn{4}{c}{permutation (validation)} \\ "
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}"] + rows, "l r r r r r r r r",
            "Rank of each original feature (1 = most important) by built-in impurity importance and by permutation importance (drop in validation Macro-F1, mean over 10 shuffles).", "tab:q4ranks",
            size=r"\footnotesize")
_b = rk["built-in rank"].loc["balance"]; _p = rk["permutation rank"].loc["balance"]
num("QfBalBuiltMin", int(_b.min())); num("QfBalBuiltMax", int(_b.max()))
num("QfBalPermMin", int(_p.min())); num("QfBalPermMax", int(_p.max()))
perm4 = pd.read_csv(TABLES / "q4_importance_permutation.csv", index_col=0)
num("QfBalPermAbsMax", perm4.loc["balance"].abs().max(), "{:.3f}")

nz = pd.read_csv(TABLES / "q4_importance_noise.csv").set_index("column")
rows = [[esc(c), fint(r.distinct_values_train), f3(r.builtin_importance), str(int(r.builtin_rank)),
         signed(r.permutation_drop)] for c, r in nz.iterrows()]
_pre4 = _make_pre(scale=False).fit(X.loc[_tr4])
num("QfNoiseNCols", len(_feature_names(_pre4)) + 1)
write_table("tab_q4_noise", ["Input column", "Distinct values (train)", "Built-in importance", "Built-in rank",
                             "Permutation drop"], rows, "l r r r r",
            f"The selected Random Forest refitted with an extra column of random numbers. Built-in rank among all {macros['QfNoiseNCols']} input columns; permutation drop = decrease in validation Macro-F1.",
            "tab:q4noise", size=r"\small")
for c, nm in [("random_noise", "Noise"), ("balance", "Balance"), ("age", "Age")]:
    num(f"QfNz{nm}Imp", nz.loc[c, "builtin_importance"], "{:.3f}")
    num(f"QfNz{nm}Rank", int(nz.loc[c, "builtin_rank"]))
    macros[f"QfNz{nm}Perm"] = signed(nz.loc[c, "permutation_drop"])
num("QfNzNoiseDistinct", int(nz.loc["random_noise", "distinct_values_train"]))

gr = pd.read_csv(TABLES / "q4_importance_groups.csv").set_index("model")
rows = [[m, signed(r.drop_poutcome), signed(r.drop_pdays), signed(r.drop_previous), f3(r.sum_of_single_drops),
         pm(r.joint_drop, r.joint_drop_std)] for m, r in gr.iterrows()]
write_table("tab_q4_groups", ["Model", "poutcome", "pdays", "previous", "Sum of single", "Joint (3 shuffled together)"],
            rows, "l r r r r c",
            "Permutation importance (drop in validation Macro-F1) of the three features about the previous campaign, shuffled one by one and all together (mean $\\pm$ std over 10 shuffles).", "tab:q4groups",
            size=r"\small")
_ex = gr.joint_drop - gr.sum_of_single_drops
num("QfGrExcessMin", _ex.min(), "{:.3f}"); num("QfGrExcessMax", _ex.max(), "{:.3f}")
num("QfGrStdMax", gr.joint_drop_std.max(), "{:.3f}"); num("QfGrStdMin", gr.joint_drop_std.min(), "{:.3f}")
num("QfGrPrevAbsMax", gr.drop_previous.abs().max(), "{:.3f}")
_xt = X.loc[_tr4]
_agree = pd.DataFrame({"a": _xt["pdays"] == -1, "b": _xt["previous"] == 0, "c": _xt["poutcome"] == "unknown"})
num("QfAgreePct", (_agree.nunique(axis=1) == 1).mean() * 100, "{:.2f}")
num("QfNotContactedPct", _agree["a"].mean() * 100, "{:.1f}")

# ---------------------------------------------------------------- values quoted in the text (formerly typed by hand)
_feat = pd.read_csv(TABLES / "q1c_feature_names.csv")["feature"].str.split("__").str[0]
num("NOutNumeric", int((_feat == "num").sum())); num("NOutFlag", int((_feat == "flag").sum()))
_lk = pd.read_csv(TABLES / "q1d_leakage_per_fold.csv")
num("LeakPreMaxFoldDiff", (_lk.macro_f1_VALID - _lk.macro_f1_INVALID_preprocessing).abs().max(), "{:.4f}")
num("CvFoldTrainRows", int(round(len(pd.read_json(ROOT / "outputs" / "splits.json", typ="series")["train"]) * 4 / 5, -3)))
_lr = pd.read_csv(TABLES / "q2_grid_logistic_regression_tuned.csv")
_lr["cw"] = _lr.param_model__class_weight.fillna("None")
_lrp = _lr.pivot(index="param_model__C", columns="cw", values="mean_test_macro_f1")
_lrgap = (_lrp["None"] - _lrp["balanced"]).abs()
num("LrCwGapLargeC", _lrgap[_lrgap.index >= 0.1].max(), "{:.4f}")
num("LrCwGapSmallC", _lrgap.loc[_lrgap.index.min()], "{:.3f}")
num("LrCwSmallC", _lrgap.index.min(), "{:g}")
_kn = pd.read_csv(TABLES / "q2_grid_knn_tuned.csv")
_knd = _kn[_kn.param_model__weights == "distance"].set_index("param_model__n_neighbors").mean_test_macro_f1
num("KnnGapFiftyOneHundredOne", abs(_knd[101] - _knd[51]), "{:.4f}")
_kd = _kn[(_kn.param_model__weights == "distance") & _kn.param_model__n_neighbors.isin([51, 101])]
num("KnnStdMin", _kd.std_test_macro_f1.min(), "{:.3f}")  # fold std of the two compared settings
import re as _re
_pt = pd.read_csv(TABLES / "q4_dt_small_tree_paths.csv")
num("QfPathPdaysSplit", float(_re.search(r"pdays [<>=]+ ([0-9.]+)", _pt.path.iloc[0]).group(1)), "{:.1f}")
num("QfPathRatioD", _pt.yes_rate.iloc[3] / _y4.mean(), "{:.1f}")
num("QfPathAgeSplit", float(_re.search(r"age [<>=]+ ([0-9.]+)", _pt.path.iloc[3]).group(1)), "{:.1f}")
_xrow = ex.loc[ex.previous.idxmax()]
num("ExExtremeRow", int(_xrow.row), "{:d}")
num("ExExtremePrevious", int(_xrow.previous), "{:d}")

# ================================================================ Q5
q5key = {"Logistic Regression": "LR", "Naive Bayes": "NB", "Decision Tree": "DT", "Random Forest": "RF",
         "Gradient Boosting": "GB"}
Q5M = list(q5key)

# Q5(a) cross-validation
cv5 = pd.read_csv(TABLES / "q5_cv_summary.csv").set_index("model").loc[Q5M]
folds5 = pd.read_csv(TABLES / "q5_cv_folds.csv")
rows = []
for m, r in cv5.iterrows():
    k = q5key[m]
    num(f"Qv{k}CvF", r.macro_f1_mean, "{:.3f}"); num(f"Qv{k}CvStd", r.macro_f1_std, "{:.3f}")
    num(f"Qv{k}CvMin", r.macro_f1_min, "{:.3f}"); num(f"Qv{k}CvMax", r.macro_f1_max, "{:.3f}")
    num(f"Qv{k}CvAuc", r.roc_auc_mean, "{:.3f}")
    rows.append([m, pm(r.macro_f1_mean, r.macro_f1_std), f"{r.macro_f1_min:.3f}--{r.macro_f1_max:.3f}",
                 pm(r.accuracy_mean, r.accuracy_std), pm(r.roc_auc_mean, r.roc_auc_std), pm(r.pr_auc_mean, r.pr_auc_std)])
write_table("tab_q5_cv", ["Model", "Macro-F1", "Range over folds", "Accuracy", "ROC-AUC", "PR-AUC"], rows,
            "l c c c c c",
            "Five-fold cross-validation on the training partition (same folds for every candidate, threshold tuned inside each fold): mean $\\pm$ standard deviation over the folds.", "tab:q5cv", size=r"\footnotesize")
assert (cv5.macro_f1_mean - cv5.macro_f1_reported_in_selection).abs().max() < 1e-4
_fw = folds5.pivot(index="fold", columns="model", values="macro_f1")
num("QvGbFoldWins", int((_fw.idxmax(axis=1) == "Gradient Boosting").sum()))
num("QvNFolds", len(_fw))
_gaps = cv5.macro_f1_mean.sort_values(ascending=False)
num("QvCvGapTopThree", _gaps.iloc[0] - _gaps.iloc[2], "{:.4f}")

# Q5(b) robustness
rb = pd.read_csv(TABLES / "q5_robustness.csv")
sev = sorted(rb.severity.unique())
piv = rb.pivot(index="model", columns="severity", values="macro_f1_mean").loc[Q5M]
share = rb.pivot(index="model", columns="severity", values="predicted_yes_share_mean").loc[Q5M]
auc = rb.pivot(index="model", columns="severity", values="roc_auc_mean").loc[Q5M]
mean_change = rb[rb.severity > 0].groupby("model")["macro_f1_drop"].mean().loc[Q5M]
rows = []
for m in Q5M:
    k = q5key[m]
    for s in sev:
        _sw = {0: "Zero", 10: "Ten", 20: "Twenty", 30: "Thirty", 50: "Fifty"}[int(round(s * 100))]
        num(f"Qv{k}Rob{_sw}", piv.loc[m, s], "{:.3f}")
        num(f"Qv{k}Share{_sw}", share.loc[m, s] * 100, "{:.1f}")
    macros[f"Qv{k}RobChange"] = signed(mean_change[m])
    num(f"Qv{k}AucFifty", auc.loc[m, max(sev)], "{:.3f}")
    rows.append([m] + [f3(piv.loc[m, s]) for s in sev] + [signed(mean_change[m]),
                 f"{share.loc[m, 0] * 100:.1f}", f"{share.loc[m, max(sev)] * 100:.1f}"])
write_table("tab_q5_robust", ["Model"] + [f"{int(s * 100)}\\%" for s in sev] + ["Mean change", "Yes 0\\%", "Yes 50\\%"],
            [r"& \multicolumn{5}{c}{validation Macro-F1 at removed share} & & \multicolumn{2}{c}{predicted yes (\%)} \\ "
             r"\cmidrule(lr){2-6}\cmidrule(lr){8-9}"] + rows, "l r r r r r r r r",
            "Robustness to missing feature values on the validation partition (mean over 5 repetitions). Mean change = average change in Macro-F1 relative to the clean data over the severities 10--50\\%.", "tab:q5robust",
            size=r"\footnotesize")
num("QvRobStdMax", rb.macro_f1_std.max(), "{:.3f}")
num("QvNRepeats", int(pd.read_csv(TABLES / "q5_robustness_runs.csv").repetition.max()))
_runs = pd.read_csv(TABLES / "q5_robustness_runs.csv")
_r50 = _runs[_runs.severity == max(sev)].pivot(index="repetition", columns="model", values="macro_f1")
num("QvRfBestRepsFifty", int((_r50.idxmax(axis=1) == "Random Forest").sum()))

# Naive Bayes: likelihood ratio of a category not seen in training (smoothing only)
import warnings as _w5
_w5.filterwarnings("ignore", message="Bins whose width are too small")
from candidates import frozen_candidate as _frozen, load_selected as _load_sel
from preprocessing import CATEGORICAL as _CAT
_nbm = _frozen("Naive Bayes", _load_sel()).fit(X.loc[_tr4], y.loc[_tr4])
_nb = _nbm.estimator_.named_steps["model"]
_unseen = [c for c in _CAT if not (X.loc[_tr4, c] == "unknown").any()]
_ratios = [float(np.exp(_nb.feature_log_prob_[len(NUMERIC) + _CAT.index(c)][1, 0]
                        - _nb.feature_log_prob_[len(NUMERIC) + _CAT.index(c)][0, 0])) for c in _unseen]
num("QvNbRatioMin", min(_ratios), "{:.1f}"); num("QvNbRatioMax", max(_ratios), "{:.1f}")
macros["QvNbUnseenFeatures"] = ", ".join(rf"\texttt{{{c}}}" for c in _unseen)
num("QvNbAlpha", _load_sel()["Naive Bayes"]["params"]["model__alpha"])
num("QvNbCountNo", int(_nb.class_count_[0])); num("QvNbCountYes", int(_nb.class_count_[1]))

# Q5(c) paired bootstrap
bs = pd.read_csv(TABLES / "q5_bootstrap_ci.csv").iloc[0]
num("QvBsDiff", bs.observed_difference, "{:.4f}")
num("QvBsDiffRound", bs.observed_difference, "{:.2f}")
num("QvBsLow", bs.ci95_low, "{:.4f}"); num("QvBsHigh", bs.ci95_high, "{:.4f}")
num("QvBsShare", bs.share_resamples_A_better * 100, "{:.2f}")
num("QvBsN", int(bs.n_clients)); num("QvBsR", int(bs.n_resamples))

# size of the selected decision tree (fitted on the training partition)
from candidates import make_pipeline as _mk
_dtsel = _load_sel()["Decision Tree"]["params"]
_dtm = _mk("Decision Tree", _dtsel).fit(X.loc[_tr4], y.loc[_tr4]).named_steps["model"]
num("QvDTLeaves", int(_dtm.get_n_leaves())); num("QvDTDepth", int(_dtm.get_depth()))

# Q5(d) multi-criteria selection
with open(ROOT / "outputs" / "q5_selection.json") as f:
    sel5 = _json.load(f)
SEL = sel5["selected_model"]
macros["QvSelected"] = SEL
crit_names = {"performance": "Performance", "robustness": "Robustness", "interpretability": "Interpretability",
              "cost": "Cost", "complexity": "Complexity"}
for c, w in sel5["base_weights"].items():
    num(f"QvW{crit_names[c]}", w, "{:.2f}")
raw5 = pd.read_csv(TABLES / "q5_criteria_raw.csv").set_index("model").loc[Q5M]
sc5 = pd.read_csv(TABLES / "q5_criteria_scores.csv").set_index("model").loc[Q5M].clip(lower=0) + 0.0  # avoid -0.00
rows = []
for m in Q5M:
    r, s = raw5.loc[m], sc5.loc[m]
    k = q5key[m]
    num(f"Qv{k}Train", r.train_time_s, "{:.2f}"); num(f"Qv{k}Infer", r.inference_time_s, "{:.3f}")
    for c in crit_names:
        num(f"Qv{k}S{crit_names[c]}", s[c], "{:.2f}")
    num(f"Qv{k}Total", s.total_base, "{:.3f}"); num(f"Qv{k}TotalEq", s.total_equal, "{:.3f}")
    rows.append([m, f3(r.cv_macro_f1), signed(r.mean_macro_f1_change), str(int(r.interpretability_rank)),
                 f"{r.train_time_s:.2f}", f"{r.inference_time_s:.3f}", str(int(r.complexity_rank)),
                 f"{s.performance:.2f}", f"{s.robustness:.2f}", f"{s.interpretability:.2f}", f"{s.cost:.2f}",
                 f"{s.complexity:.2f}", f3(s.total_base), f3(s.total_equal)])
write_table("tab_q5_mcda",
            ["Model", "CV F1", "Change", "Interp.", "Train", "Infer.", "Compl.", "Perf.", "Rob.", "Interp.", "Cost",
             "Compl.", "Total", "Equal"],
            [r"& \multicolumn{6}{c}{raw value} & \multicolumn{5}{c}{normalised score (1 = best)} & \multicolumn{2}{c}{weighted total} \\ "
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-12}\cmidrule(lr){13-14}"] + rows,
            "l r r r r r r r r r r r r r",
            "Multi-criteria selection table. Raw values: mean CV Macro-F1 (Q5a), mean change in Macro-F1 with 10--50\\% missing values (Q5b), judged ranks for interpretability and implementation complexity (1 = best), and training and inference time in seconds (measured with \\texttt{n\\_jobs} = 1 where supported). Total = weighted sum with the base weights; Equal = all weights 0.2. Times were measured separately from Table~\\ref{tab:q4val}; small differences between runs are expected.", "tab:q5mcda", size=r"\scriptsize\setlength{\tabcolsep}{2.5pt}")
_order = sc5.total_base.sort_values(ascending=False)
macros["QvSecond"] = _order.index[1]
_gb_perf_gap = raw5.loc["Gradient Boosting", "cv_macro_f1"] - raw5.loc[SEL, "cv_macro_f1"]
num("QvCvGapGbSel", _gb_perf_gap, "{:.4f}")
num("QvCvGapNbGb", raw5.loc["Gradient Boosting", "cv_macro_f1"] - raw5.loc["Naive Bayes", "cv_macro_f1"], "{:.3f}")
macros["QvEqualWinner"] = sc5.total_equal.idxmax()

oat5 = pd.read_csv(TABLES / "q5_sensitivity_oat.csv")
rows = [[crit_names[r.criterion], f"{r.base_weight:.2f}", f"{r.weight_from:.2f}--{r.weight_to:.2f}", r.winner]
        for _, r in oat5.iterrows()]
write_table("tab_q5_oat", ["Varied criterion", "Base weight", "Weight range", "Winner"], rows, "l r c l",
            "Sensitivity to one weight at a time: weight ranges (step 0.01) that give the same winner; the other weights keep their base proportions.", "tab:q5oat", size=r"\small")
_switch = oat5[oat5.winner != SEL]
assert len(_switch) == 1, "text assumes a single switch"
num("QvSwitchFrom", _switch.weight_from.iloc[0], "{:.2f}")
macros["QvSwitchCrit"] = _switch.criterion.iloc[0]
macros["QvSwitchWinner"] = _switch.winner.iloc[0]

rnd5 = pd.read_csv(TABLES / "q5_sensitivity_random.csv").set_index("model").loc[Q5M]
rows = []
for m, r in rnd5.iterrows():
    k = q5key[m]
    num(f"Qv{k}RndShare", r.share * 100, "{:.1f}")
    mw = ["--"] * 5 if r.wins == 0 else [f"{r[f'mean_w_{c}']:.2f}" for c in crit_names]
    if r.wins > 0:
        for c in crit_names:
            num(f"Qv{k}RndW{crit_names[c]}", r[f"mean_w_{c}"], "{:.2f}")
    rows.append([m, fint(r.wins), f"{r.share * 100:.1f}"] + mw)
write_table("tab_q5_random", ["Model", "Wins", "Share (\\%)", "Perf.", "Rob.", "Interp.", "Cost", "Compl."],
            [r"& & & \multicolumn{5}{c}{mean weights of the vectors won} \\ \cmidrule(lr){4-8}"] + rows,
            "l r r r r r r r",
            f"Random-weight sensitivity: winner over {int(rnd5.wins.sum()):,} weight vectors drawn uniformly from all "
            "non-negative weights that sum to 1 (Dirichlet, all parameters 1).".replace(",", "{,}"), "tab:q5random",
            size=r"\small")
num("QvNRandom", int(rnd5.wins.sum()))

# Q5(e) test evaluation
tm_all = pd.read_csv(TABLES / "q5_test_metrics.csv").set_index("model")
Q5OTHER = {"k-NN": "KNN", "AdaBoost": "Ada", "Dummy": "Dummy"}  # finalised Q2/Q4 models that are not Q5 candidates
tm = tm_all.loc[Q5M]
pc = pd.read_csv(TABLES / "q5_test_per_class.csv")
pcy_all = pc[pc["class"] == "yes"].set_index("model")
pcy = pcy_all.loc[Q5M]
tb = pd.read_csv(TABLES / "q5_test_bootstrap.csv").set_index("model")
rows = []
for m in Q5M:
    k = q5key[m]
    r = tm.loc[m]
    num(f"Qv{k}Val", r.val_macro_f1, "{:.3f}"); num(f"Qv{k}Test", r.test_macro_f1, "{:.3f}")
    num(f"Qv{k}TestAcc", r.test_accuracy, "{:.3f}"); num(f"Qv{k}TestAuc", r.test_roc_auc, "{:.3f}")
    num(f"Qv{k}TestPr", r.test_pr_auc, "{:.3f}")
    num(f"Qv{k}TestRecYes", pcy.loc[m, "recall"], "{:.3f}"); num(f"Qv{k}TestFYes", pcy.loc[m, "f1"], "{:.3f}")
    num(f"Qv{k}TestTp", int(round(pcy.loc[m, "recall"] * pcy.loc[m, "support"])))
    num(f"Qv{k}TestLow", tb.loc[m, "ci_low"], "{:.3f}"); num(f"Qv{k}TestHigh", tb.loc[m, "ci_high"], "{:.3f}")
    name = m + (" (selected)" if m == SEL else "")
    rows.append([name, f3(r.cv_macro_f1), f3(r.val_macro_f1), f3(r.test_macro_f1),
                 f"[{tb.loc[m, 'ci_low']:.3f}, {tb.loc[m, 'ci_high']:.3f}]", f3(r.test_accuracy), f3(r.test_roc_auc),
                 f3(r.test_pr_auc), f3(pcy.loc[m, "precision"]), f3(pcy.loc[m, "recall"]), f3(pcy.loc[m, "f1"])])
rows.append(r"\midrule \multicolumn{11}{l}{\emph{Other finalised models of Q2 and Q4 (not Q5 candidates)}} \\")
for m, k in Q5OTHER.items():
    r = tm_all.loc[m]
    num(f"Qv{k}Test", r.test_macro_f1, "{:.3f}"); num(f"Qv{k}TestAcc", r.test_accuracy, "{:.3f}")
    num(f"Qv{k}TestLow", tb.loc[m, "ci_low"], "{:.3f}"); num(f"Qv{k}TestHigh", tb.loc[m, "ci_high"], "{:.3f}")
    rows.append([m, f3(r.cv_macro_f1), f3(r.val_macro_f1), f3(r.test_macro_f1),
                 f"[{tb.loc[m, 'ci_low']:.3f}, {tb.loc[m, 'ci_high']:.3f}]", f3(r.test_accuracy), f3(r.test_roc_auc),
                 f3(r.test_pr_auc), f3(pcy_all.loc[m, "precision"]), f3(pcy_all.loc[m, "recall"]),
                 f3(pcy_all.loc[m, "f1"])])
_vt_all = (tm_all.test_macro_f1 - tm_all.val_macro_f1).abs()
num("QvValTestMaxGapAll", _vt_all.max(), "{:.3f}")
write_table("tab_q5_test",
            ["Model", "CV", "Val.", "Test", "95\\% CI", "Acc.", "ROC-AUC", "PR-AUC", "Prec. yes", "Rec. yes", "F1 yes"],
            [r"& \multicolumn{4}{c}{Macro-F1} & \multicolumn{6}{c}{test} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-11}"] + rows,
            "l r r r c r r r r r r",
            "Single evaluation on the test partition, each model fitted on the training partition: the frozen candidates and, for reference, the other finalised models of Q2 and Q4. 95\\% CI: percentile bootstrap over test clients (10{,}000 resamples).", "tab:q5test",
            size=r"\scriptsize\setlength{\tabcolsep}{3pt}")
_cvrank = tm.cv_macro_f1.rank(ascending=False)
num("QvTestSameOrder", int((tm.test_rank == _cvrank).all()))
assert (tm.test_rank == _cvrank).all(), "text says the test order equals the CV order"
_d = [i for i in tb.index if " - " in i][0]
num("QvTestDiff", tb.loc[_d, "test_macro_f1"], "{:.4f}")
num("QvTestDiffLow", tb.loc[_d, "ci_low"], "{:.4f}"); num("QvTestDiffHigh", tb.loc[_d, "ci_high"], "{:.4f}")
num("QvTestN", int(tb.n_clients.iloc[0]))
num("QvTestYes", int(pcy.support.iloc[0]))
num("QvTpGapGbSel", int(round(pcy.loc["Gradient Boosting", "recall"] * pcy.support.iloc[0]))
    - int(round(pcy.loc[SEL, "recall"] * pcy.support.iloc[0])))
_vt = (tm.test_macro_f1 - tm.val_macro_f1).abs()
num("QvValTestMaxGap", _vt.max(), "{:.3f}")

# ---------------------------------------------------------------- write macros
lines = ["% Generated by src/make_report_tables.py -- do not edit by hand."]
lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"Wrote {len(macros)} macros and {len(list(OUT.glob('tab_*.tex')))} tables to {OUT}")
