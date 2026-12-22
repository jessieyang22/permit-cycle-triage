"""Seattle building permits: where review time goes, and can intake data flag multi-cycle permits.

Writes results/summary.json, results/by_class.csv, results/by_cycles.csv, results/model.json.
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = pathlib.Path(__file__).parent
DATA = ROOT / "data"
RES = ROOT / "results"

TRAIN_END = "2023-01-01"   # train on applications filed 2019-2022
TEST_END = "2024-07-01"    # test on applications filed 2023-01 to 2024-06
MULTI = 3                  # label: 3+ review cycles = two or more rounds of corrections
TOP_SHARE = 0.20

CAT = ["permitclass", "permittypedesc", "housingcategory", "dependentbuilding", "zip3",
       "has_mup", "zone_family", "standardplan"]
NUM = ["log_cost", "units_added", "units_removed", "desc_len"]


def load():
    d = pd.read_json(DATA / "seattle_building_2019_2024h1.json.gz", dtype=False)
    d["applieddate"] = pd.to_datetime(d["applieddate"])
    for c in ["totaldaysplanreview", "daysplanreviewcity", "daysoutcorrections",
              "numberreviewcycles", "estprojectcost", "housingunitsadded", "housingunitsremoved"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def scope(d):
    """Permits that went through plan review and finished it, with sane day counts."""
    r = d[d["planreviewcompletedate"].notna() & d["numberreviewcycles"].notna()].copy()
    r = r[(r["daysplanreviewcity"] >= 0) & (r["daysoutcorrections"] >= 0)]
    # 0-cycle rows are mostly child construction records ("review and processing for N records
    # under X-CN"). Their review cycles are tracked on the parent record, so they are dropped.
    r = r[r["numberreviewcycles"] >= 1]
    r["review_days"] = r["daysplanreviewcity"] + r["daysoutcorrections"]
    return r


def features(r):
    f = pd.DataFrame(index=r.index)
    f["permitclass"] = r["permitclass"].fillna("NA")
    f["permittypedesc"] = r["permittypedesc"].fillna("NA")
    f["housingcategory"] = r["housingcategory"].fillna("NA")
    f["dependentbuilding"] = r["dependentbuilding"].fillna("NA").astype(str)
    f["zip3"] = r["originalzip"].fillna("NA").astype(str).str[:5]
    f["has_mup"] = r["relatedmup"].notna().astype(str)
    z = r["zoning"].fillna("NA").astype(str).str.split(",").str[0].str.strip()
    f["zone_family"] = z.str.extract(r"^([A-Z]+)", expand=False).fillna("NA")
    f["standardplan"] = r["standardplan"].fillna("NA").astype(str)
    f["log_cost"] = np.log1p(r["estprojectcost"].fillna(0).clip(lower=0))
    f["units_added"] = r["housingunitsadded"].fillna(0).clip(0, 500)
    f["units_removed"] = r["housingunitsremoved"].fillna(0).clip(0, 500)
    f["desc_len"] = r["description"].fillna("").str.len().clip(0, 2000)
    f["description"] = r["description"].fillna("").str.lower()
    return f


def model(text=True):
    cols = [("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT),
            ("num", StandardScaler(), NUM)]
    if text:
        cols.append(("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000,
                                             sublinear_tf=True), "description"))
    return Pipeline([("prep", ColumnTransformer(cols)),
                     ("lr", LogisticRegression(max_iter=3000))])


def top_k_stats(y, score, days, share=TOP_SHARE):
    order = np.argsort(-score)
    k = int(round(len(y) * share))
    top = order[:k]
    return {
        "k": k,
        "precision": float(y[top].mean()),
        "recall": float(y[top].sum() / y.sum()),
        "base_rate": float(y.mean()),
        "share_of_correction_days": float(days[top].sum() / days.sum()),
    }


def main():
    RES.mkdir(exist_ok=True)
    d = load()
    r_all = d[d["planreviewcompletedate"].notna() & d["numberreviewcycles"].notna()]
    zero_cycle_dropped = int((pd.to_numeric(r_all["numberreviewcycles"]) == 0).sum())
    r = scope(d)

    # 1) where the review days go
    total_days = r["review_days"].sum()
    applicant_days = r["daysoutcorrections"].sum()
    r["cyc_bucket"] = pd.cut(r["numberreviewcycles"], [0, 2, 3, 4, 100],
                             labels=["1-2", "3", "4", "5+"])
    by_cyc = r.groupby("cyc_bucket", observed=True).agg(
        permits=("permitnum", "size"),
        median_review_days=("review_days", "median"),
        median_city_days=("daysplanreviewcity", "median"),
        median_applicant_days=("daysoutcorrections", "median"),
        total_review_days=("review_days", "sum"),
    )
    by_cyc["share_of_permits"] = by_cyc["permits"] / by_cyc["permits"].sum()
    by_cyc["share_of_review_days"] = by_cyc["total_review_days"] / total_days
    by_cyc.round(4).to_csv(RES / "by_cycles.csv")

    multi = r["numberreviewcycles"] >= MULTI
    by_class = r.groupby("permitclass").agg(
        permits=("permitnum", "size"),
        share_multi_cycle=("numberreviewcycles", lambda s: (s >= MULTI).mean()),
        median_review_days=("review_days", "median"),
        applicant_share_of_days=("daysoutcorrections", "sum"),
        review_days=("review_days", "sum"),
    )
    by_class["applicant_share_of_days"] = by_class["applicant_share_of_days"] / by_class["review_days"]
    by_class = by_class.drop(columns="review_days").sort_values("permits", ascending=False)
    by_class.round(4).to_csv(RES / "by_class.csv")

    # censoring check for the test window
    win = d[(d["applieddate"] >= TRAIN_END) & (d["applieddate"] < TEST_END)]
    in_review = win["statuscurrent"].isin(
        ["Corrections Required", "Reviews In Process", "Application Completed",
         "Awaiting Information", "Additional Info Requested"]).sum()

    summary = {
        "seattle_rows_pulled": int(len(d)),
        "plan_reviewed_permits": int(len(r)),
        "applied_window": "2019-01-01 to 2024-06-30",
        "median_review_days": float(r["review_days"].median()),
        "applicant_share_of_review_days": round(float(applicant_days / total_days), 4),
        "zero_cycle_child_records_dropped": zero_cycle_dropped,
        "at_most_one_correction_round_share": round(float((r["numberreviewcycles"] <= 2).mean()), 4),
        "multi_cycle_share": round(float(multi.mean()), 4),
        "multi_cycle_share_of_review_days": round(float(r.loc[multi, "review_days"].sum() / total_days), 4),
        "multi_cycle_share_of_applicant_days": round(
            float(r.loc[multi, "daysoutcorrections"].sum() / applicant_days), 4),
        "median_review_days_multi": float(r.loc[multi, "review_days"].median()),
        "median_review_days_not_multi": float(r.loc[~multi, "review_days"].median()),
        "test_window_still_in_review": int(in_review),
        "test_window_applications": int(len(win)),
    }

    # 2) intake triage model, time split
    f = features(r)
    y = multi.astype(int).to_numpy()
    tr = (r["applieddate"] < TRAIN_END).to_numpy()
    te = ((r["applieddate"] >= TRAIN_END) & (r["applieddate"] < TEST_END)).to_numpy()
    days = r["daysoutcorrections"].to_numpy()

    out = {"label": f"numberreviewcycles >= {MULTI}", "train_n": int(tr.sum()), "test_n": int(te.sum()),
           "train_window": f"applied 2019-01-01 to {TRAIN_END} (exclusive)",
           "test_window": f"applied {TRAIN_END} to {TEST_END} (exclusive)",
           "top_share": TOP_SHARE, "models": {}}

    # baseline: permit-class rate from training data
    rate = pd.Series(y[tr]).groupby(f.loc[tr, "permitclass"].to_numpy()).mean()
    base_score = f.loc[te, "permitclass"].map(rate).fillna(y[tr].mean()).to_numpy()
    out["models"]["permit_class_rate"] = {"auc": round(float(roc_auc_score(y[te], base_score)), 4),
                                          **top_k_stats(y[te], base_score, days[te])}

    for name, text in [("intake_fields_no_text", False), ("intake_fields_plus_description", True)]:
        m = model(text).fit(f[tr], y[tr])
        s = m.predict_proba(f[te])[:, 1]
        out["models"][name] = {"auc": round(float(roc_auc_score(y[te], s)), 4),
                               **top_k_stats(y[te], s, days[te])}
        if text:
            lr = m.named_steps["lr"]
            names = m.named_steps["prep"].get_feature_names_out()
            coef = pd.Series(lr.coef_[0], index=names)
            txt = coef[coef.index.str.startswith("txt__")]
            out["top_text_terms_up"] = [t.replace("txt__", "") for t in txt.nlargest(15).index]
            out["top_text_terms_down"] = [t.replace("txt__", "") for t in txt.nsmallest(15).index]

    for k in out["models"].values():
        for kk in ("precision", "recall", "base_rate", "share_of_correction_days"):
            k[kk] = round(k[kk], 4)

    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    (RES / "model.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    print(json.dumps(out, indent=2))
    print(by_cyc.round(3).to_string())
    print(by_class.round(3).to_string())


if __name__ == "__main__":
    main()
