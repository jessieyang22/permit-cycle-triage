"""Fail if the README headline numbers differ from results/*.json written by analyze.py."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).parent


def pct(x):
    return f"{round(x * 100)}%"


def expected():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    m = json.loads((ROOT / "results" / "model.json").read_text())
    full = m["models"]["intake_fields_plus_description"]
    base = m["models"]["permit_class_rate"]
    notext = m["models"]["intake_fields_no_text"]
    return {
        "plan_reviewed_permits": f"{s['plan_reviewed_permits']:,}",
        "multi_cycle_share": pct(s["multi_cycle_share"]),
        "multi_cycle_share_of_review_days": pct(s["multi_cycle_share_of_review_days"]),
        "applicant_share_of_review_days": pct(s["applicant_share_of_review_days"]),
        "median_review_days_multi": f"{int(s['median_review_days_multi'])} days",
        "median_review_days_not_multi": f"{int(s['median_review_days_not_multi'])} days",
        "test_n": f"{m['test_n']:,}",
        "auc_full": f"{full['auc']:.2f}",
        "auc_notext": f"{notext['auc']:.2f}",
        "auc_base": f"{base['auc']:.2f}",
        "precision_full": pct(full["precision"]),
        "base_rate": pct(full["base_rate"]),
        "precision_base": pct(base["precision"]),
        "days_full": pct(full["share_of_correction_days"]),
    }


def headline():
    text = (ROOT / "README.md").read_text()
    start = text.index("<!-- headline:start -->")
    end = text.index("<!-- headline:end -->")
    return text[start:end]


def check():
    block = headline()
    missing = {k: v for k, v in expected().items() if v not in block}
    return missing


if __name__ == "__main__":
    missing = check()
    if missing:
        print("README headline does not match results:", missing)
        sys.exit(1)
    print(f"README headline matches results ({len(expected())} numbers checked)")
