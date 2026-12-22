import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze  # noqa: E402
import check_readme  # noqa: E402


def frame(rows):
    base = {"permitnum": "x", "permitclass": "Commercial", "permittypedesc": "New",
            "housingcategory": "N/A", "dependentbuilding": "0", "originalzip": "98101",
            "relatedmup": None, "zoning": None, "standardplan": None, "estprojectcost": 1000.0,
            "housingunitsadded": 0.0, "housingunitsremoved": 0.0, "description": "construct",
            "planreviewcompletedate": "2023-01-01", "applieddate": pd.Timestamp("2022-01-01"),
            "daysplanreviewcity": 10.0, "daysoutcorrections": 5.0, "numberreviewcycles": 2.0}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_scope_drops_child_records_and_bad_days():
    d = frame([{"numberreviewcycles": 0.0}, {"daysoutcorrections": -3.0},
               {"planreviewcompletedate": None}, {}])
    r = analyze.scope(d)
    assert len(r) == 1
    assert r["review_days"].iloc[0] == 15


def test_features_use_only_intake_fields():
    later = {"issueddate", "statuscurrent", "daysoutcorrections", "daysplanreviewcity",
             "numberreviewcycles", "planreviewcompletedate", "readytoissuedate",
             "totaldaysplanreview", "initialreviewcompletedate"}
    f = analyze.features(analyze.scope(frame([{}])))
    assert not later & set(f.columns)
    assert not later & set(analyze.CAT + analyze.NUM)


def test_top_k_stats():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    s = np.array([.9, .8, .7, .1, .2, .3, .1, .1, .1, .1])
    days = np.array([10, 10, 0, 0, 20, 0, 0, 0, 0, 0])
    out = analyze.top_k_stats(y, s, days, share=0.2)
    assert out["k"] == 2 and out["precision"] == 1.0
    assert abs(out["recall"] - 2 / 3) < 1e-9
    assert out["share_of_correction_days"] == 0.5


def test_time_split_has_no_overlap():
    m = json.loads((ROOT / "results" / "model.json").read_text())
    assert m["train_window"].endswith(f"{analyze.TRAIN_END} (exclusive)")
    assert m["test_window"].startswith(f"applied {analyze.TRAIN_END}")


def test_results_are_consistent():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    m = json.loads((ROOT / "results" / "model.json").read_text())
    assert m["train_n"] + m["test_n"] == s["plan_reviewed_permits"]
    full = m["models"]["intake_fields_plus_description"]
    assert full["auc"] > m["models"]["permit_class_rate"]["auc"]
    by = pd.read_csv(ROOT / "results" / "by_cycles.csv")
    assert by["permits"].sum() == s["plan_reviewed_permits"]
    assert abs(by["share_of_review_days"].sum() - 1) < 1e-3


def test_readme_headline_matches_results():
    assert check_readme.check() == {}
