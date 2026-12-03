"""Unit tests for 7-domain statistical analysis, recommendation, and edge cases."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import process_all_data
from analysis import (
    DOMAIN_LABELS,
    analyze_migration,
    clean_json,
    compare_regions,
    compute_correlation,
    compute_sensitivity,
    min_max_normalize_series,
    recommend_regions,
)


@pytest.fixture(scope="module")
def data_bundle():
    return process_all_data()


def test_scenario_1_infant_care_family(data_bundle):
    panel = data_bundle["panel"]
    res = recommend_regions(
        panel,
        {
            "year": "2024",
            "monthly_income_manwon": 550,
            "own_funds_manwon": 15000,
            "max_loan_manwon": 15000,
            "loan_rate_pct": 4.0,
            "housing_type": "전세",
            "max_budget_manwon": 30000,
            "weights": {"housing": 15, "economy": 10, "childcare": 35, "education": 10, "medical": 20, "living": 5, "safety": 5},
        },
    )
    assert "error" not in res
    assert len(res["top5"]) == 5
    assert res["normalized_weights_pct"]["childcare"] == 35.0
    assert res["top5"][0]["data_completeness_pct"] == 100.0


def test_scenario_2_housing_saver_family(data_bundle):
    panel = data_bundle["panel"]
    res = recommend_regions(
        panel,
        {
            "year": "2024",
            "monthly_income_manwon": 400,
            "own_funds_manwon": 5000,
            "max_loan_manwon": 9000,
            "loan_rate_pct": 4.2,
            "housing_type": "월세",
            "monthly_rent_manwon": 60,
            "max_budget_manwon": 14000,
            "weights": {"housing": 45, "economy": 20, "childcare": 10, "education": 10, "medical": 5, "living": 5, "safety": 5},
        },
    )
    assert "error" not in res
    assert res["effective_budget_manwon"] == 14000
    assert res["housing_burden_pct"] > 0


def test_scenario_3_school_age_family(data_bundle):
    panel = data_bundle["panel"]
    res = recommend_regions(
        panel,
        {
            "year": "2024",
            "monthly_income_manwon": 650,
            "own_funds_manwon": 20000,
            "max_loan_manwon": 20000,
            "loan_rate_pct": 3.8,
            "housing_type": "매매",
            "max_budget_manwon": 40000,
            "preferred_regions": ["서울특별시", "경기도", "세종특별자치시", "대전광역시", "부산광역시"],
            "weights": {"housing": 15, "economy": 15, "childcare": 10, "education": 35, "medical": 10, "living": 5, "safety": 10},
        },
    )
    assert "error" not in res
    assert len(res["all_regions"]) == 5


def test_scenario_4_weight_change_shifts_ranking(data_bundle):
    panel = data_bundle["panel"]
    base = {"year": "2024", "monthly_income_manwon": 500, "own_funds_manwon": 15000, "max_loan_manwon": 15000, "max_budget_manwon": 30000}
    r1 = recommend_regions(panel, {**base, "weights": {"housing": 70, "economy": 5, "childcare": 5, "education": 5, "medical": 5, "living": 5, "safety": 5}})
    r2 = recommend_regions(panel, {**base, "weights": {"housing": 5, "economy": 5, "childcare": 5, "education": 5, "medical": 70, "living": 5, "safety": 5}})
    assert r1["top5"][0]["region"] != r2["top5"][0]["region"]
    sens = compute_sensitivity(panel, {**base, "weights": {k: 15 for k in DOMAIN_LABELS}}, "medical")
    assert len(sens["scenarios"]) == 4


def test_scenario_5_edge_cases(data_bundle):
    panel = data_bundle["panel"]
    assert "error" in recommend_regions(panel, {"monthly_income_manwon": 500, "weights": {k: 0 for k in DOMAIN_LABELS}})
    assert "error" in recommend_regions(panel, {"monthly_income_manwon": 0, "weights": {"housing": 100}})
    assert "error" in recommend_regions(panel, {"monthly_income_manwon": 500, "max_budget_manwon": -10, "weights": {"housing": 100}})
    r0 = recommend_regions(panel, {"monthly_income_manwon": 500, "own_funds_manwon": 0, "max_loan_manwon": 0, "max_budget_manwon": 0, "weights": {"housing": 100}})
    assert all(x["budget_met"] is False for x in r0["all_regions"])
    s = pd.Series([10.0, 10.0, np.nan])
    assert min_max_normalize_series(s, True).iloc[0] == 50.0
    assert "error" in compare_regions(panel, ["서울특별시"], "2024")
    dumped = json.dumps(clean_json({"a": float("nan"), "b": float("inf")}))
    assert "NaN" not in dumped and "Infinity" not in dumped


def test_youth_migration_and_correlation(data_bundle):
    mig = analyze_migration(
        data_bundle["panel"],
        data_bundle["national_income_children"],
        data_bundle["youth_20_34"],
        data_bundle["youth_19_34"],
        year="2024",
        age_band="youth_19_34",
        gender="계",
    )
    assert len(mig["regions"]) == 17
    assert len(mig["age_gender_breakdown"]) == 6
    corr = compute_correlation(data_bundle["panel"], "pediatrics_per_10k_children", "avg_children", year="2024")
    assert corr["n"] == 17
