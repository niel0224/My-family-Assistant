"""
Statistical analysis, normalization, recommendation, correlation, and sensitivity
engine for My Family Assistant (7 active settlement domains + youth migration).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("my_family_assistant")

# 7 active settlement domains: (column_name, label, higher_is_better, unit)
DOMAIN_INDICATORS: dict[str, list[tuple[str, str, bool, str]]] = {
    "housing": [
        ("housing_all_sale_manwon", "주택종합 평균 매매가", False, "만원"),
        ("housing_all_jeonse_manwon", "주택종합 평균 전세가", False, "만원"),
        ("housing_all_rent_manwon", "주택종합 평균 월세가", False, "만원"),
        ("homeownership_rate_pct", "신혼부부 주택 소유율", True, "%"),
        ("asset_share_under_300m_pct", "3억원 이하 주택자산 비율", True, "%"),
    ],
    "economy": [
        ("income_median_manwon", "신혼부부 소득 중앙값", True, "만원"),
        ("income_mean_manwon", "신혼부부 소득 평균", True, "만원"),
        ("dual_income_ratio_pct", "신혼부부 맞벌이 비율", True, "%"),
    ],
    "childcare": [
        ("daycare_per_1000_infants", "영유아 1,000명당 어린이집 수", True, "개소"),
        ("avg_children", "신혼부부 평균 출생아 수", True, "명"),
        ("infant_ratio_pct", "영유아(0~5세) 인구 비중", True, "%"),
        ("hh_3p_plus_ratio_pct", "3인 이상 신혼가구 비율", True, "%"),
    ],
    "education": [
        ("elementary_students_per_class", "초등학교 학급당 학생 수", False, "명"),
        ("elementary_students_per_teacher", "초등학교 교원 1인당 학생 수", False, "명"),
        ("kindergarten_students_per_class", "유치원 학급당 원아 수", False, "명"),
        ("libraries_per_100k", "인구 10만명당 공공도서관 수", True, "개"),
    ],
    "medical": [
        ("doctors_per_1000", "인구 천명당 의사 수", True, "명"),
        ("pediatrics_per_10k_children", "아동 1만명당 소아청소년과 의원 수", True, "개소"),
        ("general_hospitals_per_100k", "인구 10만명당 종합병원 수", True, "개소"),
        ("total_medical_per_10k", "인구 1만명당 병·의원 수", True, "개소"),
    ],
    "living": [
        ("park_area_per_1000", "인구 천명당 도시공원 면적", True, "천㎡"),
        ("library_seats_per_capita", "1인당 공공도서관 열람석 수", True, "석"),
    ],
    "safety": [
        ("traffic_accidents_per_10k", "인구 1만명당 교통사고 건수", False, "건"),
        ("child_traffic_accidents_per_10k", "아동 1만명당 어린이 교통사고 건수", False, "건"),
    ],
}

DOMAIN_LABELS = {
    "housing": "주거·자산",
    "economy": "경제·소득",
    "childcare": "육아·보육",
    "education": "교육 환경",
    "medical": "의료 환경",
    "living": "생활 환경",
    "safety": "안전 환경",
}

PRESET_WEIGHTS: dict[str, dict[str, Any]] = {
    "balanced": {
        "label": "균형형 (예시 프리셋)",
        "weights": {"housing": 15, "economy": 15, "childcare": 15, "education": 15, "medical": 15, "living": 15, "safety": 10},
    },
    "housing_saver": {
        "label": "주거비·자산 절약형 (예시 프리셋)",
        "weights": {"housing": 40, "economy": 20, "childcare": 10, "education": 10, "medical": 5, "living": 10, "safety": 5},
    },
    "infant_care": {
        "label": "영유아 육아 중심형 (예시 프리셋)",
        "weights": {"housing": 15, "economy": 10, "childcare": 35, "education": 10, "medical": 20, "living": 5, "safety": 5},
    },
    "education_focus": {
        "label": "교육환경 중심형 (예시 프리셋)",
        "weights": {"housing": 15, "economy": 15, "childcare": 10, "education": 35, "medical": 10, "living": 10, "safety": 5},
    },
    "medical_focus": {
        "label": "의료환경 중심형 (예시 프리셋)",
        "weights": {"housing": 15, "economy": 15, "childcare": 15, "education": 10, "medical": 35, "living": 5, "safety": 5},
    },
    "economy_focus": {
        "label": "소득·맞벌이 중심형 (예시 프리셋)",
        "weights": {"housing": 15, "economy": 40, "childcare": 15, "education": 10, "medical": 10, "living": 5, "safety": 5},
    },
    "living_focus": {
        "label": "생활 편의 중심형 (예시 프리셋)",
        "weights": {"housing": 15, "economy": 15, "childcare": 10, "education": 15, "medical": 10, "living": 30, "safety": 5},
    },
    "safety_focus": {
        "label": "안전 중심형 (예시 프리셋)",
        "weights": {"housing": 15, "economy": 10, "childcare": 15, "education": 15, "medical": 10, "living": 5, "safety": 30},
    },
}


def clean_json(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 4)
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    return obj


def min_max_normalize_series(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=s.index)
    vmin, vmax = valid.min(), valid.max()
    if math.isclose(vmax, vmin, rel_tol=1e-12, abs_tol=1e-12):
        return s.apply(lambda x: 50.0 if pd.notna(x) else np.nan)
    if higher_is_better:
        return ((s - vmin) / (vmax - vmin) * 100.0).round(2)
    return ((vmax - s) / (vmax - vmin) * 100.0).round(2)


def analyze_migration(
    panel_df: pd.DataFrame,
    national_income_children_df: pd.DataFrame,
    youth_20_34_df: pd.DataFrame | None = None,
    youth_19_34_df: pd.DataFrame | None = None,
    year: str = "2024",
    region: str = "전체",
    move_type: str = "all",
    age_band: str = "youth_19_34",
    gender: str = "계",
) -> dict[str, Any]:
    """Tab 1: Youth (19~34 / 20~34) & total population migration analysis."""
    logger.info("[ANALYSIS] Migration year=%s region=%s age_band=%s gender=%s", year, region, age_band, gender)
    df_yr = panel_df[panel_df["year"].astype(str) == str(year)].copy()
    if df_yr.empty:
        return {"error": f"선택한 연도({year})에 해당하는 데이터가 없습니다."}

    # Determine which migration series to display on map/ranking
    if age_band == "youth_19_34" and youth_19_34_df is not None and not youth_19_34_df.empty:
        ym = youth_19_34_df[(youth_19_34_df["year"].astype(str) == str(year)) & (youth_19_34_df["gender"] == gender)]
        ym_map = dict(zip(ym["region"], ym["youth_19_34_net_migration"]))
        df_yr["active_net_migration"] = df_yr["region"].map(ym_map)
        df_yr["active_net_rate_pct"] = (df_yr["active_net_migration"] / df_yr["youth_19_34_pop"].replace(0, np.nan) * 100).round(3)
        df_yr["active_in"] = df_yr["in_migration"]
        df_yr["active_out"] = df_yr["out_migration"]
    elif age_band in ("20~24세", "25~29세", "30~34세") and youth_20_34_df is not None and not youth_20_34_df.empty:
        ym = youth_20_34_df[(youth_20_34_df["year"].astype(str) == str(year)) & (youth_20_34_df["gender"] == gender) & (youth_20_34_df["age_group"] == age_band)]
        df_yr["active_in"] = df_yr["region"].map(dict(zip(ym["region"], ym["in_migration"])))
        df_yr["active_out"] = df_yr["region"].map(dict(zip(ym["region"], ym["out_migration"])))
        df_yr["active_net_migration"] = df_yr["region"].map(dict(zip(ym["region"], ym["net_migration"])))
        df_yr["active_net_rate_pct"] = (df_yr["active_net_migration"] / df_yr["youth_20_34_pop"].replace(0, np.nan) * 100).round(3)
    else:
        in_col = "inter_sido_in" if move_type == "inter_sido" else "in_migration"
        out_col = "inter_sido_out" if move_type == "inter_sido" else "out_migration"
        net_col = "inter_sido_net" if move_type == "inter_sido" else "net_migration"
        rate_col = "inter_sido_net_rate_pct" if move_type == "inter_sido" else "net_migration_rate_pct"
        df_yr["active_in"] = df_yr[in_col]
        df_yr["active_out"] = df_yr[out_col]
        df_yr["active_net_migration"] = df_yr[net_col]
        df_yr["active_net_rate_pct"] = df_yr[rate_col]

    df_sorted = df_yr.sort_values("active_net_rate_pct", ascending=False, na_position="last")

    if region != "전체" and region in df_yr["region"].values:
        row = df_yr[df_yr["region"] == region].iloc[0]
        kpi = {
            "scope": region,
            "total_pop": row.get("total_pop"),
            "youth_pop": row.get("youth_19_34_pop"),
            "youth_ratio_pct": round(row.get("youth_19_34_pop") / row.get("total_pop") * 100, 2) if row.get("total_pop") else None,
            "infant_pop": row.get("infant_pop"),
            "newlywed_couples": row.get("newlywed_couples"),
            "net_migration": row.get("active_net_migration"),
            "net_migration_rate_pct": row.get("active_net_rate_pct"),
        }
    else:
        tot_pop = df_yr["total_pop"].sum(min_count=1)
        y1934_tot = df_yr["youth_19_34_pop"].sum(min_count=1)
        tot_net = df_yr["active_net_migration"].sum(min_count=1)
        kpi = {
            "scope": "전국 17개 시도 합계",
            "total_pop": tot_pop,
            "youth_pop": y1934_tot,
            "youth_ratio_pct": round(y1934_tot / tot_pop * 100, 2) if tot_pop else None,
            "infant_pop": df_yr["infant_pop"].sum(min_count=1),
            "newlywed_couples": df_yr["newlywed_couples"].sum(min_count=1),
            "net_migration": tot_net,
            "net_migration_rate_pct": round(tot_net / (y1934_tot if "youth" in age_band or "세" in age_band else tot_pop) * 100, 3) if tot_pop else None,
        }

    regions_table = [
        {
            "region": r["region"],
            "short_name": r.get("short_name"),
            "total_pop": r.get("total_pop"),
            "youth_pop": r.get("youth_19_34_pop"),
            "youth_ratio_pct": r.get("youth_ratio_pct"),
            "infant_pop": r.get("infant_pop"),
            "newlywed_couples": r.get("newlywed_couples"),
            "in_migration": r.get("active_in"),
            "out_migration": r.get("active_out"),
            "net_migration": r.get("active_net_migration"),
            "net_migration_rate_pct": r.get("active_net_rate_pct"),
            "lat": r.get("lat"),
            "lon": r.get("lon"),
        }
        for _, r in df_sorted.iterrows()
    ]

    # Trend (2017~2025)
    if region != "전체" and region in panel_df["region"].values:
        trend_df = panel_df[panel_df["region"] == region].sort_values("year")
        trend_records = trend_df[["year", "total_pop", "youth_19_34_pop", "infant_pop", "newlywed_couples", "net_migration", "youth_19_34_net_migration"]].to_dict("records")
    else:
        grp = panel_df.groupby("year", as_index=False).agg(
            {"total_pop": "sum", "youth_19_34_pop": "sum", "infant_pop": "sum", "newlywed_couples": "sum", "net_migration": "sum", "youth_19_34_net_migration": "sum"}
        ).sort_values("year")
        trend_records = grp.to_dict("records")

    # Youth 20~34 age-band & gender breakdown for selected region/year
    age_gender_breakdown = []
    if youth_20_34_df is not None and not youth_20_34_df.empty:
        target_reg = "전국" if region == "전체" else region
        sub_ag = youth_20_34_df[(youth_20_34_df["year"].astype(str) == str(year)) & (youth_20_34_df["region"] == target_reg) & (youth_20_34_df["gender"].isin(["남자", "여자"]))]
        age_gender_breakdown = sub_ag[["age_group", "gender", "in_migration", "out_migration", "net_migration"]].to_dict("records")

    bench_yr = str(year) if str(year) in national_income_children_df["year"].astype(str).values else "2024"
    inc_ch = national_income_children_df[(national_income_children_df["year"].astype(str) == bench_yr) & (national_income_children_df["income_bracket"] != "합계")].to_dict("records")

    return clean_json({
        "year": str(year),
        "region": region,
        "move_type": move_type,
        "age_band": age_band,
        "gender": gender,
        "kpi": kpi,
        "regions": regions_table,
        "trend": trend_records,
        "age_gender_breakdown": age_gender_breakdown,
        "income_childbirth_benchmark": {"year": bench_yr, "rows": inc_ch},
        "data_notes": {
            "migration_scope": "청년층(19~34세) 및 20~34세 성별·연령별 이동 통계(2017~2025년)가 반영되었습니다. (전출지-전입지 OD 및 전입 사유는 원자료 미포함)",
            "caution": "청년 순유입이 많다는 이유만으로 해당 지역의 육아 및 정주 환경이 우수하다고 단정하지 않습니다.",
        },
    })


def _compute_normalized_panel(panel_df: pd.DataFrame, year: str) -> pd.DataFrame:
    df_yr = panel_df[panel_df["year"].astype(str) == str(year)].copy()
    if df_yr.empty:
        return df_yr
    for domain, indicators in DOMAIN_INDICATORS.items():
        norm_cols = []
        for col, _, higher_better, _ in indicators:
            ncol = f"_norm_{col}"
            df_yr[ncol] = min_max_normalize_series(df_yr[col], higher_better) if col in df_yr.columns else np.nan
            norm_cols.append(ncol)
        df_yr[f"score_{domain}"] = df_yr[norm_cols].mean(axis=1, skipna=True).round(2)
    return df_yr


def _build_strengths_weaknesses(row: pd.Series, df_yr: pd.DataFrame) -> tuple[list[str], list[str]]:
    checks = [
        ("income_median_manwon", "소득 중앙값", "만원", True),
        ("homeownership_rate_pct", "주택 소유율", "%", True),
        ("asset_share_under_300m_pct", "3억이하 자산비율", "%", True),
        ("daycare_per_1000_infants", "영유아 천명당 어린이집", "개소", True),
        ("elementary_students_per_class", "초등 학급당 학생수", "명", False),
        ("pediatrics_per_10k_children", "아동 만명당 소아과", "개소", True),
        ("park_area_per_1000", "인구 천명당 공원면적", "천㎡", True),
        ("child_traffic_accidents_per_10k", "아동 만명당 교통사고", "건", False),
    ]
    ranked = []
    for col, label, unit, hb in checks:
        val = row.get(col)
        if pd.isna(val):
            continue
        valid = df_yr[col].dropna()
        if valid.empty:
            continue
        rank = int((valid > val).sum() + 1) if hb else int((valid < val).sum() + 1)
        ranked.append((rank, len(valid), label, val, unit))
    ranked.sort(key=lambda x: x[0])
    strengths = [f"{lbl} {val:,.2f}{u} ({rk}/{tot}위)" for rk, tot, lbl, val, u in ranked[:3] if rk <= 6]
    weaknesses = [f"{lbl} {val:,.2f}{u} ({rk}/{tot}위)" for rk, tot, lbl, val, u in reversed(ranked[-3:]) if rk >= tot - 5]
    return strengths, weaknesses


def compare_regions(panel_df: pd.DataFrame, regions: list[str], year: str = "2024") -> dict[str, Any]:
    if not regions or len(regions) < 2:
        return {"error": "비교할 지역을 최소 2개 이상 선택해 주세요."}
    if len(regions) > 5:
        return {"error": "비교 지역은 최대 5개까지 선택할 수 있습니다."}

    df_norm = _compute_normalized_panel(panel_df, year)
    if df_norm.empty:
        return {"error": f"{year}년 데이터가 존재하지 않습니다."}

    sub = df_norm[df_norm["region"].isin(regions)].copy()
    if len(sub) < 2:
        return {"error": "선택한 지역 중 데이터에 존재하는 지역이 2개 미만입니다."}

    results = []
    for _, row in sub.iterrows():
        strengths, weaknesses = _build_strengths_weaknesses(row, df_norm)
        results.append({
            "region": row["region"],
            "short_name": row.get("short_name"),
            "lat": row.get("lat"),
            "lon": row.get("lon"),
            "metrics": {
                "apt_sale_manwon": row.get("apt_sale_manwon"),
                "apt_jeonse_manwon": row.get("apt_jeonse_manwon"),
                "apt_rent_manwon": row.get("apt_rent_manwon"),
                "housing_all_sale_manwon": row.get("housing_all_sale_manwon"),
                "housing_all_jeonse_manwon": row.get("housing_all_jeonse_manwon"),
                "housing_all_rent_manwon": row.get("housing_all_rent_manwon"),
                "income_median_manwon": row.get("income_median_manwon"),
                "dual_income_ratio_pct": row.get("dual_income_ratio_pct"),
                "homeownership_rate_pct": row.get("homeownership_rate_pct"),
                "asset_share_under_300m_pct": row.get("asset_share_under_300m_pct"),
                "daycare_per_1000_infants": row.get("daycare_per_1000_infants"),
                "avg_children": row.get("avg_children"),
                "elementary_students_per_class": row.get("elementary_students_per_class"),
                "libraries_per_100k": row.get("libraries_per_100k"),
                "doctors_per_1000": row.get("doctors_per_1000"),
                "pediatrics_per_10k_children": row.get("pediatrics_per_10k_children"),
                "general_hospitals": row.get("general_hospitals"),
                "general_hospitals_per_100k": row.get("general_hospitals_per_100k"),
                "total_medical_per_10k": row.get("total_medical_per_10k"),
                "park_area_per_1000": row.get("park_area_per_1000"),
                "traffic_accidents_per_10k": row.get("traffic_accidents_per_10k"),
                "child_traffic_accidents_per_10k": row.get("child_traffic_accidents_per_10k"),
                "youth_19_34_net_rate_pct": row.get("youth_19_34_net_rate_pct"),
            },
            "domain_scores": {d: row.get(f"score_{d}") for d in DOMAIN_LABELS},
            "strengths": strengths,
            "weaknesses": weaknesses,
        })

    order_map = {r: i for i, r in enumerate(regions)}
    results.sort(key=lambda x: order_map.get(x["region"], 99))

    return clean_json({
        "year": str(year),
        "regions": results,
        "domain_labels": DOMAIN_LABELS,
        "unavailable_domains": [{"key": "support_policy", "label": "출산·양육 지원정책", "reason": "원자료 미제공"}],
    })


def _estimate_budget_match_share(row: pd.Series, total_budget_manwon: float) -> tuple[float | None, str]:
    if total_budget_manwon <= 0:
        return 0.0, "예산 0원 이하 (충족 구간 없음)"
    tot = row.get("asset_total_couples")
    if pd.isna(tot) or tot <= 0:
        return None, "주택자산 가액 데이터 없음"
    if total_budget_manwon < 6000:
        u60 = row.get("asset_under_60m")
        return (round(u60 / tot * 100, 2) if pd.notna(u60) else None), "6천만원 이하 구간 기준"
    if total_budget_manwon < 15000:
        return row.get("asset_share_under_150m_pct"), "1.5억원 이하 구간 기준"
    if total_budget_manwon < 30000:
        return row.get("asset_share_under_300m_pct"), "3억원 이하 구간 기준"
    if total_budget_manwon < 60000:
        return row.get("asset_share_under_600m_pct"), "6억원 이하 구간 기준"
    return 100.0, "6억원 초과 포함 전 구간 충족"


def recommend_regions(panel_df: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    year = str(params.get("year", "2024"))
    monthly_income = float(params.get("monthly_income_manwon", 0) or 0)
    own_funds = float(params.get("own_funds_manwon", 0) or 0)
    max_loan = float(params.get("max_loan_manwon", 0) or 0)
    loan_rate = float(params.get("loan_rate_pct", 4.0) or 0)
    max_budget = float(params.get("max_budget_manwon", 0) or 0)
    housing_type = str(params.get("housing_type", "매매"))
    housing_unit_type = str(params.get("housing_unit_type", "housing_all"))
    monthly_rent_input = float(params.get("monthly_rent_manwon", 0) or 0)
    target_burden = float(params.get("target_burden_pct", 30.0) or 30.0)
    preferred_regions = params.get("preferred_regions") or []
    raw_weights = params.get("weights") or {}

    if monthly_income <= 0:
        return {"error": "부부 합산 월 실수령액은 0원보다 커야 합니다."}
    if own_funds < 0 or max_loan < 0 or max_budget < 0 or loan_rate < 0 or monthly_rent_input < 0:
        return {"error": "보유 자금, 대출액, 예산 및 금리는 음수가 될 수 없습니다."}

    w_keys = list(DOMAIN_LABELS.keys())
    w_vals = {k: max(0.0, float(raw_weights.get(k, 0) or 0)) for k in w_keys}
    w_sum = sum(w_vals.values())
    if w_sum <= 0:
        return {"error": "모든 분야의 중요도가 0입니다. 최소 1개 이상의 분야에 가중치를 설정해 주세요."}

    norm_weights = {k: round(v / w_sum, 6) for k, v in w_vals.items()}
    pct_weights = {k: round(v / w_sum * 100, 1) for k, v in w_vals.items()}

    df_norm = _compute_normalized_panel(panel_df, year)
    if df_norm.empty:
        return {"error": f"{year}년 데이터가 존재하지 않습니다."}

    capital_limit = own_funds + max_loan
    effective_budget = min(max_budget, capital_limit) if max_budget > 0 else capital_limit
    monthly_interest = round(max_loan * (loan_rate / 100.0) / 12.0, 1)
    est_monthly_cost = monthly_interest + (monthly_rent_input if housing_type == "월세" else 0.0)
    burden_pct = round(est_monthly_cost / monthly_income * 100.0, 2)

    all_required_cols = [col for inds in DOMAIN_INDICATORS.values() for col, _, _, _ in inds]

    candidates = df_norm.copy()
    if preferred_regions and "전체" not in preferred_regions:
        filtered = candidates[candidates["region"].isin(preferred_regions)]
        if not filtered.empty:
            candidates = filtered

    price_prefix = housing_unit_type if housing_unit_type in ("housing_all", "apt", "villa", "house") else "housing_all"
    price_suffix = "sale_manwon" if housing_type == "매매" else ("jeonse_manwon" if housing_type == "전세" else "rent_manwon")
    price_col = f"{price_prefix}_{price_suffix}"

    ranked = []
    for _, row in candidates.iterrows():
        d_scores = {k: float(row.get(f"score_{k}") if pd.notna(row.get(f"score_{k}")) else 50.0) for k in w_keys}
        w_contrib = {k: round(d_scores[k] * norm_weights[k], 2) for k in w_keys}
        total_score = round(sum(d_scores[k] * norm_weights[k] for k in w_keys), 2)

        region_price = row.get(price_col)
        region_price_val = float(region_price) if pd.notna(region_price) else None

        if housing_type in ("매매", "전세"):
            needed_loan = min(max_loan, max(0.0, (region_price_val or 0.0) - own_funds)) if region_price_val is not None else max_loan
            reg_monthly_cost = round(needed_loan * (loan_rate / 100.0) / 12.0, 1)
            reg_burden_pct = round(reg_monthly_cost / monthly_income * 100.0, 2)
            budget_met = bool(effective_budget > 0 and region_price_val is not None and region_price_val <= effective_budget)
        else:
            reg_rent = monthly_rent_input if monthly_rent_input > 0 else (region_price_val or 0.0)
            reg_monthly_cost = round(reg_rent + (max_loan * (loan_rate / 100.0) / 12.0), 1)
            reg_burden_pct = round(reg_monthly_cost / monthly_income * 100.0, 2)
            budget_met = bool(effective_budget > 0 and reg_burden_pct <= target_burden)

        budget_share, budget_note = _estimate_budget_match_share(row, effective_budget)

        available_cnt = sum(1 for c in all_required_cols if pd.notna(row.get(c)))
        completeness = round(available_cnt / len(all_required_cols) * 100.0, 1)
        strengths, weaknesses = _build_strengths_weaknesses(row, df_norm)

        ranked.append({
            "region": row["region"],
            "short_name": row.get("short_name"),
            "total_score": total_score,
            "domain_scores": d_scores,
            "weighted_contributions": w_contrib,
            "region_avg_price_manwon": region_price_val,
            "budget_match_share_pct": budget_share,
            "budget_match_note": budget_note,
            "budget_met": budget_met,
            "est_monthly_housing_cost_manwon": reg_monthly_cost,
            "housing_burden_pct": reg_burden_pct,
            "burden_exceeds_target": reg_burden_pct > target_burden,
            "data_completeness_pct": completeness,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "lat": row.get("lat"),
            "lon": row.get("lon"),
        })

    ranked.sort(key=lambda x: (x["budget_met"], x["total_score"]), reverse=True)
    for idx, item in enumerate(ranked, 1):
        item["rank"] = idx

    return clean_json({
        "year": year,
        "housing_type": housing_type,
        "housing_unit_type": housing_unit_type,
        "effective_budget_manwon": effective_budget,
        "est_monthly_cost_manwon": est_monthly_cost,
        "housing_burden_pct": burden_pct,
        "target_burden_pct": target_burden,
        "normalized_weights_pct": pct_weights,
        "top5": ranked[:5],
        "all_regions": ranked,
        "note": "7대 정주 분야 + 한국부동산원 주택유형별(주택종합/아파트/연립·다세대/단독) 평균 매매·전세·월세 실가격 기반 산출.",
    })


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta function."""
    am, bm, az = 1.0, 1.0, 1.0
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    bz = 1.0 - qab * x / qap
    for m in range(1, 200):
        em = float(m)
        tem = em + em
        d = em * (b - em) * x / ((qam + tem) * (a + tem))
        ap = az + d * am
        bp = bz + d * bm
        d = -(a + em) * (qab + em) * x / ((a + tem) * (qap + tem))
        app = ap + d * az
        bpp = bp + d * bz
        aold = az
        am, bm, az, bz = ap / bpp, bp / bpp, app / bpp, 1.0
        if abs(az - aold) < 3e-12 * abs(az):
            return az
    return az


def _student_t_two_tailed_p(r: float, n: int) -> float:
    """Exact two-tailed p-value for correlation r with df = n - 2."""
    if n <= 2:
        return 1.0
    if abs(r) >= 1.0 - 1e-12:
        return 0.0
    df = n - 2
    t2 = (r * r * df) / max(1e-15, 1.0 - r * r)
    x = df / (df + t2)
    a, b = df / 2.0, 0.5
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def compute_correlation(panel_df: pd.DataFrame, x_col: str, y_col: str, year: str = "2024") -> dict[str, Any]:
    df_yr = panel_df[panel_df["year"].astype(str) == str(year)].copy()
    if x_col not in df_yr.columns or y_col not in df_yr.columns:
        return {"error": "요청한 지표 컬럼이 데이터에 존재하지 않습니다."}
    sub = df_yr[["region", "short_name", x_col, y_col]].dropna()
    n = len(sub)
    if n < 3:
        return {"error": f"상관관계 분석을 위한 유효 표본 수({n})가 부족합니다."}
    xs = sub[x_col].astype(float)
    ys = sub[y_col].astype(float)
    pr = float(xs.corr(ys, method="pearson"))
    sr = float(xs.corr(ys, method="spearman"))
    pp = _student_t_two_tailed_p(pr, n)
    sp = _student_t_two_tailed_p(sr, n)
    return clean_json({
        "year": str(year), "x_col": x_col, "y_col": y_col, "n": n, "geo_unit": "전국 17개 시도",
        "pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp),
        "points": sub.to_dict("records"),
        "disclaimer": "지역 단위 상관계수이며, 두 지표 간의 인과관계를 의미하지 않습니다.",
    })


def compute_sensitivity(panel_df: pd.DataFrame, params: dict[str, Any], target_domain: str = "housing") -> dict[str, Any]:
    if target_domain not in DOMAIN_LABELS:
        target_domain = "housing"
    base_weights = dict(params.get("weights") or {k: 15 for k in DOMAIN_LABELS})
    scenarios = []
    for label, mult in [("가중치 -50%", 0.5), ("기본 설정", 1.0), ("가중치 +50%", 1.5), ("가중치 2배", 2.0)]:
        mod_w = dict(base_weights)
        mod_w[target_domain] = max(0.0, float(mod_w.get(target_domain, 15)) * mult)
        if sum(mod_w.values()) <= 0:
            continue
        p_copy = dict(params)
        p_copy["weights"] = mod_w
        res = recommend_regions(panel_df, p_copy)
        if "top5" in res:
            scenarios.append({
                "scenario": label,
                "weights_pct": res["normalized_weights_pct"],
                "top5": [{"rank": r["rank"], "region": r["region"], "score": r["total_score"]} for r in res["top5"]],
            })
    return clean_json({"target_domain": target_domain, "target_label": DOMAIN_LABELS[target_domain], "scenarios": scenarios})
