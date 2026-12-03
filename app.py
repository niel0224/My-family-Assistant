"""
Flask backend server for My Family Assistant (우리 가족 정착도우미).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file

from analysis import (
    DOMAIN_LABELS,
    PRESET_WEIGHTS,
    analyze_migration,
    clean_json,
    compare_regions,
    compute_correlation,
    compute_sensitivity,
    recommend_regions,
)
from data_processor import PROCESSED_DIR, STANDARD_SIDO_LIST, process_all_data

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("my_family_assistant")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.config["JSON_AS_ASCII"] = False
app.config["TEMPLATES_AUTO_RELOAD"] = True

# Load and preprocess local data on startup
STARTUP_ERROR = None
try:
    logger.info("[SERVER] Initializing local public datasets...")
    DATA_STORE = process_all_data()
    PANEL_DF = DATA_STORE["panel"]
    YOUTH_20_34_DF = DATA_STORE["youth_20_34"]
    YOUTH_19_34_DF = DATA_STORE["youth_19_34"]
    NAT_INC_CH_DF = DATA_STORE["national_income_children"]
    METADATA = DATA_STORE["metadata"]
    logger.info("[SERVER] Initialization complete: %d regions loaded", len(METADATA.get("regions", [])))
except Exception as exc:
    import traceback
    STARTUP_ERROR = traceback.format_exc()
    logger.error("[ERROR] Startup data load failed: %s", exc)
    DATA_STORE = {}
    PANEL_DF = YOUTH_20_34_DF = YOUTH_19_34_DF = NAT_INC_CH_DF = None
    METADATA = {"regions": STANDARD_SIDO_LIST}


def _api_ok(data: dict[str, Any], status: int = 200):
    return jsonify({"status": "ok", "data": clean_json(data)}), status


def _api_err(message: str, status: int = 400):
    logger.warning("[ERROR] API error (%d): %s", status, message)
    return jsonify({"status": "error", "message": message}), status


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return _api_ok(
        {
            "server": "running",
            "startup_error": STARTUP_ERROR,
            "data_loaded": PANEL_DF is not None and not PANEL_DF.empty,
            "region_count": len(METADATA.get("regions", [])),
            "panel_rows": int(len(PANEL_DF)) if PANEL_DF is not None else 0,
            "has_geojson": METADATA.get("has_geojson", False),
        }
    )


@app.route("/api/metadata")
def api_metadata():
    logger.info("[REQUEST] GET /api/metadata")
    return _api_ok(METADATA)


@app.route("/api/filters")
def api_filters():
    logger.info("[REQUEST] GET /api/filters")
    return _api_ok(
        {
            "years": METADATA.get("common_years", ["2024"]),
            "all_years": METADATA.get("all_panel_years", ["2024"]),
            "default_year": METADATA.get("latest_common_year", "2024"),
            "regions": STANDARD_SIDO_LIST,
            "housing_types": ["매매", "전세", "월세"],
            "move_types": [
                {"value": "all", "label": "전체 이동 (시도내+시도간)"},
                {"value": "inter_sido", "label": "시도간 이동"},
            ],
            "age_bands": [
                {"value": "youth_19_34", "label": "청년층 (19~34세)"},
                {"value": "20~24세", "label": "20~24세"},
                {"value": "25~29세", "label": "25~29세"},
                {"value": "30~34세", "label": "30~34세"},
                {"value": "all_pop", "label": "전체 연령 (총계)"},
            ],
            "genders": ["계", "남자", "여자"],
            "presets": PRESET_WEIGHTS,
            "domains": DOMAIN_LABELS,
            "correlation_indicators": [
                {"col": "apt_sale_manwon", "label": "아파트 평균 매매가격 (만원)"},
                {"col": "apt_jeonse_manwon", "label": "아파트 평균 전세가격 (만원)"},
                {"col": "apt_rent_manwon", "label": "아파트 평균 월세가격 (만원)"},
                {"col": "housing_all_sale_manwon", "label": "주택종합 평균 매매가격 (만원)"},
                {"col": "income_median_manwon", "label": "신혼부부 소득 중앙값 (만원)"},
                {"col": "homeownership_rate_pct", "label": "신혼부부 주택 소유율 (%)"},
                {"col": "asset_share_under_300m_pct", "label": "3억원 이하 주택자산 비율 (%)"},
                {"col": "daycare_per_1000_infants", "label": "영유아 1,000명당 어린이집 수 (개소)"},
                {"col": "elementary_students_per_class", "label": "초등 학급당 학생 수 (명)"},
                {"col": "pediatrics_per_10k_children", "label": "아동 1만명당 소아청소년과 의원 (개소)"},
                {"col": "doctors_per_1000", "label": "인구 천명당 의사 수 (명)"},
                {"col": "general_hospitals_per_100k", "label": "인구 10만명당 종합병원 수 (개소)"},
                {"col": "total_medical_per_10k", "label": "인구 1만명당 병·의원 수 (개소)"},
                {"col": "park_area_per_1000", "label": "인구 천명당 도시공원 면적 (천㎡)"},
                {"col": "child_traffic_accidents_per_10k", "label": "아동 1만명당 어린이 교통사고 (건)"},
                {"col": "avg_children", "label": "평균 출생아 수 (명)"},
                {"col": "youth_19_34_net_rate_pct", "label": "청년(19~34세) 순이동률 (%)"},
                {"col": "net_migration_rate_pct", "label": "전체 인구 순이동률 (%)"},
            ],
        }
    )


@app.route("/api/regions")
def api_regions():
    return _api_ok({"regions": STANDARD_SIDO_LIST, "geo_unit": METADATA.get("geo_unit")})


@app.route("/api/map")
def api_map():
    year = request.args.get("year", METADATA.get("latest_common_year", "2024"))
    move_type = request.args.get("move_type", "all")
    logger.info("[REQUEST] GET /api/map year=%s move_type=%s", year, move_type)

    mig = analyze_migration(PANEL_DF, NAT_INC_CH_DF, YOUTH_20_34_DF, YOUTH_19_34_DF, year=year, region="전체", move_type=move_type)
    if "error" in mig:
        return _api_err(mig["error"], 400)

    geojson_data = None
    if METADATA.get("geo_files"):
        try:
            with open(METADATA["geo_files"][0]["path"], "r", encoding="utf-8") as f:
                geojson_data = json.load(f)
        except Exception as exc:
            logger.warning("[ERROR] Failed to read GeoJSON: %s", exc)

    return _api_ok(
        {
            "year": year,
            "has_geojson": geojson_data is not None,
            "geojson": geojson_data,
            "regions": mig["regions"],
        }
    )


@app.route("/api/migration", methods=["POST"])
def api_migration():
    payload = request.get_json(silent=True) or {}
    year = str(payload.get("year", METADATA.get("latest_common_year", "2024")))
    region = str(payload.get("region", "전체"))
    move_type = str(payload.get("move_type", "all"))
    age_band = str(payload.get("age_band", "youth_19_34"))
    gender = str(payload.get("gender", "계"))
    logger.info("[REQUEST] POST /api/migration year=%s region=%s age_band=%s gender=%s", year, region, age_band, gender)

    res = analyze_migration(
        PANEL_DF,
        NAT_INC_CH_DF,
        YOUTH_20_34_DF,
        YOUTH_19_34_DF,
        year=year,
        region=region,
        move_type=move_type,
        age_band=age_band,
        gender=gender,
    )
    if "error" in res:
        return _api_err(res["error"], 400)
    logger.info("[RESPONSE] /api/migration regions=%d", len(res.get("regions", [])))
    return _api_ok(res)


@app.route("/api/region/compare", methods=["POST"])
def api_region_compare():
    payload = request.get_json(silent=True) or {}
    regions = payload.get("regions", [])
    year = str(payload.get("year", METADATA.get("latest_common_year", "2024")))
    logger.info("[REQUEST] POST /api/region/compare count=%d year=%s", len(regions), year)

    res = compare_regions(PANEL_DF, regions=regions, year=year)
    if "error" in res:
        return _api_err(res["error"], 400)
    return _api_ok(res)


@app.route("/api/region/recommend", methods=["POST"])
def api_region_recommend():
    payload = request.get_json(silent=True) or {}
    logger.info("[REQUEST] POST /api/region/recommend housing_type=%s", payload.get("housing_type", "매매"))
    res = recommend_regions(PANEL_DF, payload)
    if "error" in res:
        return _api_err(res["error"], 400)
    logger.info("[RECOMMEND] Top1=%s score=%s", res["top5"][0]["region"], res["top5"][0]["total_score"])
    return _api_ok(res)


@app.route("/api/housing/budget", methods=["POST"])
def api_housing_budget():
    payload = request.get_json(silent=True) or {}
    monthly_income = float(payload.get("monthly_income_manwon", 0) or 0)
    own_funds = float(payload.get("own_funds_manwon", 0) or 0)
    max_loan = float(payload.get("max_loan_manwon", 0) or 0)
    loan_rate = float(payload.get("loan_rate_pct", 4.0) or 0)
    monthly_rent = float(payload.get("monthly_rent_manwon", 0) or 0)
    housing_type = str(payload.get("housing_type", "매매"))

    if monthly_income <= 0:
        return _api_err("월 실수령액은 0보다 커야 합니다.", 400)
    if own_funds < 0 or max_loan < 0 or loan_rate < 0 or monthly_rent < 0:
        return _api_err("금액 및 금리는 음수가 될 수 없습니다.", 400)

    monthly_interest = round(max_loan * (loan_rate / 100.0) / 12.0, 1)
    est_cost = monthly_interest + (monthly_rent if housing_type == "월세" else 0.0)
    burden_pct = round(est_cost / monthly_income * 100.0, 2)
    return _api_ok(
        {
            "total_capital_manwon": own_funds + max_loan,
            "monthly_interest_manwon": monthly_interest,
            "est_monthly_cost_manwon": est_cost,
            "housing_burden_pct": burden_pct,
        }
    )


@app.route("/api/correlation", methods=["POST"])
def api_correlation():
    payload = request.get_json(silent=True) or {}
    x_col = str(payload.get("x_col", "income_median_manwon"))
    y_col = str(payload.get("y_col", "net_migration_rate_pct"))
    year = str(payload.get("year", METADATA.get("latest_common_year", "2024")))
    logger.info("[REQUEST] POST /api/correlation x=%s y=%s year=%s", x_col, y_col, year)
    res = compute_correlation(PANEL_DF, x_col=x_col, y_col=y_col, year=year)
    if "error" in res:
        return _api_err(res["error"], 400)
    return _api_ok(res)


@app.route("/api/sensitivity", methods=["POST"])
def api_sensitivity():
    payload = request.get_json(silent=True) or {}
    target_domain = str(payload.get("target_domain", "housing"))
    logger.info("[REQUEST] POST /api/sensitivity target=%s", target_domain)
    res = compute_sensitivity(PANEL_DF, payload, target_domain=target_domain)
    return _api_ok(res)


@app.route("/api/download")
def api_download():
    csv_path = os.path.join(PROCESSED_DIR, "sido_panel.csv")
    if not os.path.exists(csv_path):
        return _api_err("전처리된 파일이 존재하지 않습니다.", 404)
    return send_file(csv_path, as_attachment=True, download_name="my_family_assistant_sido_panel.csv")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info("[SERVER] Starting Flask on http://127.0.0.1:%d", port)
    app.run(host="127.0.0.1", port=port, debug=debug)
