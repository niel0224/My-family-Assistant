"""
Local public data scanner, preprocessor, and integrator for My Family Assistant.

Reads ONLY local files placed in data/raw/ and data/geo/, preserves originals,
saves processed datasets to data/processed/, and documents all sources in
data/data_sources.md.
"""

from __future__ import annotations

import csv
import glob
import json
import logging
import os
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("my_family_assistant")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
GEO_DIR = os.path.join(BASE_DIR, "data", "geo")
IS_VERCEL = bool(os.environ.get("VERCEL"))
PROCESSED_DIR = "/tmp/processed" if IS_VERCEL else os.path.join(BASE_DIR, "data", "processed")
DATA_SOURCES_PATH = os.path.join(BASE_DIR, "data", "data_sources.md")

STANDARD_SIDO_LIST = [
    "서울특별시",
    "부산광역시",
    "대구광역시",
    "인천광역시",
    "광주광역시",
    "대전광역시",
    "울산광역시",
    "세종특별자치시",
    "경기도",
    "강원특별자치도",
    "충청북도",
    "충청남도",
    "전북특별자치도",
    "전라남도",
    "경상북도",
    "경상남도",
    "제주특별자치도",
]

SIDO_CENTROIDS: dict[str, tuple[float, float]] = {
    "서울특별시": (37.5665, 126.9780),
    "부산광역시": (35.1796, 129.0756),
    "대구광역시": (35.8714, 128.6014),
    "인천광역시": (37.4563, 126.7052),
    "광주광역시": (35.1595, 126.8526),
    "대전광역시": (36.3504, 127.3845),
    "울산광역시": (35.5384, 129.3114),
    "세종특별자치시": (36.4800, 127.2890),
    "경기도": (37.4138, 127.5183),
    "강원특별자치도": (37.8228, 128.1555),
    "충청북도": (36.6357, 127.4912),
    "충청남도": (36.6588, 126.6728),
    "전북특별자치도": (35.7175, 127.1530),
    "전라남도": (34.8679, 126.9910),
    "경상북도": (36.4919, 128.8889),
    "경상남도": (35.4606, 128.2132),
    "제주특별자치도": (33.4996, 126.5312),
}

SIDO_SHORT_NAMES: dict[str, str] = {
    "서울특별시": "서울",
    "부산광역시": "부산",
    "대구광역시": "대구",
    "인천광역시": "인천",
    "광주광역시": "광주",
    "대전광역시": "대전",
    "울산광역시": "울산",
    "세종특별자치시": "세종",
    "경기도": "경기",
    "강원특별자치도": "강원",
    "충청북도": "충북",
    "충청남도": "충남",
    "전북특별자치도": "전북",
    "전라남도": "전남",
    "경상북도": "경북",
    "경상남도": "경남",
    "제주특별자치도": "제주",
}

SHORT_TO_FULL_SIDO: dict[str, str] = {v: k for k, v in SIDO_SHORT_NAMES.items()}


@dataclass
class RawFileMeta:
    filename: str
    size_bytes: int
    encoding: str
    row_count: int
    col_count: int
    years: list[str]
    geo_unit: str
    role: str
    notes: str


def read_csv_auto_encoding(filepath: str) -> tuple[list[list[str]], str]:
    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            with open(filepath, "r", encoding=enc, newline="") as f:
                rows = list(csv.reader(f))
            return rows, enc
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unsupported encoding for file: {filepath}")


def to_number(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().strip('"').strip("'").replace(",", "").strip()
    if s in ("", "-", "X", "x", "..", "nan", "NaN", "None"):
        return None
    try:
        num = float(s)
        if np.isnan(num) or np.isinf(num):
            return None
        return num
    except ValueError:
        return None


def _clean_year_label(raw: str) -> str:
    s = str(raw).strip()
    m = re.match(r"^(\d{4})\s*년?$", s)
    if m:
        return m.group(1)
    if "2026.10" in s:
        return "2026.10"
    return s


def _find_file(patterns: list[str]) -> str | None:
    for f in sorted(glob.glob(os.path.join(RAW_DIR, "*"))):
        name = os.path.basename(f)
        if all(p in name for p in patterns):
            return f
    return None


def _parse_migration(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    header_years = [_clean_year_label(x) for x in rows[0]]
    header_metrics = [x.strip() for x in rows[1]]
    metric_map = {
        "총전입 (명)": "in_migration",
        "총전출 (명)": "out_migration",
        "순이동 (명)": "net_migration",
        "시도내이동-시군구내 (명)": "intra_sigungu",
        "시도내이동-시군구간 전입 (명)": "intra_sido_in",
        "시도내이동-시군구간 전출 (명)": "intra_sido_out",
        "시도간전입 (명)": "inter_sido_in",
        "시도간전출 (명)": "inter_sido_out",
    }
    records: dict[tuple[str, str], dict[str, Any]] = {}
    years_seen: set[str] = set()
    for r in rows[2:]:
        if not r or len(r) < 4:
            continue
        region = r[0].strip()
        for idx in range(3, min(len(r), len(header_years))):
            yr = header_years[idx]
            col_key = metric_map.get(header_metrics[idx] if idx < len(header_metrics) else "")
            if not col_key or not yr:
                continue
            years_seen.add(yr)
            key = (region, yr)
            if key not in records:
                records[key] = {"region": region, "year": yr, "is_annual": yr.isdigit()}
            records[key][col_key] = to_number(r[idx])

    df = pd.DataFrame(list(records.values()))
    if not df.empty:
        df["inter_sido_net"] = df["inter_sido_in"] - df["inter_sido_out"]
    meta = RawFileMeta(
        filename=os.path.basename(filepath),
        size_bytes=os.path.getsize(filepath),
        encoding=enc,
        row_count=len(rows),
        col_count=len(rows[0]) if rows else 0,
        years=sorted(years_seen),
        geo_unit="전국 및 17개 시도",
        role="전체 인구이동 통계 (전입·전출·순이동, 시도내/시도간)",
        notes="2016~2025년 연간, 2026.10월 잠정.",
    )
    return df, meta


def _parse_youth_migration_20_34(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    df_raw = pd.read_csv(filepath, encoding="utf-8-sig")
    df_raw["year"] = df_raw["연도"].astype(str).str.strip()
    df_raw["region"] = df_raw["시도"].astype(str).str.strip()
    df_raw["gender"] = df_raw["성별"].astype(str).str.strip()
    df_raw["age_group"] = df_raw["연령별"].astype(str).str.strip().str.replace(" - ", "~", regex=False)
    df_raw["metric"] = df_raw["항목"].astype(str).str.strip()
    df_raw["val"] = pd.to_numeric(df_raw["값"], errors="coerce")

    piv = df_raw.pivot_table(
        index=["region", "year", "gender", "age_group"],
        columns="metric",
        values="val",
        aggfunc="first",
    ).reset_index()
    piv = piv.rename(columns={"총전입": "in_migration", "총전출": "out_migration", "순이동": "net_migration"})
    meta = RawFileMeta(
        filename=os.path.basename(filepath),
        size_bytes=os.path.getsize(filepath),
        encoding="utf-8-sig",
        row_count=len(df_raw) + 1,
        col_count=len(df_raw.columns),
        years=sorted(piv["year"].unique().tolist()),
        geo_unit="전국 및 17개 시도",
        role="청년(20~34세) 연령별·성별 전입·전출·순이동",
        notes="20~24세, 25~29세, 30~34세 및 남/여/계 구분.",
    )
    return piv, meta


def _parse_youth_migration_19_34(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    df_raw = pd.read_csv(filepath, encoding="utf-8-sig")
    df_raw["year"] = df_raw["연도"].astype(str).str.strip()
    df_raw["region"] = df_raw["시도"].astype(str).str.strip()
    df_raw["gender"] = df_raw["성별"].astype(str).str.strip()
    df_raw["val"] = pd.to_numeric(df_raw["값"], errors="coerce")
    df_out = df_raw[["region", "year", "gender", "val"]].rename(columns={"val": "youth_19_34_net_migration"}).copy()
    meta = RawFileMeta(
        filename=os.path.basename(filepath),
        size_bytes=os.path.getsize(filepath),
        encoding="utf-8-sig",
        row_count=len(df_raw) + 1,
        col_count=len(df_raw.columns),
        years=sorted(df_out["year"].unique().tolist()),
        geo_unit="17개 시도",
        role="청년층(19~34세) 성별 순이동자 수",
        notes="2017~2025년 17개 시도별 청년 순이동.",
    )
    return df_out, meta


def _parse_population(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    header = rows[0]
    year_cols = [(idx, _clean_year_label(header[idx])) for idx in range(4, len(header)) if _clean_year_label(header[idx])]
    agg: dict[tuple[str, str], dict[str, float]] = {}

    def _ensure(region: str, yr: str) -> dict[str, float]:
        k = (region, yr)
        if k not in agg:
            agg[k] = {
                "total_pop": np.nan, "male_pop": np.nan, "female_pop": np.nan,
                "youth_pop": 0.0, "youth_19_34_pop": 0.0, "youth_20_34_pop": 0.0,
                "infant_pop": 0.0, "child_pop": 0.0, "child_0_12_pop": 0.0,
                "_youth_count": 0, "_infant_count": 0, "_child_count": 0,
            }
        return agg[k]

    for r in rows[1:]:
        if not r or len(r) < 5:
            continue
        region, age_str, item = r[0].strip(), r[1].strip(), r[2].strip()
        if age_str == "계":
            age_num = -1
        elif age_str == "100세 이상":
            age_num = 100
        elif age_str.endswith("세"):
            try:
                age_num = int(age_str[:-1])
            except ValueError:
                continue
        else:
            continue

        for idx, yr in year_cols:
            if idx >= len(r):
                continue
            val = to_number(r[idx])
            if val is None:
                continue
            rec = _ensure(region, yr)
            if age_num == -1:
                if "총인구수" in item:
                    rec["total_pop"] = val
                elif "남자인구수" in item:
                    rec["male_pop"] = val
                elif "여자인구수" in item:
                    rec["female_pop"] = val
            elif "총인구수" in item:
                if 19 <= age_num <= 39:
                    rec["youth_pop"] += val
                    rec["_youth_count"] += 1
                if 19 <= age_num <= 34:
                    rec["youth_19_34_pop"] += val
                if 20 <= age_num <= 34:
                    rec["youth_20_34_pop"] += val
                if 0 <= age_num <= 5:
                    rec["infant_pop"] += val
                    rec["_infant_count"] += 1
                if 6 <= age_num <= 12:
                    rec["child_pop"] += val
                    rec["_child_count"] += 1
                if 0 <= age_num <= 12:
                    rec["child_0_12_pop"] += val

    records = []
    for (region, yr), d in agg.items():
        if d.pop("_youth_count", 0) == 0:
            d["youth_pop"] = np.nan
        if d.pop("_infant_count", 0) == 0:
            d["infant_pop"] = np.nan
        if d.pop("_child_count", 0) == 0:
            d["child_pop"] = np.nan
        tot = d["total_pop"]
        if pd.notna(tot) and tot > 0:
            d["youth_ratio_pct"] = round(d["youth_pop"] / tot * 100, 2) if pd.notna(d["youth_pop"]) else np.nan
            d["infant_ratio_pct"] = round(d["infant_pop"] / tot * 100, 2) if pd.notna(d["infant_pop"]) else np.nan
            d["child_ratio_pct"] = round(d["child_pop"] / tot * 100, 2) if pd.notna(d["child_pop"]) else np.nan
        else:
            d["youth_ratio_pct"] = d["infant_ratio_pct"] = d["child_ratio_pct"] = np.nan
        records.append({"region": region, "year": yr, "is_annual": yr.isdigit(), **d})

    df = pd.DataFrame(records)
    meta = RawFileMeta(
        filename=os.path.basename(filepath),
        size_bytes=os.path.getsize(filepath),
        encoding=enc,
        row_count=len(rows),
        col_count=len(rows[0]) if rows else 0,
        years=sorted({yr for _, yr in year_cols}),
        geo_unit="전국 및 17개 시도",
        role="1세별 주민등록인구 (청년 19~39세/19~34세, 영유아 0~5세, 아동 6~12세)",
        notes="1세별 원자료 합산.",
    )
    return df, meta


def _parse_newlywed_summary(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    header_years = [_clean_year_label(x) for x in rows[0]]
    header_metrics = [x.strip() for x in rows[1]]

    def _map(m: str) -> str | None:
        for k, v in [
            ("신혼부부 수", "newlywed_couples"),
            ("맞벌이 부부 수", "dual_income_couples"),
            ("맞벌이 비율", "dual_income_ratio_pct"),
            ("주택소유 신혼부부 수", "homeowner_couples"),
            ("주택 소유율", "homeownership_rate_pct"),
            ("총 소유 주택 수", "total_owned_homes"),
            ("평균 소유주택 수", "avg_homes_per_owner"),
            ("평균 출생아 수", "avg_children"),
        ]:
            if k in m:
                return v
        return None

    records: dict[tuple[str, str], dict[str, Any]] = {}
    years_seen: set[str] = set()
    for r in rows[2:]:
        if not r:
            continue
        region = r[0].strip()
        for idx in range(1, min(len(r), len(header_years))):
            yr, ckey = header_years[idx], _map(header_metrics[idx])
            if not ckey or not yr:
                continue
            years_seen.add(yr)
            records.setdefault((region, yr), {"region": region, "year": yr})[ckey] = to_number(r[idx])

    df = pd.DataFrame(list(records.values()))
    meta = RawFileMeta(os.path.basename(filepath), os.path.getsize(filepath), enc, len(rows), len(rows[0]), sorted(years_seen), "전국 및 17개 시도", "시도별 신혼부부 총괄", "2015~2024년.")
    return df, meta


def _parse_newlywed_income(filepath: str) -> tuple[pd.DataFrame, pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    r_yr, r_cat, r_sub = [_clean_year_label(x) for x in rows[0]], [x.strip() for x in rows[1]], [x.strip() for x in rows[2]]
    col_map = {"합계": "inc_share_total", "1000만원미만": "inc_share_under_10m", "1000~3000만원 미만": "inc_share_10m_30m", "3000~5000만원 미만": "inc_share_30m_50m", "5000~7000만원 미만": "inc_share_50m_70m", "7000~10000만원 미만": "inc_share_70m_100m", "10000만원 이상": "inc_share_over_100m"}
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    years_seen: set[str] = set()
    for r in rows[3:]:
        if not r or len(r) < 3:
            continue
        c1, c2 = r[0].strip(), r[1].strip()
        for idx in range(2, min(len(r), len(r_yr))):
            yr, cat, sub = r_yr[idx], r_cat[idx], r_sub[idx]
            if not yr:
                continue
            years_seen.add(yr)
            ckey = "income_mean_manwon" if "소득 평균" in cat else ("income_median_manwon" if "소득 중앙값" in cat else col_map.get(sub))
            if not ckey:
                continue
            records.setdefault((c1, c2, yr), {"char_group": c1, "char_value": c2, "year": yr})[ckey] = to_number(r[idx])
    df_all = pd.DataFrame(list(records.values()))
    df_sido = df_all[df_all["char_group"] == "시도별"].copy().rename(columns={"char_value": "region"}).drop(columns=["char_group"])
    meta = RawFileMeta(os.path.basename(filepath), os.path.getsize(filepath), enc, len(rows), len(rows[0]), sorted(years_seen), "전국 및 17개 시도", "신혼부부 소득 평균·중앙값 및 구간별 비중", "2019~2024년.")
    return df_sido, df_all, meta


def _parse_newlywed_housing_asset(filepath: str) -> tuple[pd.DataFrame, pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    r_yr, r_sub = [_clean_year_label(x) for x in rows[0]], [x.strip() for x in rows[1]]
    bmap = {"합계": "asset_total_couples", "6천만원 이하": "asset_under_60m", "6천만원 초과~1억 5천만원 이하": "asset_60m_150m", "1억 5천만원 초과~3억원 이하": "asset_150m_300m", "3억원 초과~6억원 이하": "asset_300m_600m", "6억원 초과": "asset_over_600m"}
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    years_seen: set[str] = set()
    for r in rows[2:]:
        if not r or len(r) < 3:
            continue
        c1, c2 = r[0].strip(), r[1].strip()
        for idx in range(2, min(len(r), len(r_yr))):
            yr, ckey = r_yr[idx], bmap.get(r_sub[idx])
            if not yr or not ckey:
                continue
            years_seen.add(yr)
            records.setdefault((c1, c2, yr), {"char_group": c1, "char_value": c2, "year": yr})[ckey] = to_number(r[idx])
    df_all = pd.DataFrame(list(records.values()))
    if not df_all.empty:
        tot = df_all["asset_total_couples"].replace(0, np.nan)
        df_all["asset_share_under_150m_pct"] = ((df_all["asset_under_60m"] + df_all["asset_60m_150m"]) / tot * 100).round(2)
        df_all["asset_share_under_300m_pct"] = ((df_all["asset_under_60m"] + df_all["asset_60m_150m"] + df_all["asset_150m_300m"]) / tot * 100).round(2)
        df_all["asset_share_under_600m_pct"] = ((df_all["asset_under_60m"] + df_all["asset_60m_150m"] + df_all["asset_150m_300m"] + df_all["asset_300m_600m"]) / tot * 100).round(2)
        df_all["asset_share_over_600m_pct"] = (df_all["asset_over_600m"] / tot * 100).round(2)
    df_sido = df_all[df_all["char_group"] == "시도별"].copy().rename(columns={"char_value": "region"}).drop(columns=["char_group"])
    meta = RawFileMeta(os.path.basename(filepath), os.path.getsize(filepath), enc, len(rows), len(rows[0]), sorted(years_seen), "전국 및 17개 시도", "신혼부부 주택자산 가액 분포", "2019~2024년.")
    return df_sido, df_all, meta


def _parse_newlywed_marriage_years(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    r_yr, r_sub = [_clean_year_label(x) for x in rows[0]], [x.strip() for x in rows[1]]
    cmap = {"합계": "nw_7yr_total", "1년이내(1년차)": "nw_yr1", "1~2년이내(2년차)": "nw_yr2", "2~3년이내(3년차)": "nw_yr3", "3~4년이내(4년차)": "nw_yr4", "4~5년이내(5년차)": "nw_yr5", "5~6년이내(6년차)": "nw_yr6", "6~7년이내(7년차)": "nw_yr7"}
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    years_seen: set[str] = set()
    for r in rows[2:]:
        if not r or len(r) < 3:
            continue
        c1, c2 = r[0].strip(), r[1].strip()
        for idx in range(2, min(len(r), len(r_yr))):
            yr, ckey = r_yr[idx], cmap.get(r_sub[idx])
            if yr and ckey:
                years_seen.add(yr)
                records.setdefault((c1, c2, yr), {"char_group": c1, "char_value": c2, "year": yr})[ckey] = to_number(r[idx])
    df_all = pd.DataFrame(list(records.values()))
    df_sido = df_all[df_all["char_group"] == "시도별"].copy().rename(columns={"char_value": "region"}).drop(columns=["char_group"])
    meta = RawFileMeta(os.path.basename(filepath), os.path.getsize(filepath), enc, len(rows), len(rows[0]), sorted(years_seen), "전국 및 17개 시도", "혼인연차별 신혼부부 수", "2019~2024년.")
    return df_sido, meta


def _parse_newlywed_household_size(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    r_yr, r_sub = [_clean_year_label(x) for x in rows[0]], [x.strip() for x in rows[1]]
    cmap = {"합계": "hh_total", "1인": "hh_1p", "2인": "hh_2p", "3인": "hh_3p", "4인": "hh_4p", "5인": "hh_5p", "6인": "hh_6p", "7인이상": "hh_7p_plus", "미상": "hh_unknown"}
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    years_seen: set[str] = set()
    for r in rows[2:]:
        if not r or len(r) < 3:
            continue
        c1, c2 = r[0].strip(), r[1].strip()
        for idx in range(2, min(len(r), len(r_yr))):
            yr, ckey = r_yr[idx], cmap.get(r_sub[idx])
            if yr and ckey:
                years_seen.add(yr)
                records.setdefault((c1, c2, yr), {"char_group": c1, "char_value": c2, "year": yr})[ckey] = to_number(r[idx])
    df_all = pd.DataFrame(list(records.values()))
    df_sido = df_all[(df_all["char_group"] == "시도별") & (df_all["char_value"] != "소계")].copy().rename(columns={"char_value": "region"}).drop(columns=["char_group"])
    if not df_sido.empty:
        tot = df_sido["hh_total"].replace(0, np.nan)
        df_sido["hh_3p_plus_ratio_pct"] = ((df_sido["hh_3p"] + df_sido["hh_4p"] + df_sido["hh_5p"] + df_sido["hh_6p"] + df_sido["hh_7p_plus"]) / tot * 100).round(2)
    meta = RawFileMeta(os.path.basename(filepath), os.path.getsize(filepath), enc, len(rows), len(rows[0]), sorted(years_seen), "전국 및 17개 시도", "신혼부부 가구원수별 현황", "2015~2024년.")
    return df_sido, meta


def _parse_income_children_national(filepath: str) -> tuple[pd.DataFrame, RawFileMeta]:
    rows, enc = read_csv_auto_encoding(filepath)
    r_yr, r_cat, r_sub = [_clean_year_label(x) for x in rows[0]], [x.strip() for x in rows[1]], [x.strip() for x in rows[2]]
    records: dict[tuple[str, str], dict[str, Any]] = {}
    years_seen: set[str] = set()
    for r in rows[3:]:
        if not r or len(r) < 2:
            continue
        bracket = r[0].strip()
        for idx in range(1, min(len(r), len(r_yr))):
            yr, cat, sub = r_yr[idx], r_cat[idx], r_sub[idx]
            if not yr:
                continue
            years_seen.add(yr)
            ckey = "no_child_pct" if "자녀없음" in cat else ("has_child_pct" if ("자녀있음" in cat and sub == "소계") else ("child_1_pct" if ("자녀있음" in cat and sub == "1명") else ("child_2_pct" if ("자녀있음" in cat and sub == "2명") else ("child_3plus_pct" if ("자녀있음" in cat and sub == "3명이상") else ("avg_children" if "평균 출생아수" in cat else None)))))
            if ckey:
                records.setdefault((bracket, yr), {"income_bracket": bracket, "year": yr})[ckey] = to_number(r[idx])
    df = pd.DataFrame(list(records.values()))
    meta = RawFileMeta(os.path.basename(filepath), os.path.getsize(filepath), enc, len(rows), len(rows[0]), sorted(years_seen), "전국 (소득구간별)", "소득구간별 출산자녀 현황 (전국 벤치마크)", "2015~2024년.")
    return df, meta


def _parse_kosis_2024_infra() -> tuple[pd.DataFrame, list[RawFileMeta]]:
    """Parse all 2024 KOSIS infrastructure CSVs (daycare, kindergarten, elementary, medical, library, park, safety)."""
    sido_set = set(STANDARD_SIDO_LIST)
    records: dict[str, dict[str, Any]] = {s: {"region": s, "year": "2024"} for s in STANDARD_SIDO_LIST}
    metas: list[RawFileMeta] = []

    # 1. 어린이집
    f = _find_file(["kosis_어린이집_현황_시도_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        for _, r in df[df["C1_NM"].isin(sido_set)].iterrows():
            records[r["C1_NM"]]["daycare_count"] = to_number(r["DT"])
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "어린이집 수 (육아 환경)", "KOSIS 2024"))

    # 2. 유치원
    f = _find_file(["kosis_유치원_개황_시도_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        sub = df[(df["C1_NM"].isin(sido_set)) & (df["C2_NM"] == "계")]
        for _, r in sub.iterrows():
            reg, c3, val = r["C1_NM"], r["C3_NM"], to_number(r["DT"])
            if c3 == "유치원수":
                records[reg]["kindergarten_count"] = val
            elif c3 == "학급수":
                records[reg]["kindergarten_classes"] = val
            elif c3 == "원아수":
                records[reg]["kindergarten_students"] = val
            elif c3 == "교원수":
                records[reg]["kindergarten_teachers"] = val
        for reg, d in records.items():
            if d.get("kindergarten_classes"):
                d["kindergarten_students_per_class"] = round(d["kindergarten_students"] / d["kindergarten_classes"], 2)
            if d.get("kindergarten_teachers"):
                d["kindergarten_students_per_teacher"] = round(d["kindergarten_students"] / d["kindergarten_teachers"], 2)
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "유치원 수·학급당/교원당 원아수 (교육 환경)", "KOSIS 2024"))

    # 3. 초등학교
    f = _find_file(["kosis_초등학교_개황_시도_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        sub = df[(df["C1_NM"].isin(sido_set)) & (df["C2_NM"] == "계")]
        for _, r in sub.iterrows():
            reg, c3, val = r["C1_NM"], r["C3_NM"], to_number(r["DT"])
            if c3 == "학교수":
                records[reg]["elementary_count"] = val
            elif c3 == "학급수":
                records[reg]["elementary_classes"] = val
            elif c3 == "학생수":
                records[reg]["elementary_students"] = val
            elif c3 == "교원수":
                records[reg]["elementary_teachers"] = val
        for reg, d in records.items():
            if d.get("elementary_classes"):
                d["elementary_students_per_class"] = round(d["elementary_students"] / d["elementary_classes"], 2)
            if d.get("elementary_teachers"):
                d["elementary_students_per_teacher"] = round(d["elementary_students"] / d["elementary_teachers"], 2)
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "초등학교 수·학급당/교원당 학생수 (교육 환경)", "KOSIS 2024"))

    # 4. 공공도서관
    f = _find_file(["kosis_공공도서관_현황_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        for _, r in df[df["C1_NM"].isin(sido_set)].iterrows():
            reg, itm, val = r["C1_NM"], r["ITM_NM"], to_number(r["DT"])
            if itm == "도서관 수":
                records[reg]["library_count"] = val
            elif itm == "1인당 도서관 열람석 수":
                records[reg]["library_seats_per_capita"] = val
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "공공도서관 수 및 1인당 열람석 수 (교육·생활)", "KOSIS 2024"))

    # 5. 인구 천명당 도시공원 면적
    f = _find_file(["kosis_인구천명당_도시공원면적_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        for _, r in df[df["C1_NM"].isin(sido_set)].iterrows():
            if "인구천명당 도시공원조성면적" in str(r["ITM_NM"]):
                records[r["C1_NM"]]["park_area_per_1000"] = to_number(r["DT"])
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "인구 천명당 도시공원 면적 (생활 환경)", "KOSIS 2024"))

    # 6. 인구 천명당 의사 수
    f = _find_file(["kosis_인구천명당_의사수_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        for _, r in df[df["C1_NM"].isin(sido_set)].iterrows():
            if "인구 천명당 의료기관 종사 의사수" in str(r["ITM_NM"]):
                records[r["C1_NM"]]["doctors_per_1000"] = to_number(r["DT"])
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "인구 천명당 의사 수 (의료 환경)", "KOSIS 2024"))

    # 7. 표시과목별 의원 현황 (소아청소년과, 산부인과, 전체 의원)
    f = _find_file(["kosis_표시과목별_의원_현황_2024Q4"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        for _, r in df[df["C2_NM"].isin(sido_set)].iterrows():
            reg, subj, val = r["C2_NM"], r["C1_NM"], to_number(r["DT"])
            if subj == "계":
                records[reg]["total_clinics"] = val
            elif subj == "소아청소년과":
                records[reg]["pediatrics_clinics"] = val
            elif subj == "산부인과":
                records[reg]["obgyn_clinics"] = val
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024Q4"], "17개 시도", "소아청소년과·산부인과·전체 의원 수 (의료 환경)", "KOSIS 2024 Q4"))

    # 8. 시도별 교통사고
    f = _find_file(["kosis_시도별_교통사고_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        sub = df[df["C2_NM"] == "전체"]
        for _, r in sub.iterrows():
            reg = SHORT_TO_FULL_SIDO.get(str(r["C1_NM"]).strip())
            if not reg:
                continue
            itm, val = r["ITM_NM"], to_number(r["DT"])
            if itm == "사고건수":
                records[reg]["traffic_accidents"] = val
            elif itm == "사망자수":
                records[reg]["traffic_deaths"] = val
            elif itm == "부상자수":
                records[reg]["traffic_injuries"] = val
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "교통사고 발생건수·사망자수 (안전 환경)", "KOSIS 2024"))

    # 9. 어린이 교통사고
    f = _find_file(["kosis_어린이_교통사고_2024"])
    if f:
        df = pd.read_csv(f, encoding="utf-8-sig")
        for _, r in df[df["C1_NM"].isin(sido_set)].iterrows():
            reg, itm, val = r["C1_NM"], r["ITM_NM"], to_number(r["DT"])
            if itm == "사고건수":
                records[reg]["child_traffic_accidents"] = val
            elif itm == "사망자수":
                records[reg]["child_traffic_deaths"] = val
            elif itm == "부상자수":
                records[reg]["child_traffic_injuries"] = val
        metas.append(RawFileMeta(os.path.basename(f), os.path.getsize(f), "utf-8-sig", len(df)+1, len(df.columns), ["2024"], "17개 시도", "어린이 교통사고 발생건수 (안전 환경)", "KOSIS 2024"))

    return pd.DataFrame(list(records.values())), metas


def _parse_housing_price_csvs() -> tuple[pd.DataFrame, list[RawFileMeta]]:
    """Parse all 12 monthly housing price CSVs (매매/전세/월세 × 주택종합/아파트/연립_다세대/단독주택)."""
    specs = [
        (["평균매매가격", "주택종합"], "housing_all_sale_manwon", "주택종합 평균매매가격"),
        (["평균전세가격", "주택종합"], "housing_all_jeonse_manwon", "주택종합 평균전세가격"),
        (["평균월세가격", "주택종합"], "housing_all_rent_manwon", "주택종합 평균월세가격"),
        (["평균매매가격", "아파트"], "apt_sale_manwon", "아파트 평균매매가격"),
        (["평균전세가격", "아파트"], "apt_jeonse_manwon", "아파트 평균전세가격"),
        (["평균월세가격", "아파트"], "apt_rent_manwon", "아파트 평균월세가격"),
        (["평균매매가격", "연립_다세대"], "villa_sale_manwon", "연립·다세대 평균매매가격"),
        (["평균전세가격", "연립_다세대"], "villa_jeonse_manwon", "연립·다세대 평균전세가격"),
        (["평균월세가격", "연립_다세대"], "villa_rent_manwon", "연립·다세대 평균월세가격"),
        (["평균매매가격", "단독주택"], "house_sale_manwon", "단독주택 평균매매가격"),
        (["평균전세가격", "단독주택"], "house_jeonse_manwon", "단독주택 평균전세가격"),
        (["평균월세가격", "단독주택"], "house_rent_manwon", "단독주택 평균월세가격"),
    ]

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    metas: list[RawFileMeta] = []

    for patterns, col_key, role_desc in specs:
        fpath = _find_file(patterns)
        if not fpath:
            continue
        rows, enc = read_csv_auto_encoding(fpath)
        if not rows:
            continue
        header = rows[0]
        # Find where date columns start (e.g., "2016년 1월")
        date_start = next((i for i, h in enumerate(header) if "년" in h and "월" in h), 4)
        reg_col_idx = date_start - 1

        # Group date columns by year
        year_col_indices: dict[str, list[int]] = {}
        for idx in range(date_start, len(header)):
            m = re.match(r"(\d{4})년", str(header[idx]).strip())
            if m:
                year_col_indices.setdefault(m.group(1), []).append(idx)

        data_start = 2 if rows[2][0].strip().isdigit() else 3
        for r in rows[data_start:]:
            if not r or len(r) <= reg_col_idx:
                continue
            short_reg = r[reg_col_idx].strip()
            prev_reg = r[reg_col_idx - 1].strip() if reg_col_idx >= 1 else ""
            if short_reg not in SHORT_TO_FULL_SIDO or short_reg != prev_reg:
                continue
            full_reg = SHORT_TO_FULL_SIDO[short_reg]
            for yr, idxs in year_col_indices.items():
                vals = [to_number(r[i]) for i in idxs if i < len(r)]
                vals = [v for v in vals if v is not None]
                if vals:
                    # Raw unit is 천원 -> convert to 만원 (/ 10)
                    avg_manwon = round(float(np.mean(vals)) / 10.0, 1)
                    merged.setdefault((full_reg, yr), {"region": full_reg, "year": yr})[col_key] = avg_manwon

        years_list = sorted(year_col_indices.keys())
        metas.append(
            RawFileMeta(
                filename=os.path.basename(fpath),
                size_bytes=os.path.getsize(fpath),
                encoding=enc,
                row_count=len(rows),
                col_count=len(header),
                years=years_list,
                geo_unit="전국 및 17개 시도",
                role=f"{role_desc} (천원→만원 변환, 연평균)",
                notes="한국부동산원 월간 평균가격 자료 연평균 산출 (2016~2026.10).",
            )
        )

    return pd.DataFrame(list(merged.values())), metas


def _parse_mohw_medical_csv() -> tuple[pd.DataFrame, RawFileMeta | None]:
    """Parse 보건복지부_병원 및 의원 수_의료기관 종류별_시도별_20241231.csv (2015~2024)."""
    fpath = _find_file(["의료기관 종류별"])
    if not fpath:
        return pd.DataFrame(), None
    rows, enc = read_csv_auto_encoding(fpath)
    records = []
    years_seen: set[str] = set()
    for r in rows[1:]:
        if not r or len(r) < 6:
            continue
        yr = r[0].strip()
        short_reg = r[1].strip().split()[0]
        full_reg = SHORT_TO_FULL_SIDO.get(short_reg)
        if not full_reg or not yr.isdigit():
            continue
        years_seen.add(yr)
        gen_hosp = to_number(r[2]) or 0.0
        nurs_hosp = to_number(r[3]) or 0.0
        reg_hosp = to_number(r[4]) or 0.0
        clinic = to_number(r[5]) or 0.0
        dental = (to_number(r[9]) or 0.0) + (to_number(r[10]) or 0.0)
        oriental = (to_number(r[11]) or 0.0) + (to_number(r[12]) or 0.0)
        records.append(
            {
                "region": full_reg,
                "year": yr,
                "general_hospitals": gen_hosp,
                "nursing_hospitals": nurs_hosp,
                "regular_hospitals": reg_hosp,
                "mohw_clinics": clinic,
                "mohw_medical_core": gen_hosp + reg_hosp + clinic,
                "mohw_medical_all": gen_hosp + nurs_hosp + reg_hosp + clinic + dental + oriental,
            }
        )
    df = pd.DataFrame(records)
    meta = RawFileMeta(
        filename=os.path.basename(fpath),
        size_bytes=os.path.getsize(fpath),
        encoding=enc,
        row_count=len(rows),
        col_count=len(rows[0]) if rows else 0,
        years=sorted(years_seen),
        geo_unit="17개 시도",
        role="의료기관 종류별 현황 (종합병원, 일반병원, 의원, 치과, 한방)",
        notes="보건복지부 2015~2024년 시도별 의료기관 수.",
    )
    return df, meta


def scan_geo_files() -> list[dict[str, Any]]:
    if not os.path.isdir(GEO_DIR):
        return []
    results = []
    for gf in sorted(glob.glob(os.path.join(GEO_DIR, "*"))):
        if gf.lower().endswith((".geojson", ".json")):
            try:
                with open(gf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                results.append({"filename": os.path.basename(gf), "feature_count": len(data.get("features", [])), "path": gf})
            except Exception as exc:
                logger.warning("[SCAN] GeoJSON load failed %s: %s", gf, exc)
    return results


def build_data_sources_md(metas: list[RawFileMeta], geo_files: list[dict[str, Any]], panel_df: pd.DataFrame) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 로컬 공공데이터 명세 및 전처리 내역 (`data_sources.md`)",
        "",
        f"- 자동 생성 일시: {now_str}",
        f"- 원자료 경로: `data/raw/` (원본 보존, 총 {len(metas)}개 통계 파일 + 1개 참고 카탈로그)",
        f"- 공간정보 경로: `data/geo/` ({'GeoJSON ' + str(len(geo_files)) + '건 확보' if geo_files else 'GeoJSON 미제공 — 17개 시도 중심 좌표 마커로 대체 표시'})",
        "- 공통 분석 행정구역 단위: **전국 17개 시도**",
        "- 공통 완전 연도 교집합: **2024년 (7대 정주 분야 완비)** / **2019~2024년 (인구·이동·신혼부부 시계열)**",
        f"- 통합 패널 행 수: **{len(panel_df)}행 × {len(panel_df.columns)}열**",
        "",
        "## 1. 확보된 로컬 원자료 목록 (`data/raw/`)",
        "",
        "| No | 파일명 | 인코딩 | 행×열 | 기준연도 | 주요 역할 |",
        "|---:|---|---|---:|---|---|",
    ]
    for i, m in enumerate(metas, 1):
        yrs = f"{m.years[0]}~{m.years[-1]}" if len(m.years) > 1 else (m.years[0] if m.years else "-")
        lines.append(f"| {i} | `{m.filename}` | {m.encoding} | {m.row_count}×{m.col_count} | {yrs} | {m.role} |")

    lines.extend([
        "",
        "## 2. 데이터 분야별 활성화 현황",
        "",
        "| 분야 | 상태 | 활용 지표 |",
        "|---|---|---|",
        "| 청년 인구이동 | **활성화** | 전체 순이동률, 청년(19~34세) 성별 순이동, 20~34세 연령대별 전입·전출·순이동 (2017~2025) |",
        "| 주거·자산 여건 | **부분 활성화 (대체 지표)** | 신혼부부 주택 소유율, 3억/1.5억 이하 주택자산 비율 *(실거래가 미제공)* |",
        "| 경제·소득 여건 | **활성화** | 신혼부부 소득 평균·중앙값, 맞벌이 비율 |",
        "| 육아 환경 | **활성화** | 영유아 1,000명당 어린이집 수, 평균 출생아 수, 영유아 비중, 3인 이상 가구 비율 |",
        "| 교육 환경 | **활성화** | 초등학교·유치원 학급당/교원당 학생·원아 수, 인구 10만명당 공공도서관 수 |",
        "| 의료 환경 | **활성화** | 인구 천명당 의사 수, 아동 1만명당 소아청소년과 의원 수, 인구 1만명당 의원 수 |",
        "| 생활 환경 | **활성화** | 인구 천명당 도시공원 면적, 1인당 공공도서관 열람석 수 |",
        "| 안전 환경 | **활성화** | 인구 1만명당 교통사고 건수, 아동 1만명당 어린이 교통사고 건수 |",
        "| 출산·양육 지원정책 | **미제공** | 지자체별 출산지원금 원자료 미포함으로 UI에서 '데이터 미제공' 안내 |",
    ])
    return "\n".join(lines) + "\n"


def process_all_data(force: bool = False) -> dict[str, Any]:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    logger.info("[SCAN] Scanning local directories: %s and %s", RAW_DIR, GEO_DIR)

    metas: list[RawFileMeta] = []

    f_mig = _find_file(["이동자수", "시군구_성_연령_5세"])
    f_pop = _find_file(["주민등록인구"])
    f_nw_sum = _find_file(["신혼부부_총괄"])
    f_nw_inc = _find_file(["소득 및 근로·사업소득 현황"])
    f_nw_ast = _find_file(["주택자산 가액별"])
    f_nw_myr = _find_file(["혼인연차별"])
    f_nw_hhs = _find_file(["가구원수별"])
    f_inc_ch = _find_file(["출산자녀 현황"])
    f_ym2034 = _find_file(["kosis_연령별_20_34세"])
    f_ym1934 = _find_file(["kosis_청년층_19_34세"])

    df_mig, m_mig = _parse_migration(f_mig) if f_mig else (pd.DataFrame(), None)
    df_pop, m_pop = _parse_population(f_pop) if f_pop else (pd.DataFrame(), None)
    df_nw_sum, m_nw_sum = _parse_newlywed_summary(f_nw_sum) if f_nw_sum else (pd.DataFrame(), None)
    df_nw_inc_sido, df_nw_inc_all, m_nw_inc = _parse_newlywed_income(f_nw_inc) if f_nw_inc else (pd.DataFrame(), pd.DataFrame(), None)
    df_nw_ast_sido, df_nw_ast_all, m_nw_ast = _parse_newlywed_housing_asset(f_nw_ast) if f_nw_ast else (pd.DataFrame(), pd.DataFrame(), None)
    df_nw_myr_sido, m_nw_myr = _parse_newlywed_marriage_years(f_nw_myr) if f_nw_myr else (pd.DataFrame(), None)
    df_nw_hhs_sido, m_nw_hhs = _parse_newlywed_household_size(f_nw_hhs) if f_nw_hhs else (pd.DataFrame(), None)
    df_inc_ch, m_inc_ch = _parse_income_children_national(f_inc_ch) if f_inc_ch else (pd.DataFrame(), None)
    df_ym2034, m_ym2034 = _parse_youth_migration_20_34(f_ym2034) if f_ym2034 else (pd.DataFrame(), None)
    df_ym1934, m_ym1934 = _parse_youth_migration_19_34(f_ym1934) if f_ym1934 else (pd.DataFrame(), None)
    df_infra_2024, infra_metas = _parse_kosis_2024_infra()
    df_housing_prices, housing_metas = _parse_housing_price_csvs()
    df_mohw_med, m_mohw_med = _parse_mohw_medical_csv()

    for m in [m_mig, m_pop, m_nw_sum, m_nw_inc, m_nw_ast, m_nw_myr, m_nw_hhs, m_inc_ch, m_ym2034, m_ym1934, m_mohw_med] + infra_metas + housing_metas:
        if m is not None:
            metas.append(m)

    sido_set = set(STANDARD_SIDO_LIST)
    mig_sido = df_mig[(df_mig["region"].isin(sido_set)) & (df_mig["is_annual"])].drop(columns=["is_annual"], errors="ignore")
    pop_sido = df_pop[(df_pop["region"].isin(sido_set)) & (df_pop["is_annual"])].drop(columns=["is_annual"], errors="ignore")
    nw_sum_sido = df_nw_sum[df_nw_sum["region"].isin(sido_set)].copy()

    # Youth 19-34 net migration (gender == '계')
    ym1934_tot = df_ym1934[(df_ym1934["region"].isin(sido_set)) & (df_ym1934["gender"] == "계")][["region", "year", "youth_19_34_net_migration"]] if not df_ym1934.empty else pd.DataFrame()

    panel = pop_sido.merge(mig_sido, on=["region", "year"], how="outer")
    if not ym1934_tot.empty:
        panel = panel.merge(ym1934_tot, on=["region", "year"], how="left")
    panel = panel.merge(nw_sum_sido, on=["region", "year"], how="outer")
    panel = panel.merge(df_nw_inc_sido, on=["region", "year"], how="outer")
    panel = panel.merge(df_nw_ast_sido, on=["region", "year"], how="outer")
    panel = panel.merge(df_nw_myr_sido, on=["region", "year"], how="outer")
    panel = panel.merge(df_nw_hhs_sido, on=["region", "year"], how="outer")
    panel = panel.merge(df_infra_2024, on=["region", "year"], how="outer")
    if not df_housing_prices.empty:
        panel = panel.merge(df_housing_prices, on=["region", "year"], how="outer")
    if not df_mohw_med.empty:
        panel = panel.merge(df_mohw_med, on=["region", "year"], how="outer")

    if not panel.empty:
        tot_pop = panel["total_pop"].replace(0, np.nan)
        inf_pop = panel["infant_pop"].replace(0, np.nan)
        ch012_pop = panel["child_0_12_pop"].replace(0, np.nan)
        y1934_pop = panel["youth_19_34_pop"].replace(0, np.nan)

        panel["net_migration_rate_pct"] = (panel["net_migration"] / tot_pop * 100).round(3)
        panel["inter_sido_net_rate_pct"] = (panel["inter_sido_net"] / tot_pop * 100).round(3)
        panel["youth_19_34_net_rate_pct"] = (panel["youth_19_34_net_migration"] / y1934_pop * 100).round(3)

        # Per-capita infrastructure ratios (2024)
        panel["daycare_per_1000_infants"] = (panel["daycare_count"] / inf_pop * 1000).round(2)
        panel["libraries_per_100k"] = (panel["library_count"] / tot_pop * 100000).round(2)
        panel["pediatrics_per_10k_children"] = (panel["pediatrics_clinics"] / ch012_pop * 10000).round(2)
        panel["clinics_per_10k"] = (panel["total_clinics"] / tot_pop * 10000).round(2)
        panel["general_hospitals_per_100k"] = (panel["general_hospitals"] / tot_pop * 100000).round(2)
        panel["total_medical_per_10k"] = (panel["mohw_medical_core"] / tot_pop * 10000).round(2)
        panel["traffic_accidents_per_10k"] = (panel["traffic_accidents"] / tot_pop * 10000).round(2)
        panel["child_traffic_accidents_per_10k"] = (panel["child_traffic_accidents"] / ch012_pop * 10000).round(2)

        panel = panel.sort_values(["region", "year"]).reset_index(drop=True)
        panel["short_name"] = panel["region"].map(SIDO_SHORT_NAMES)
        panel["lat"] = panel["region"].map(lambda r: SIDO_CENTROIDS.get(r, (None, None))[0])
        panel["lon"] = panel["region"].map(lambda r: SIDO_CENTROIDS.get(r, (None, None))[1])

    logger.info("[MERGE] Merged 17-sido panel shape: %s", panel.shape)

    panel.to_csv(os.path.join(PROCESSED_DIR, "sido_panel.csv"), index=False, encoding="utf-8-sig")
    df_ym2034.to_csv(os.path.join(PROCESSED_DIR, "youth_migration_20_34.csv"), index=False, encoding="utf-8-sig")
    df_ym1934.to_csv(os.path.join(PROCESSED_DIR, "youth_migration_19_34.csv"), index=False, encoding="utf-8-sig")
    df_inc_ch.to_csv(os.path.join(PROCESSED_DIR, "national_income_children.csv"), index=False, encoding="utf-8-sig")

    geo_files = scan_geo_files()
    if not IS_VERCEL:
        try:
            with open(DATA_SOURCES_PATH, "w", encoding="utf-8") as f:
                f.write(build_data_sources_md(metas, geo_files, panel))
        except OSError as exc:
            logger.warning("[DATA] Skipping data_sources.md write on read-only FS: %s", exc)

    metadata = {
        "generated_at": datetime.now().isoformat(),
        "geo_unit": "전국 17개 시도",
        "common_years": sorted(list(set(panel.dropna(subset=["income_median_manwon", "net_migration", "total_pop"])["year"].unique()))),
        "all_panel_years": sorted(panel["year"].dropna().unique().tolist()),
        "latest_common_year": "2024",
        "regions": STANDARD_SIDO_LIST,
        "geo_files": geo_files,
        "has_geojson": len(geo_files) > 0,
        "raw_files": [asdict(m) for m in metas],
        "domain_availability": {
            "housing": {"available": True, "label": "주거·자산 여건", "note": "주택종합·아파트·연립·단독 평균 매매/전세/월세 가격, 주택 소유율, 주택자산 가액 분포"},
            "economy": {"available": True, "label": "경제·소득 여건", "note": "신혼부부 소득 평균·중앙값, 맞벌이 비율"},
            "childcare": {"available": True, "label": "육아·보육 환경", "note": "영유아 1,000명당 어린이집 수, 평균 출생아 수, 영유아 비중, 3인 이상 가구 비율"},
            "education": {"available": True, "label": "교육 환경", "note": "초등학교·유치원 학급당/교원당 학생수, 인구 10만명당 공공도서관 수"},
            "medical": {"available": True, "label": "의료 환경", "note": "인구 천명당 의사 수, 아동 1만명당 소아청소년과 의원 수, 인구 1만명당 의원 수"},
            "living": {"available": True, "label": "생활 환경", "note": "인구 천명당 도시공원 면적, 1인당 도서관 열람석 수"},
            "safety": {"available": True, "label": "안전 환경", "note": "인구 1만명당 교통사고 건수, 아동 1만명당 어린이 교통사고 건수"},
            "support_policy": {"available": False, "label": "출산·양육 지원정책", "note": "지자체별 출산지원금 원자료 미제공"},
        },
    }
    with open(os.path.join(PROCESSED_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return {
        "panel": panel,
        "youth_20_34": df_ym2034,
        "youth_19_34": df_ym1934,
        "national_income_children": df_inc_ch,
        "metadata": metadata,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = process_all_data(force=True)
    print("Processed panel:", res["panel"].shape)
    print("2024 infra sample:")
    print(res["panel"][res["panel"]["year"] == "2024"][["region", "daycare_per_1000_infants", "elementary_students_per_class", "pediatrics_per_10k_children", "park_area_per_1000", "child_traffic_accidents_per_10k"]].head(5).to_string())
