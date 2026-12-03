"""Generate Week 14 Excel analysis workbook with real Excel formulas and charts."""

import os
import sys

import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font, PatternFill, Alignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from analysis import compute_correlation


def main():
    os.makedirs("submission", exist_ok=True)
    df = pd.read_csv("data/processed/sido_panel.csv")
    d24 = df[df["year"] == 2024].sort_values("net_migration_rate_pct", ascending=False).reset_index(drop=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "2024_시도별_정주분석"

    headers = [
        "시도",
        "총인구(명)",
        "청년인구(19~39세)",
        "영유아인구(0~5세)",
        "순이동(명)",
        "순이동률(%)",
        "신혼부부수(쌍)",
        "소득중앙값(만원)",
        "주택소유율(%)",
        "3억이하자산비율(%)",
        "평균출생아수(명)",
        "순이동률_정규화(0-100)",
        "소득중앙값_정규화(0-100)",
        "주택소유율_정규화(0-100)",
        "출생아수_정규화(0-100)",
        "균형종합점수(가중평균)",
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for idx, r in d24.iterrows():
        row_num = idx + 2
        ws.append(
            [
                r["region"],
                int(r["total_pop"]),
                int(r["youth_pop"]),
                int(r["infant_pop"]),
                int(r["net_migration"]),
                f"=E{row_num}/B{row_num}*100",
                int(r["newlywed_couples"]),
                float(r["income_median_manwon"]),
                float(r["homeownership_rate_pct"]),
                float(r["asset_share_under_300m_pct"]),
                float(r["avg_children"]),
                f"=(F{row_num}-MIN($F$2:$F$18))/(MAX($F$2:$F$18)-MIN($F$2:$F$18))*100",
                f"=(H{row_num}-MIN($H$2:$H$18))/(MAX($H$2:$H$18)-MIN($H$2:$H$18))*100",
                f"=(I{row_num}-MIN($I$2:$I$18))/(MAX($I$2:$I$18)-MIN($I$2:$I$18))*100",
                f"=(K{row_num}-MIN($K$2:$K$18))/(MAX($K$2:$K$18)-MIN($K$2:$K$18))*100",
                f"=L{row_num}*0.25+M{row_num}*0.25+N{row_num}*0.25+O{row_num}*0.25",
            ]
        )

    # Summary row (Row 19)
    ws.append(
        [
            "합계/평균",
            "=SUM(B2:B18)",
            "=SUM(C2:C18)",
            "=SUM(D2:D18)",
            "=SUM(E2:E18)",
            "=AVERAGE(F2:F18)",
            "=SUM(G2:G18)",
            "=AVERAGE(H2:H18)",
            "=AVERAGE(I2:I18)",
            "=AVERAGE(J2:J18)",
            "=AVERAGE(K2:K18)",
            "=AVERAGE(L2:L18)",
            "=AVERAGE(M2:M18)",
            "=AVERAGE(N2:N18)",
            "=AVERAGE(O2:O18)",
            "=AVERAGE(P2:P18)",
        ]
    )
    for cell in ws[19]:
        cell.font = Font(bold=True)

    # Add BarChart for Balanced Score
    chart = BarChart()
    chart.type = "col"
    chart.title = "2024년 17개 시도 균형 종합 적합도 점수 (0~100점)"
    chart.y_axis.title = "점수"
    data_ref = Reference(ws, min_col=16, min_row=1, max_row=18)
    cats_ref = Reference(ws, min_col=1, min_row=2, max_row=18)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.width = 22
    chart.height = 11
    ws.add_chart(chart, "B22")

    # Sheet 2: Correlation Summary
    ws2 = wb.create_sheet("상관관계_검정")
    ws2.append(["X 지표", "Y 지표", "표본수(n)", "Pearson r", "Pearson p-value", "Spearman rho", "Spearman p-value", "해석 주의"])
    for cell in ws2[1]:
        cell.fill = header_fill
        cell.font = header_font

    pairs = [
        ("income_median_manwon", "net_migration_rate_pct", "소득 중앙값 vs 전체 순이동률"),
        ("homeownership_rate_pct", "avg_children", "주택 소유율 vs 평균 출생아 수"),
        ("asset_share_under_300m_pct", "homeownership_rate_pct", "3억이하 자산비율 vs 주택소유율"),
        ("daycare_per_1000_infants", "avg_children", "영유아 천명당 어린이집 vs 출생아수"),
        ("pediatrics_per_10k_children", "youth_19_34_net_rate_pct", "아동 만명당 소아과 vs 청년 순이동률"),
        ("elementary_students_per_class", "avg_children", "초등 학급당 학생수 vs 출생아수"),
    ]
    for x, y, label in pairs:
        c = compute_correlation(df, x, y, "2024")
        ws2.append([x, y, c["n"], round(c["pearson_r"], 4), round(c["pearson_p"], 4), round(c["spearman_rho"], 4), round(c["spearman_p"], 4), "인과관계 단정 금지"])
        print(f"CORR {label}: r={c['pearson_r']:.3f} (p={c['pearson_p']:.4f}), rho={c['spearman_rho']:.3f} (p={c['spearman_p']:.4f})")

    out_path = os.path.join("submission", "week14_analysis.xlsx")
    wb.save(out_path)
    print("Saved:", out_path)
    print("\n2024 TOP 5 NET MIGRATION RATE:")
    print(d24[["region", "net_migration", "net_migration_rate_pct", "income_median_manwon", "homeownership_rate_pct", "asset_share_under_300m_pct", "avg_children"]].head(5).to_string(index=False))
    print("\n2024 BOTTOM 5 NET MIGRATION RATE:")
    print(d24[["region", "net_migration", "net_migration_rate_pct", "income_median_manwon", "homeownership_rate_pct", "avg_children"]].tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
