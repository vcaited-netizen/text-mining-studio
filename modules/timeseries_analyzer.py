"""
시계열(연도별) 문서 및 핵심 키워드 트렌드 분석 모듈 (modules/timeseries_analyzer.py)
"""

import re
from collections import Counter
from typing import List, Dict, Tuple, Optional, Any
import pandas as pd
import matplotlib.pyplot as plt

from modules.font_manager import get_font_properties


def detect_year_column(df: pd.DataFrame) -> Optional[str]:
    """데이터프레임에서 연도 또는 날짜 컬럼을 자동으로 탐지합니다."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    hints = ["발행년", "발행연도", "연도", "년도", "year", "pub_year", "date", "날짜", "작성일", "시기"]
    for col in df.columns:
        col_low = str(col).lower()
        if any(h in col_low for h in hints):
            return col
    return None


def _extract_year(val: Any) -> Optional[int]:
    """다양한 날짜/연도 표기에서 4자리 연도(1900~2099)를 추출합니다."""
    if pd.isna(val):
        return None
    s = str(val).strip()
    m = re.search(r'(19\d{2}|20\d{2})', s)
    if m:
        return int(m.group(1))
    return None


def run_yearly_trend_analysis(
    df: pd.DataFrame,
    year_col: str,
    text_col: Optional[str],
    doc_tokens: List[List[str]],
    aligned_raw_docs: List[str],
    top_keywords: List[str],
    top_n_kw: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, plt.Figure, plt.Figure]:
    """
    연도별 문서 수 추이와 상위 핵심 키워드(top_n_kw개)의 연도별 출현 빈도 추이를 계산하고
    2종의 고해상도 Matplotlib 차트를 반환합니다.
    """
    font_prop = get_font_properties()

    # 원문 텍스트 매핑으로 연도 정보 결합
    target_text_col = text_col if (text_col and text_col in df.columns) else df.columns[0]
    text_to_years: Dict[str, List[int]] = {}
    for _, row in df.iterrows():
        t_val = str(row[target_text_col]).strip() if pd.notna(row[target_text_col]) else ""
        y_val = _extract_year(row[year_col])
        if t_val and y_val is not None:
            text_to_years.setdefault(t_val, []).append(y_val)

    doc_years: List[Optional[int]] = []
    used_indices: Dict[str, int] = {}
    for raw_doc in aligned_raw_docs:
        y_list = text_to_years.get(raw_doc.strip(), [])
        idx = used_indices.get(raw_doc.strip(), 0)
        if idx < len(y_list):
            doc_years.append(y_list[idx])
            used_indices[raw_doc.strip()] = idx + 1
        else:
            doc_years.append(None)

    valid_pairs = [(y, toks) for y, toks in zip(doc_years, doc_tokens) if y is not None]
    if not valid_pairs:
        empty_df = pd.DataFrame()
        fig_e, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, "유효한 연도(1900~2099) 데이터를 추출할 수 없습니다.", ha="center", va="center", fontproperties=font_prop)
        ax.axis("off")
        return empty_df, empty_df, fig_e, fig_e

    # 1. 연도별 문서 수 집계
    year_doc_counts = Counter(y for y, _ in valid_pairs)
    sorted_years = sorted(year_doc_counts.keys())
    doc_trend_df = pd.DataFrame([
        {"연도": y, "문서 수": year_doc_counts[y]}
        for y in sorted_years
    ])

    fig_doc, ax1 = plt.subplots(figsize=(8.5, 4.0), dpi=140)
    ax1.bar([str(y) for y in sorted_years], [year_doc_counts[y] for y in sorted_years], color="#3B82F6", alpha=0.85, width=0.55)
    ax1.plot([str(y) for y in sorted_years], [year_doc_counts[y] for y in sorted_years], color="#1E3A8A", marker="o", linewidth=2)
    for i, y in enumerate(sorted_years):
        c = year_doc_counts[y]
        ax1.text(i, c + max(year_doc_counts.values()) * 0.03, f"{c}", ha="center", fontproperties=font_prop, fontsize=9, weight="bold")
    ax1.set_title("연도별 분석 문서 수 추이", fontproperties=font_prop, fontsize=13, weight="bold", pad=12)
    ax1.set_xlabel("연도", fontproperties=font_prop, fontsize=10)
    ax1.set_ylabel("문서 수", fontproperties=font_prop, fontsize=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    fig_doc.tight_layout()

    # 2. 상위 키워드 연도별 출현 빈도 추이
    focus_kws = top_keywords[:top_n_kw]
    kw_year_rows = []
    for y in sorted_years:
        docs_in_y = [toks for yr, toks in valid_pairs if yr == y]
        c_in_y = Counter(t for toks in docs_in_y for t in toks)
        row_d = {"연도": y}
        for kw in focus_kws:
            row_d[kw] = c_in_y.get(kw, 0)
        kw_year_rows.append(row_d)

    kw_trend_df = pd.DataFrame(kw_year_rows)

    fig_kw, ax2 = plt.subplots(figsize=(9.5, 4.4), dpi=140)
    palette = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED"]
    for idx, kw in enumerate(focus_kws):
        ax2.plot(
            [str(y) for y in sorted_years],
            kw_trend_df[kw].tolist(),
            marker="o",
            linewidth=2.2,
            color=palette[idx % len(palette)],
            label=kw,
        )
    ax2.set_title(f"상위 핵심 키워드 {len(focus_kws)}종 연도별 출현 추이", fontproperties=font_prop, fontsize=13, weight="bold", pad=12)
    ax2.set_xlabel("연도", fontproperties=font_prop, fontsize=10)
    ax2.set_ylabel("출현 빈도수", fontproperties=font_prop, fontsize=10)
    ax2.legend(prop=font_prop, frameon=True, loc="best")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    fig_kw.tight_layout()

    return doc_trend_df, kw_trend_df, fig_doc, fig_kw
