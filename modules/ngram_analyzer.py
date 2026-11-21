"""
연어 및 N-gram 분석 모듈 (modules/ngram_analyzer.py)

기능:
1. 단어 단위 N-gram (2-gram, 3-gram, 4-gram) 추출 및 빈도/비율 집계
2. 음절(Character) 단위 슬라이딩 윈도우 N-gram (2-gram, 3-gram, 4-gram) 추출
3. 최소 빈도수 필터링 및 순위/비율 데이터프레임 생성
4. N-gram 상위 연어 시각화 Matplotlib 바 차트 생성 (한글 폰트 적용)
"""

import re
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt

from modules.font_manager import get_font_properties


def extract_word_ngrams(
    doc_tokens: List[List[str]],
    n: int = 2,
    min_freq: int = 2,
) -> pd.DataFrame:
    """
    문서별 명사 토큰 시퀀스에서 단어 단위 N-gram을 추출하고 빈도를 집계합니다.

    Args:
        doc_tokens: 문서별 형태소 토큰 목록
        n: N-gram 크기 (2: 바이그램, 3: 트라이그램, 4: 포그램)
        min_freq: 최소 출현 빈도수

    Returns:
        pd.DataFrame: ['순위', 'N-gram (연어)', '단어수', '출현빈도', '비율(%)']
    """
    counter = Counter()

    for tokens in doc_tokens:
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            ngram_tuple = tokens[i : i + n]
            # 모든 원소가 동일한 중복 단어 반복(예: '교육 교육') 제외
            if len(set(ngram_tuple)) == 1 and n > 1:
                continue
            ngram_str = " ".join(ngram_tuple)
            counter[ngram_str] += 1

    filtered = [(w, c) for w, c in counter.most_common() if c >= min_freq]
    total_count = sum(c for _, c in filtered)

    rows = []
    for rank, (ngram, count) in enumerate(filtered, start=1):
        ratio = round((count / total_count) * 100, 2) if total_count > 0 else 0.0
        rows.append({
            "순위": rank,
            "N-gram (연어)": ngram,
            "단어수": n,
            "출현빈도": count,
            "비율(%)": ratio,
        })

    cols = ["순위", "N-gram (연어)", "단어수", "출현빈도", "비율(%)"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def extract_char_sliding_ngrams(
    raw_texts: List[str],
    n: int = 3,
    min_freq: int = 3,
) -> pd.DataFrame:
    """
    원문 텍스트들에서 공백/특수문자를 제거한 뒤 음절(문자) 단위 슬라이딩 윈도우 N-gram을 추출합니다.

    Args:
        raw_texts: 원문 문장 목록
        n: 음절 윈도우 크기 (2: 2음절, 3: 3음절, 4: 4음절)
        min_freq: 최소 출현 빈도수

    Returns:
        pd.DataFrame: ['순위', '음절 N-gram', '음절길이', '출현빈도', '비율(%)']
    """
    counter = Counter()

    for text in raw_texts:
        # 한글, 영문, 숫자 외 공백 및 특수기호 제거
        clean_text = re.sub(r"[^\w가-힣]", "", str(text))
        if len(clean_text) < n:
            continue
        for i in range(len(clean_text) - n + 1):
            char_ngram = clean_text[i : i + n]
            counter[char_ngram] += 1

    filtered = [(w, c) for w, c in counter.most_common() if c >= min_freq]
    total_count = sum(c for _, c in filtered)

    rows = []
    for rank, (ngram, count) in enumerate(filtered, start=1):
        ratio = round((count / total_count) * 100, 2) if total_count > 0 else 0.0
        rows.append({
            "순위": rank,
            "음절 N-gram": ngram,
            "음절길이": n,
            "출현빈도": count,
            "비율(%)": ratio,
        })

    cols = ["순위", "음절 N-gram", "음절길이", "출현빈도", "비율(%)"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def plot_top_ngrams(
    df: pd.DataFrame,
    ngram_col: str,
    count_col: str = "출현빈도",
    top_n: int = 15,
    title: str = "상위 N-gram 연어 출현 빈도",
    color: str = "#10B981",
) -> plt.Figure:
    """
    N-gram 데이터프레임을 기반으로 상위 연어 가로 바 차트를 생성합니다.
    """
    font_prop = get_font_properties()

    if df.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "조건을 만족하는 N-gram이 없습니다.", ha="center", va="center", fontproperties=font_prop, fontsize=12)
        ax.axis("off")
        return fig

    sub_df = df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=130)
    bars = ax.barh(sub_df[ngram_col], sub_df[count_col], color=color, edgecolor="#047857", height=0.62)

    ax.set_title(title, fontproperties=font_prop, fontsize=13, weight="bold", pad=12)
    ax.set_xlabel("출현 빈도수", fontproperties=font_prop, fontsize=11)
    ax.set_ylabel("N-gram", fontproperties=font_prop, fontsize=11)

    for label in ax.get_yticklabels():
        label.set_fontproperties(font_prop)
        label.set_fontsize(10)
    for label in ax.get_xticklabels():
        label.set_fontproperties(font_prop)
        label.set_fontsize(9)

    max_val = max(sub_df[count_col]) if not sub_df.empty else 1
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + (max_val * 0.015),
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)}",
            va="center",
            ha="left",
            fontproperties=font_prop,
            fontsize=9,
            color="#1F2937",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()

    return fig
