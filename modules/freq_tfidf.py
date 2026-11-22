"""
단어 빈도, TF-IDF 및 워드클라우드 모듈 (modules/freq_tfidf.py)

기능:
1. 단순 출현 빈도(TF) 산출 및 순위 계산
2. 수식 기반 TF-IDF 계산:
   - scikit-learn 설치 시: TfidfVectorizer 활용
   - scikit-learn 미설치 시: 순수 Python/Numpy 기반 자체 수식 엔진으로 자동 Fallback (무중단 보장)
   - Sublinear TF: 1 + log(tf) (tf > 0)
   - Smooth IDF: log((1 + N) / (1 + df)) + 1
3. st.data_editor 연동을 위한 대화형 도메인 보정 기능
4. 2종 워드클라우드 생성 (출현 빈도 기반 vs 도메인 보정 TF-IDF 가중치 기반)
"""

import math
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# scikit-learn 선택적 임포트 (미설치 시 순수 파이썬 내장 수식으로 Fallback)
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    _SKLEARN_AVAILABLE = True
except ImportError:
    TfidfVectorizer = None
    _SKLEARN_AVAILABLE = False

# wordcloud 선택적 임포트
try:
    from wordcloud import WordCloud
    _WORDCLOUD_AVAILABLE = True
except ImportError:
    WordCloud = None
    _WORDCLOUD_AVAILABLE = False

from modules.font_manager import get_font_path, get_font_properties


def _compute_tfidf_fallback(
    doc_tokens: List[List[str]],
    min_df: int = 1,
    sublinear_tf: bool = True,
    smooth_idf: bool = True,
    excluded_keywords: Optional[List[str]] = None,
    domain_weights: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    scikit-learn 미설치 환경에서도 동일하게 작동하는 순수 Python/Numpy 기반 TF-IDF 수식 엔진입니다.
    """
    excluded_set = set(excluded_keywords or [])
    domain_weights = domain_weights or {}

    filtered_docs = []
    for tokens in doc_tokens:
        f_tokens = [t for t in tokens if t not in excluded_set]
        if f_tokens:
            filtered_docs.append(f_tokens)

    N = len(filtered_docs)
    if N == 0:
        cols = ["순위", "키워드", "TF-IDF(평균)", "도메인 가중치", "보정 TF-IDF", "TF-IDF(최대)", "문서출현수(DF)"]
        return pd.DataFrame(columns=cols), {}

    # 단어별 문서 빈도(DF) 및 코퍼스 내 단어 집합 구축
    df_counts = Counter()
    for doc in filtered_docs:
        unique_in_doc = set(doc)
        for w in unique_in_doc:
            df_counts[w] += 1

    # min_df 필터링
    valid_words = sorted([w for w, cnt in df_counts.items() if cnt >= min_df])
    if not valid_words:
        cols = ["순위", "키워드", "TF-IDF(평균)", "도메인 가중치", "보정 TF-IDF", "TF-IDF(최대)", "문서출현수(DF)"]
        return pd.DataFrame(columns=cols), {}

    # Smooth IDF 계산: log((1 + N) / (1 + df)) + 1
    idf_dict = {}
    for w in valid_words:
        df_val = df_counts[w]
        idf_dict[w] = (math.log((1 + N) / (1 + df_val)) + 1.0) if smooth_idf else (math.log(N / df_val) + 1.0)

    # 각 문서별 TF-IDF 벡터 계산 및 L2 정규화
    doc_tfidf_vectors = []
    for doc in filtered_docs:
        tf_counter = Counter(doc)
        vec = {}
        sum_sq = 0.0
        for w in valid_words:
            raw_tf = tf_counter[w]
            if raw_tf > 0:
                tf_val = (1.0 + math.log(raw_tf)) if sublinear_tf else float(raw_tf)
                tfidf_raw = tf_val * idf_dict[w]
                vec[w] = tfidf_raw
                sum_sq += tfidf_raw ** 2
            else:
                vec[w] = 0.0

        # L2 정규화
        norm = math.sqrt(sum_sq)
        if norm > 0:
            for w in valid_words:
                vec[w] = vec[w] / norm
        doc_tfidf_vectors.append(vec)

    # 단어별 평균 TF-IDF, 최대 TF-IDF 집계
    rows = []
    adjusted_dict = {}

    for w in valid_words:
        scores = [doc_vec[w] for doc_vec in doc_tfidf_vectors]
        mean_val = round(float(np.mean(scores)), 4)
        max_val = round(float(np.max(scores)), 4)
        df_cnt = int(df_counts[w])
        w_domain = float(domain_weights.get(w, 1.0))
        adj_score = round(mean_val * w_domain, 4)

        rows.append({
            "키워드": w,
            "TF-IDF(평균)": mean_val,
            "도메인 가중치": w_domain,
            "보정 TF-IDF": adj_score,
            "TF-IDF(최대)": max_val,
            "문서출현수(DF)": df_cnt,
        })
        adjusted_dict[w] = max(0.0, adj_score)

    df_result = pd.DataFrame(rows).sort_values(by="보정 TF-IDF", ascending=False).reset_index(drop=True)
    df_result.insert(0, "순위", range(1, len(df_result) + 1))

    return df_result, adjusted_dict


def compute_tfidf(
    doc_tokens: List[List[str]],
    min_df: int = 1,
    sublinear_tf: bool = True,
    smooth_idf: bool = True,
    excluded_keywords: Optional[List[str]] = None,
    domain_weights: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    수식 기반 TF-IDF를 계산하고 도메인 가중치를 적용한 데이터프레임과 점수 딕셔너리를 반환합니다.
    scikit-learn이 없을 경우 순수 파이썬 자체 수식 엔진으로 자동 전환되어 정상 구동됩니다.
    """
    if not _SKLEARN_AVAILABLE:
        return _compute_tfidf_fallback(
            doc_tokens,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
            smooth_idf=smooth_idf,
            excluded_keywords=excluded_keywords,
            domain_weights=domain_weights,
        )

    excluded_set = set(excluded_keywords or [])
    domain_weights = domain_weights or {}

    corpus = []
    for tokens in doc_tokens:
        filtered = [t for t in tokens if t not in excluded_set]
        if filtered:
            corpus.append(" ".join(filtered))

    if not corpus:
        cols = ["순위", "키워드", "TF-IDF(평균)", "도메인 가중치", "보정 TF-IDF", "TF-IDF(최대)", "문서출현수(DF)"]
        return pd.DataFrame(columns=cols), {}

    vectorizer = TfidfVectorizer(
        tokenizer=lambda x: x.split(),
        preprocessor=lambda x: x,
        token_pattern=None,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        smooth_idf=smooth_idf,
    )

    tfidf_matrix = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    max_scores = np.asarray(tfidf_matrix.max(axis=0).toarray()).ravel()
    df_counts = np.asarray((tfidf_matrix > 0).sum(axis=0)).ravel()

    rows = []
    adjusted_dict = {}

    for word, mean_val, max_val, df_cnt in zip(feature_names, mean_scores, max_scores, df_counts):
        mean_round = round(float(mean_val), 4)
        max_round = round(float(max_val), 4)
        w_domain = float(domain_weights.get(word, 1.0))
        adj_score = round(mean_round * w_domain, 4)

        rows.append({
            "키워드": word,
            "TF-IDF(평균)": mean_round,
            "도메인 가중치": w_domain,
            "보정 TF-IDF": adj_score,
            "TF-IDF(최대)": max_round,
            "문서출현수(DF)": int(df_cnt),
        })
        adjusted_dict[word] = max(0.0, adj_score)

    df_result = pd.DataFrame(rows).sort_values(by="보정 TF-IDF", ascending=False).reset_index(drop=True)
    df_result.insert(0, "순위", range(1, len(df_result) + 1))

    return df_result, adjusted_dict


def apply_domain_adjustments(
    tfidf_df: pd.DataFrame,
    edited_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    st.data_editor에서 사용자가 수정한 도메인 가중치 열을 반영하여
    보정 TF-IDF를 재계산하고 순위를 갱신합니다.
    """
    df = edited_df.copy()

    df["도메인 가중치"] = pd.to_numeric(df["도메인 가중치"], errors="coerce").fillna(1.0)
    df["보정 TF-IDF"] = (df["TF-IDF(평균)"] * df["도메인 가중치"]).round(4)

    df = df.sort_values(by="보정 TF-IDF", ascending=False).reset_index(drop=True)
    df["순위"] = range(1, len(df) + 1)

    adjusted_dict = {}
    for _, row in df.iterrows():
        adjusted_dict[str(row["키워드"])] = max(0.0, float(row["보정 TF-IDF"]))

    return df, adjusted_dict


# 흰색 배경(#FFFFFF)에서 완벽한 가독성과 단어별 구별도를 보장하는 고대비 비비드 컬러 팔레트
FREQ_VIVID_PALETTE = [
    "#1E3A8A",  # 딥 네이비
    "#B91C1C",  # 선명한 크림슨 레드
    "#047857",  # 딥 에메랄드 그린
    "#C2410C",  # 짙은 번트 오렌지
    "#4338CA",  # 로열 인디고
    "#0F766E",  # 딥 틸(청록)
    "#6D28D9",  # 비비드 퍼플
    "#BE185D",  # 딥 마젠타 로즈
    "#15803D",  # 리치 포레스트 그린
    "#0369A1",  # 딥 코발트 사이언
    "#9A3412",  # 러스틱 테라코타
    "#1E293B",  # 다크 슬레이트
]

TFIDF_JEWEL_PALETTE = [
    "#581C87",  # 딥 로열 바이올렛
    "#1D4ED8",  # 선명한 코발트 블루
    "#92400E",  # 딥 앰버 다크
    "#0E7490",  # 다크 틸 / 오션
    "#9F1239",  # 딥 루비 와인
    "#065F46",  # 딥 제이드 에메랄드
    "#4C1D95",  # 딥 인디고 퍼플
    "#B45309",  # 웜 번트 앰버
    "#155E75",  # 딥 사이언 블루
    "#831843",  # 딥 크림슨 베리
    "#166534",  # 다크 에버그린
    "#0F172A",  # 딥 미드나잇 챠콜
]


def _get_vivid_color_func(palette: List[str]):
    """
    단어별로 고대비 팔레트에서 결정론적(해시 기반)으로 선명하고 짙은 색상을 배정하여
    흰 배경에서도 단어가 흐려지거나 묻히지 않고 눈에 확 띄도록 하는 색상 함수를 생성합니다.
    """
    def color_func(word, font_size=None, position=None, orientation=None, random_state=None, **kwargs):
        hash_val = sum(ord(c) for c in str(word))
        return palette[hash_val % len(palette)]
    return color_func


def generate_wordcloud_figure(
    word_weights: Dict[str, float],
    title: str = "워드클라우드",
    colormap: Optional[str] = None,
    color_func: Optional[Any] = None,
    width: int = 850,
    height: int = 480,
    background_color: str = "white",
    max_words: int = 100,
    min_font_size: int = 12,
) -> plt.Figure:
    """
    단어 가중치 딕셔너리를 기반으로 한글 워드클라우드 Matplotlib Figure를 생성합니다.
    기본적으로 흰 배경에서 가독성이 극대화된 고대비 비비드 컬러 함수를 적용하여
    어떤 단어도 흐리거나 묻히지 않고 또렷하게 렌더링합니다.
    WordCloud 패키지가 없을 경우 깔끔한 고대비 가로 바 차트로 대체 렌더링합니다.
    """
    font_path = get_font_path()
    font_prop = get_font_properties()

    valid_weights = {k: v for k, v in word_weights.items() if v > 0}

    if not valid_weights:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "표시할 가중 키워드가 없습니다.", ha="center", va="center", fontproperties=font_prop, fontsize=12)
        ax.axis("off")
        return fig

    # WordCloud 미설치 시 Matplotlib 가로 바 차트로 대체
    if not _WORDCLOUD_AVAILABLE or WordCloud is None:
        sorted_top = sorted(valid_weights.items(), key=lambda x: x[1], reverse=True)[:15]
        words = [x[0] for x in sorted_top][::-1]
        vals = [x[1] for x in sorted_top][::-1]
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
        ax.barh(words, vals, color="#1D4ED8")
        ax.set_title(f"{title} (WordCloud 대체 바 차트)", fontproperties=font_prop, fontsize=12, weight="bold")
        for label in ax.get_yticklabels():
            label.set_fontproperties(font_prop)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        return fig

    wc_kwargs = {
        "font_path": font_path if font_path else None,
        "width": width,
        "height": height,
        "background_color": background_color,
        "max_words": max_words,
        "min_font_size": min_font_size,
        "margin": 3,
        "prefer_horizontal": 0.9,
        "random_state": 42,
    }

    if color_func is not None:
        wc_kwargs["color_func"] = color_func
    elif colormap is not None:
        wc_kwargs["colormap"] = colormap
    else:
        wc_kwargs["color_func"] = _get_vivid_color_func(FREQ_VIVID_PALETTE)

    wc = WordCloud(**wc_kwargs)
    wc.generate_from_frequencies(valid_weights)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, fontproperties=font_prop, fontsize=13, weight="bold", pad=12)
    ax.axis("off")
    fig.tight_layout()

    return fig


def generate_dual_wordclouds(
    freq_dict: Dict[str, int],
    tfidf_dict: Dict[str, float],
    top_n: int = 80,
) -> Tuple[plt.Figure, plt.Figure]:
    """
    빈도 기반 워드클라우드와 (도메인 보정) TF-IDF 기반 워드클라우드 2종을 생성하여 반환합니다.
    두 워드클라우드 모두 흰 배경에서 대비가 뚜렷하고 단어별로 확연히 구별되는
    독자적인 고대비 비비드 멀티컬러 팔레트를 적용합니다.
    """
    sorted_freq = dict(sorted(freq_dict.items(), key=lambda x: x[1], reverse=True)[:top_n])
    sorted_tfidf = dict(sorted(tfidf_dict.items(), key=lambda x: x[1], reverse=True)[:top_n])

    # [유형 1] 출현 빈도 기반: 다채롭고 강렬한 모던 비비드 멀티컬러 팔레트
    fig_freq = generate_wordcloud_figure(
        sorted_freq,
        title="[유형 1] 출현 빈도(Frequency) 기반 워드클라우드",
        color_func=_get_vivid_color_func(FREQ_VIVID_PALETTE),
        min_font_size=12,
    )

    # [유형 2] TF-IDF 기반: 프리미엄 딥 쥬얼 & 테크 하이콘트라스트 팔레트
    fig_tfidf = generate_wordcloud_figure(
        sorted_tfidf,
        title="[유형 2] 도메인 보정 TF-IDF 가중치 기반 워드클라우드",
        color_func=_get_vivid_color_func(TFIDF_JEWEL_PALETTE),
        min_font_size=12,
    )

    return fig_freq, fig_tfidf


def plot_top100_horizontal_bars(freq_df: pd.DataFrame, top_n: int = 100) -> plt.Figure:
    """
    상위 100개(또는 최대 top_n개) 키워드를 2열(1~50위 vs 51~100위) 분할 수평 막대 그래프로 렌더링합니다.
    스크롤 없이 100개 어휘의 순위와 빈도수를 한눈에 완벽히 비교·식별할 수 있습니다.
    """
    font_prop = get_font_properties()
    df_sub = freq_df.head(top_n).copy()
    n_words = len(df_sub)

    if n_words == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "표시할 키워드가 없습니다.", ha="center", va="center", fontproperties=font_prop, fontsize=12)
        ax.axis("off")
        return fig

    # 50개 이하일 경우 단일 열 차트
    if n_words <= 50:
        fig, ax = plt.subplots(figsize=(9, max(5.0, n_words * 0.28)), dpi=130)
        chart_data = df_sub.iloc[::-1]
        bars = ax.barh(chart_data["키워드"], chart_data["빈도수"], color="#2563EB", edgecolor="#1D4ED8", height=0.68)
        ax.set_title(f"상위 TOP {n_words} 핵심 키워드 출현 빈도수", fontproperties=font_prop, fontsize=13, weight="bold", pad=12)
        ax.set_xlabel("출현 빈도수", fontproperties=font_prop, fontsize=10)
        for label in ax.get_yticklabels():
            label.set_fontproperties(font_prop)
            label.set_fontsize(9)
        max_val = max(chart_data["빈도수"]) if not chart_data.empty else 1
        for bar in bars:
            w = bar.get_width()
            ax.text(w + (max_val * 0.015), bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", ha="left", fontproperties=font_prop, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        fig.tight_layout()
        return fig

    # 51~100개: 좌측 (1~50위), 우측 (51~100위) 2열 분할 레이아웃
    half = 50
    left_df = df_sub.iloc[:half].copy()
    right_df = df_sub.iloc[half:n_words].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 13.5), dpi=140)

    # 좌측: 1 ~ 50위
    left_chart = left_df.iloc[::-1]
    left_bars = ax1.barh(left_chart["키워드"], left_chart["빈도수"], color="#2563EB", edgecolor="#1D4ED8", height=0.7)
    ax1.set_title(f"[1위 ~ {half}위] 최상위 핵심 담론 어휘군", fontproperties=font_prop, fontsize=12, weight="bold", pad=10, color="#1E3A8A")
    ax1.set_xlabel("출현 빈도수", fontproperties=font_prop, fontsize=9)
    for label in ax1.get_yticklabels():
        label.set_fontproperties(font_prop)
        label.set_fontsize(8.5)
    max_left = max(left_chart["빈도수"]) if not left_chart.empty else 1
    for bar in left_bars:
        w = bar.get_width()
        ax1.text(w + (max_left * 0.015), bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", ha="left", fontproperties=font_prop, fontsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    # 우측: 51 ~ 100위
    right_chart = right_df.iloc[::-1]
    right_bars = ax2.barh(right_chart["키워드"], right_chart["빈도수"], color="#0D9488", edgecolor="#0F766E", height=0.7)
    ax2.set_title(f"[{half + 1}위 ~ {n_words}위] 확장 및 전문 세부 어휘군", fontproperties=font_prop, fontsize=12, weight="bold", pad=10, color="#065F46")
    ax2.set_xlabel("출현 빈도수", fontproperties=font_prop, fontsize=9)
    for label in ax2.get_yticklabels():
        label.set_fontproperties(font_prop)
        label.set_fontsize(8.5)
    max_right = max(right_chart["빈도수"]) if not right_chart.empty else 1
    for bar in right_bars:
        w = bar.get_width()
        ax2.text(w + (max_right * 0.02), bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", ha="left", fontproperties=font_prop, fontsize=7.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(f"코퍼스 상위 TOP {n_words} 핵심 어휘 출현 빈도수 랭킹 (전수 비교)", fontproperties=font_prop, fontsize=14, weight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    return fig


def plot_top100_pareto_curve(freq_df: pd.DataFrame, top_n: int = 100) -> plt.Figure:
    """
    상위 100개 키워드의 랭크-빈도 분포(지프의 법칙) 및 누적 점유율 파레토(Pareto) 곡선을 렌더링합니다.
    어휘의 집중도와 롱테일(Long-Tail) 분포 구조를 한눈에 직관적으로 파악할 수 있습니다.
    """
    font_prop = get_font_properties()
    df_sub = freq_df.head(top_n).copy().reset_index(drop=True)
    n_words = len(df_sub)

    if n_words == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "표시할 데이터가 없습니다.", ha="center", va="center", fontproperties=font_prop, fontsize=12)
        ax.axis("off")
        return fig

    total_corpus_freq = freq_df["빈도수"].sum() if "빈도수" in freq_df.columns else 1
    df_sub["누적빈도"] = df_sub["빈도수"].cumsum()
    df_sub["누적비율"] = (df_sub["누적빈도"] / total_corpus_freq) * 100.0

    fig, ax1 = plt.subplots(figsize=(11, 4.6), dpi=140)

    ranks = list(range(1, n_words + 1))
    bar_colors = ["#1E3A8A" if r <= 10 else "#2563EB" if r <= 30 else "#93C5FD" for r in ranks]

    ax1.bar(ranks, df_sub["빈도수"], color=bar_colors, alpha=0.85, width=0.8, label="단어별 빈도수")
    ax1.set_xlabel("어휘 빈도 순위 (Rank 1 ~ N)", fontproperties=font_prop, fontsize=10)
    ax1.set_ylabel("개별 출현 빈도수", fontproperties=font_prop, fontsize=10, color="#1E3A8A")
    ax1.tick_params(axis="y", labelcolor="#1E3A8A")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # 우측 Y축: 누적 점유율 곡선
    ax2 = ax1.twinx()
    ax2.plot(ranks, df_sub["누적비율"], color="#DC2626", linewidth=2.2, label="누적 코퍼스 점유율(%)")
    ax2.set_ylabel("누적 코퍼스 점유율 (%)", fontproperties=font_prop, fontsize=10, color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(0, 105)

    # 80% 파레토 기준선
    ax2.axhline(80, color="#B91C1C", linestyle=":", linewidth=1.2, alpha=0.7)
    ax2.text(n_words * 0.02, 82, "파레토 80% 기준선", fontproperties=font_prop, fontsize=8, color="#B91C1C", weight="bold")

    # 상위 10개 키워드 중 주요 단어 텍스트 표시
    for i in range(min(5, n_words)):
        w = df_sub.loc[i, "키워드"]
        f = df_sub.loc[i, "빈도수"]
        ax1.annotate(
            w,
            xy=(i + 1, f),
            xytext=(i + 1, f + (max(df_sub["빈도수"]) * 0.05)),
            ha="center",
            fontproperties=font_prop,
            fontsize=8.5,
            weight="bold",
            arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=0.8),
        )

    ax1.set_title(f"TOP {n_words} 어휘 랭크-빈도 분포 및 누적 점유율 (지프-파레토 롱테일 곡선)", fontproperties=font_prop, fontsize=12, weight="bold", pad=12)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    fig.tight_layout()
    return fig


def get_top100_concentration_summary(freq_df: pd.DataFrame, top_n: int = 100) -> Dict[str, Any]:
    """
    상위 어휘들의 코퍼스 집중도 및 롱테일 어휘 다양성 지표를 계산하여 반환합니다.
    """
    total_freq = int(freq_df["빈도수"].sum()) if not freq_df.empty else 0
    total_vocab = len(freq_df)
    if total_freq == 0:
        return {
            "total_vocab": 0,
            "total_freq": 0,
            "top10_share": 0.0,
            "top30_share": 0.0,
            "top100_share": 0.0,
            "pareto_80_rank": 0,
        }

    top10_freq = int(freq_df.head(10)["빈도수"].sum())
    top30_freq = int(freq_df.head(30)["빈도수"].sum())
    top100_freq = int(freq_df.head(top_n)["빈도수"].sum())

    top10_share = round((top10_freq / total_freq) * 100.0, 1)
    top30_share = round((top30_freq / total_freq) * 100.0, 1)
    top100_share = round((top100_freq / total_freq) * 100.0, 1)

    # 80% 누적 점유 순위
    cumsum = freq_df["빈도수"].cumsum()
    pareto_idx = (cumsum >= total_freq * 0.8).idxmax() if (cumsum >= total_freq * 0.8).any() else len(freq_df)
    pareto_80_rank = int(pareto_idx) + 1

    return {
        "total_vocab": total_vocab,
        "total_freq": total_freq,
        "top10_share": top10_share,
        "top30_share": top30_share,
        "top100_share": top100_share,
        "pareto_80_rank": pareto_80_rank,
    }
