"""
LDA 토픽 모델링 및 완전 동적 인사이트 분석 모듈 (modules/lda_analyzer.py)

기능:
1. 업로드된 데이터의 어휘를 실시간 분석하여 100% 동적으로 토픽 명칭 합성
2. 도메인 독립적 의미 결합(핵심 대상 + 속성 + 실천 방향)을 통한 자연스러운 명칭 생성
3. 토픽에 실제 등장한 키워드들을 직접 활용한 현황 쟁점 및 실무 제언 동적 도출
4. 단일 최적 토픽 모델링 및 고해상도 바 차트 시각화
"""

from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    _SKLEARN_AVAILABLE = True
except ImportError:
    CountVectorizer = None
    LatentDirichletAllocation = None
    _SKLEARN_AVAILABLE = False

from modules.font_manager import get_font_properties
from modules.korean_humanizer import (
    humanize_topic_title,
    humanize_topic_insight_matrix,
    humanize_executive_summary,
)


def generate_dynamic_topic_title(top_words: List[str]) -> str:
    """[HUMANIZE-KOREAN] 상위 어휘를 바탕으로 전문가 수준의 유려한 토픽 명칭을 합성합니다."""
    return humanize_topic_title(top_words)


def generate_structured_topic_insights(
    top_words: List[str],
    topic_idx: int,
    prevalence: float,
    exemplar_docs: List[str],
) -> Dict[str, Any]:
    """[HUMANIZE-KOREAN] 한국어 조사 일치 및 맥락형 3차원 실무 인사이트 매트릭스를 합성합니다."""
    return humanize_topic_insight_matrix(
        top_words=top_words,
        prevalence=prevalence,
        exemplar_docs=exemplar_docs,
        topic_idx=topic_idx,
    )


def generate_dynamic_topic_insights(top_words: List[str], topic_idx: int) -> Dict[str, str]:
    """하위 호환성 유지용 래퍼 함수"""
    res = generate_structured_topic_insights(top_words, topic_idx, 0.0, [])
    return {
        "title": res["title"],
        "issue": res["issue"],
        "suggestion": res["suggestion"],
        "keywords": res["keywords"],
    }


def compute_topic_coherence_umass(
    dtm: np.ndarray,
    topic_top_word_indices: List[List[int]],
    eps: float = 1e-12,
) -> float:
    """DTM(Document-Term Matrix)을 이용하여 UMass Coherence 점수를 계산합니다."""
    total_coherence = 0.0
    num_topics = len(topic_top_word_indices)

    binary_dtm = (dtm > 0).astype(int)
    doc_freqs = binary_dtm.sum(axis=0)

    for top_words in topic_top_word_indices:
        topic_score = 0.0
        n_words = len(top_words)
        for m in range(1, n_words):
            for l in range(0, m):
                w_m = top_words[m]
                w_l = top_words[l]
                co_doc_freq = np.sum((binary_dtm[:, w_m] == 1) & (binary_dtm[:, w_l] == 1))
                df_l = doc_freqs[w_l]
                topic_score += np.log((co_doc_freq + eps) / (df_l + eps))
        total_coherence += topic_score

    return float(total_coherence / num_topics) if num_topics > 0 else 0.0


def find_optimal_k(
    doc_tokens: List[List[str]],
    min_k: int = 2,
    max_k: int = 6,
    random_state: int = 42,
) -> int:
    """Coherence(UMass) 지표를 바탕으로 최적의 토픽 수(k)를 자동 산출합니다."""
    if not _SKLEARN_AVAILABLE:
        return 3

    corpus = [" ".join(tokens) for tokens in doc_tokens if tokens]
    if len(corpus) < 3:
        return 2

    vectorizer = CountVectorizer(tokenizer=lambda x: x.split(), token_pattern=None, min_df=1)
    dtm = vectorizer.fit_transform(corpus).toarray()

    upper_k = min(max_k, max(min_k, len(corpus) - 1))
    k_list = list(range(min_k, upper_k + 1))

    best_score = -float("inf")
    best_k = min_k

    for k in k_list:
        lda = LatentDirichletAllocation(n_components=k, random_state=random_state, max_iter=25)
        lda.fit(dtm)

        top_indices = []
        for topic_weights in lda.components_:
            top_idx = topic_weights.argsort()[-8:][::-1].tolist()
            top_indices.append(top_idx)

        coherence = compute_topic_coherence_umass(dtm, top_indices)
        if coherence > best_score:
            best_score = coherence
            best_k = k

    return best_k


def plot_topic_prevalence_pie(insights_dict: Dict[int, Dict[str, Any]]) -> plt.Figure:
    """토픽별 코퍼스 점유율(%)을 한눈에 비교하는 프리미엄 도넛 차트를 생성합니다."""
    font_prop = get_font_properties()
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=140)

    labels = []
    sizes = []
    palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626", "#0891B2", "#4F46E5"]

    for idx, data in insights_dict.items():
        title_short = data["title"][:14] + ("..." if len(data["title"]) > 14 else "")
        labels.append(f"T#{idx} {title_short}")
        sizes.append(data.get("prevalence", 100.0 / len(insights_dict)))

    colors = [palette[i % len(palette)] for i in range(len(sizes))]

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
    )

    for text in texts:
        text.set_fontproperties(font_prop)
        text.set_fontsize(9.5)
        text.set_color("#334155")
    for autotext in autotexts:
        autotext.set_fontproperties(font_prop)
        autotext.set_fontsize(9.5)
        autotext.set_color("white")
        autotext.set_weight("bold")

    ax.set_title("토픽별 코퍼스 점유율 분포 (Topic Prevalence)", fontproperties=font_prop, fontsize=12, weight="bold", pad=15)
    fig.tight_layout()
    return fig


def _extract_topic_cooccurrence_pairs(
    top_words: List[str],
    doc_tokens: List[List[str]],
    top_n: int = 4,
) -> str:
    """
    해당 토픽의 상위 핵심 키워드들 간 실제 문서 내 동시출현 빈도를 집계하여
    객관적인 주요 동시출현 단어쌍 문자열을 반환합니다.
    """
    from collections import Counter
    from itertools import combinations

    pair_counter = Counter()
    for tokens in doc_tokens:
        token_set = set(tokens)
        present = [w for w in top_words if w in token_set]
        if len(present) >= 2:
            for w1, w2 in combinations(present, 2):
                pair_counter[(w1, w2)] += 1

    if not pair_counter:
        return "동시출현 단어쌍 없음"

    top_pairs = pair_counter.most_common(top_n)
    return ", ".join([f"{w1}↔{w2} ({cnt}회)" for (w1, w2), cnt in top_pairs])


def run_optimal_lda(
    doc_tokens: List[List[str]],
    raw_corpus: Optional[List[str]] = None,
    num_topics: Optional[int] = None,
    top_words_count: int = 8,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], plt.Figure, plt.Figure, str]:
    """
    최적 토픽 수(k)로 LDA를 수행하고,
    고정 템플릿 컨설팅 문구 없이 데이터에 근거한 객관적 정보(자동 라벨, 점유율,
    가중치 포함 키워드, 대표 원문 상위 3건, 동시출현 단어쌍)를 반환합니다.
    """
    font_prop = get_font_properties()

    if num_topics is None:
        num_topics = find_optimal_k(doc_tokens, min_k=2, max_k=6, random_state=random_state)

    corpus = [" ".join(tokens) for tokens in doc_tokens if tokens]

    # 원문 코퍼스가 주어지지 않았을 경우 토큰 기반 텍스트 대체
    if not raw_corpus or len(raw_corpus) != len(corpus):
        source_texts = corpus
    else:
        source_texts = raw_corpus

    if not corpus or not _SKLEARN_AVAILABLE:
        empty_df = pd.DataFrame(columns=[
            "토픽 번호",
            "자동 추출 라벨(상위 핵심어 조합)",
            "점유율(%)",
            "핵심 키워드(가중치 포함)",
            "해당 토픽 대표 문서(원문 상위 3건)",
            "주요 동시출현 단어쌍",
        ])
        fig_empty, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, "분석 데이터가 부족하거나 scikit-learn 설치가 필요합니다.", ha="center", va="center", fontproperties=font_prop)
        ax.axis("off")
        return empty_df, {}, fig_empty, fig_empty, "분석 데이터가 부족합니다."

    vectorizer = CountVectorizer(tokenizer=lambda x: x.split(), token_pattern=None, min_df=1)
    dtm = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    lda = LatentDirichletAllocation(n_components=num_topics, random_state=random_state, max_iter=30)
    doc_topic_dist = lda.fit_transform(dtm)

    # 1. 토픽별 코퍼스 점유율(Prevalence) 산출
    topic_prevalence = doc_topic_dist.mean(axis=0) * 100

    rows = []
    insights_dict = {}

    for t_idx, topic_weights in enumerate(lda.components_):
        top_indices = topic_weights.argsort()[-top_words_count:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        weights = topic_weights[top_indices]
        norm_weights = weights / weights.sum() if weights.sum() > 0 else weights

        # 자동 추출 라벨 (상위 핵심어 3개 조합)
        auto_label = " · ".join(top_words[:3]) if top_words else f"Topic {t_idx + 1}"

        # 가중치 포함 핵심 키워드
        weighted_kw_str = ", ".join([f"{w} ({wt:.3f})" for w, wt in zip(top_words, norm_weights)])

        # 2. 해당 토픽 확률이 가장 높은 대표 원문 문장(Exemplar Documents) 상위 3건 발췌
        top_doc_indices = doc_topic_dist[:, t_idx].argsort()[::-1]
        exemplar_docs = []
        for d_idx in top_doc_indices:
            if d_idx < len(source_texts):
                cand = source_texts[d_idx].strip()
                if len(cand) >= 5 and cand not in exemplar_docs:
                    exemplar_docs.append(cand)
                if len(exemplar_docs) >= 3:
                    break

        exemplars_joined = "\n".join([f"{i+1}) {doc}" for i, doc in enumerate(exemplar_docs)]) if exemplar_docs else "대표 문서 없음"

        # 3. 해당 토픽 상위 키워드 간 실제 문서 내 동시출현 단어쌍 산출
        cooccur_str = _extract_topic_cooccurrence_pairs(top_words, doc_tokens, top_n=4)

        cur_prev = float(topic_prevalence[t_idx])

        rows.append({
            "토픽 번호": f"Topic #{t_idx + 1}",
            "자동 추출 라벨(상위 핵심어 조합)": auto_label,
            "점유율(%)": f"{cur_prev:.1f}%",
            "핵심 키워드(가중치 포함)": weighted_kw_str,
            "해당 토픽 대표 문서(원문 상위 3건)": exemplars_joined,
            "주요 동시출현 단어쌍": cooccur_str,
        })

        insights_dict[t_idx + 1] = {
            "title": auto_label,
            "prevalence": cur_prev,
            "exemplars": exemplar_docs,
            "keywords": weighted_kw_str,
            "cooccurrence": cooccur_str,
            "words": top_words,
            "weights": norm_weights,
        }

    topic_df = pd.DataFrame(rows)

    # 4. 단일 최적 토픽 전용 고해상도 수평 바 차트 생성
    palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626", "#0891B2"]
    cols_n = min(2, num_topics)
    rows_n = (num_topics + cols_n - 1) // cols_n

    fig_bars, axes = plt.subplots(rows_n, cols_n, figsize=(7.5 * cols_n, 4.0 * rows_n), dpi=140, squeeze=False)

    for i in range(num_topics):
        ax = axes[i // cols_n, i % cols_n]
        t_id = i + 1
        t_data = insights_dict[t_id]
        words = t_data["words"][::-1]
        weights = t_data["weights"][::-1]
        color = palette[i % len(palette)]

        bars = ax.barh(words, weights, color=color, alpha=0.88, height=0.62)
        ax.set_title(f"Topic #{t_id} ({t_data['prevalence']:.1f}%): {t_data['title'][:20]}", fontproperties=font_prop, fontsize=11, weight="bold")
        ax.set_xlabel("단어 확률 분포", fontproperties=font_prop, fontsize=9)
        for label in ax.get_yticklabels():
            label.set_fontproperties(font_prop)
            label.set_fontsize(10)

        max_w = max(weights) if len(weights) > 0 else 1
        for bar in bars:
            w_val = bar.get_width()
            ax.text(w_val + (max_w * 0.015), bar.get_y() + bar.get_height() / 2, f"{w_val:.3f}", va="center", ha="left", fontproperties=font_prop, fontsize=8.5, color="#334155")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    for r in range(num_topics, rows_n * cols_n):
        axes[r // cols_n, r % cols_n].axis("off")

    fig_bars.suptitle(f"최적 LDA 토픽별 핵심 단어 가중치 분포 (총 {num_topics}대 핵심 담론)", fontproperties=font_prop, fontsize=14, weight="bold", y=1.008)
    fig_bars.tight_layout()

    # 5. 토픽 점유율 도넛 차트 생성
    fig_pie = plot_topic_prevalence_pie(insights_dict)

    # 6. 데이터 기반 객관적 토픽 모델링 요약 (고정 템플릿 문구 배제)
    most_prevalent = max(insights_dict.items(), key=lambda x: x[1]["prevalence"])
    summary_text = (
        f"총 {len(doc_tokens):,}개 문서에서 통계적으로 <b>{num_topics}개의 핵심 토픽</b>이 추출되었습니다. "
        f"가장 높은 비중을 차지하는 주제는 <b>Topic #{most_prevalent[0]} ({most_prevalent[1]['title']})</b>이며 "
        f"전체 코퍼스의 <b>{most_prevalent[1]['prevalence']:.1f}%</b>를 점유하고 있습니다."
    )

    return topic_df, insights_dict, fig_bars, fig_pie, summary_text
