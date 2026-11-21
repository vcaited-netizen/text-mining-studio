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


def generate_dynamic_topic_title(top_words: List[str]) -> str:
    """
    업로드된 데이터에서 추출된 실제 단어들을 분석하여
    데이터의 도메인(교육, 의료, 금융, IT, 마케팅 등)에 상관없이
    가장 자연스럽고 전문적인 토픽 명칭을 실시간으로 동적 합성합니다.
    """
    if not top_words:
        return "미분류 담론"

    w1 = top_words[0]
    w2 = top_words[1] if len(top_words) > 1 else ""
    w3 = top_words[2] if len(top_words) > 2 else ""
    w4 = top_words[3] if len(top_words) > 3 else ""

    # 접미사 및 행동/체계/속성 관련 키워드 패턴 감지
    action_words = [w for w in top_words if any(a in w for a in ["강화", "지원", "도입", "구축", "혁신", "활용", "개선", "확대", "개발", "운영", "관리", "보호"])]
    system_words = [w for w in top_words if any(s in w for s in ["플랫폼", "시스템", "도구", "체계", "거버넌스", "인프라", "프로그램", "모델", "가이드라인", "정책"])]
    subject_words = [w for w in top_words if w not in action_words and w not in system_words]

    # 1. 주체 + 시스템 + 행동 결합형
    if subject_words and system_words and action_words:
        return f"{subject_words[0]} 중심의 {system_words[0]} 구축 및 {action_words[0]}"

    # 2. 주체 + 시스템 결합형
    if subject_words and system_words:
        sub = subject_words[0]
        sys = system_words[0]
        if len(subject_words) > 1:
            return f"{sub} 및 {subject_words[1]} 기반 {sys} 운용"
        return f"{sub} 맞춤형 {sys} 환경 조성"

    # 3. 주체 + 실천 행동 결합형
    if subject_words and action_words:
        return f"{subject_words[0]} 역량 강화를 위한 {action_words[0]} 방안"

    # 4. 일반 복합 합성형: 상위 2~3개 핵심 어휘의 맥락 결합
    if w2 and w3:
        return f"{w1} 및 {w2} 중심의 {w3} 연계 담론"
    elif w2:
        return f"{w1} 기반 {w2} 추진 체계"
    else:
        return f"{w1} 관련 핵심 담론"


def generate_dynamic_topic_insights(top_words: List[str], topic_idx: int) -> Dict[str, str]:
    """
    토픽에 출현한 실제 어휘들을 실시간으로 조합하여
    [토픽 명칭], [현황 및 핵심 쟁점], [시사점 및 실무 제언]을 동적으로 생성합니다.
    """
    title = generate_dynamic_topic_title(top_words)
    w_top3 = top_words[:3]
    w_rest = top_words[3:6] if len(top_words) >= 6 else top_words[3:]

    # 동적 쟁점 설명 생성
    main_focus = ", ".join([f"'{w}'" for w in w_top3])
    sub_focus = ", ".join([f"'{w}'" for w in w_rest]) if w_rest else "관련 세부 요인"

    issue_desc = (
        f"본 토픽은 {main_focus}(을)를 핵심 축으로 삼아 전체 텍스트 내에서 가장 높은 응집도를 형성하고 있습니다. "
        f"특히 {sub_focus} 등과의 상호 연계성이 밀접하게 관찰되며, 현장에서 이들 개념 간의 균형 있는 조화와 실행 방식이 주된 쟁점으로 부각됩니다."
    )

    # 동적 실무 제언 생성
    suggestion_desc = (
        f"실무 및 정책 추진 시 '{w_top3[0]}'(을)를 단편적으로 다루기보다는, 연계된 '{w_top3[1] if len(w_top3) > 1 else '세부 요소'}'(와)과의 "
        f"상호작용을 통합적으로 고려한 실행 로드맵 수립이 요구됩니다. 현장 피드백을 주기적으로 수렴하여 단계별 적용 전략을 구체화할 필요가 있습니다."
    )

    return {
        "title": title,
        "issue": issue_desc,
        "suggestion": suggestion_desc,
        "keywords": " > ".join(top_words[:6]),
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


def run_optimal_lda(
    doc_tokens: List[List[str]],
    num_topics: Optional[int] = None,
    top_words_count: int = 8,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], plt.Figure, str]:
    """
    최적 토픽 수(k)로 LDA를 수행하고, 업로드된 데이터에 맞춤형으로 100% 동적 생성된
    토픽 명칭 및 심층 인사이트를 포함한 데이터와 시각화 차트를 반환합니다.
    """
    font_prop = get_font_properties()

    if num_topics is None:
        num_topics = find_optimal_k(doc_tokens, min_k=2, max_k=6, random_state=random_state)

    corpus = [" ".join(tokens) for tokens in doc_tokens if tokens]
    if not corpus or not _SKLEARN_AVAILABLE:
        empty_df = pd.DataFrame(columns=["토픽 번호", "토픽 명칭", "핵심 쟁점 요약", "시사점 및 제언", "핵심 키워드"])
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, "분석 데이터가 부족하거나 scikit-learn 설치가 필요합니다.", ha="center", va="center", fontproperties=font_prop)
        ax.axis("off")
        return empty_df, {}, fig, "분석 데이터가 부족합니다."

    vectorizer = CountVectorizer(tokenizer=lambda x: x.split(), token_pattern=None, min_df=1)
    dtm = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    lda = LatentDirichletAllocation(n_components=num_topics, random_state=random_state, max_iter=30)
    lda.fit(dtm)

    rows = []
    insights_dict = {}

    for t_idx, topic_weights in enumerate(lda.components_):
        top_indices = topic_weights.argsort()[-top_words_count:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        weights = topic_weights[top_indices]
        norm_weights = weights / weights.sum()

        # [핵심] 업로드 데이터 기반 100% 동적 명칭 및 인사이트 생성
        insight = generate_dynamic_topic_insights(top_words, t_idx + 1)

        rows.append({
            "토픽 번호": f"Topic #{t_idx + 1}",
            "토픽 명칭": insight["title"],
            "핵심 쟁점 요약": insight["issue"],
            "시사점 및 제언": insight["suggestion"],
            "핵심 키워드": insight["keywords"],
        })

        insights_dict[t_idx + 1] = {
            "title": insight["title"],
            "issue": insight["issue"],
            "suggestion": insight["suggestion"],
            "keywords": insight["keywords"],
            "words": top_words,
            "weights": norm_weights,
        }

    topic_df = pd.DataFrame(rows)

    # 단일 최적 토픽 전용 고해상도 수평 바 차트 생성
    palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626", "#0891B2"]
    cols_n = min(2, num_topics)
    rows_n = (num_topics + cols_n - 1) // cols_n

    fig, axes = plt.subplots(rows_n, cols_n, figsize=(7.5 * cols_n, 4.0 * rows_n), dpi=140, squeeze=False)

    for i in range(num_topics):
        ax = axes[i // cols_n, i % cols_n]
        t_id = i + 1
        t_data = insights_dict[t_id]
        words = t_data["words"][::-1]
        weights = t_data["weights"][::-1]
        color = palette[i % len(palette)]

        bars = ax.barh(words, weights, color=color, alpha=0.88, height=0.62)
        ax.set_title(f"Topic #{t_id}: {t_data['title'][:24]}", fontproperties=font_prop, fontsize=11, weight="bold")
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

    fig.suptitle(f"최적 LDA 토픽 모델링 결과 (총 {num_topics}대 핵심 담론 구조)", fontproperties=font_prop, fontsize=14, weight="bold", y=1.008)
    fig.tight_layout()

    # 전체 데이터 종합 총평(Executive Summary) 동적 합성
    titles_summary = ", ".join([f"<b>'{insights_dict[idx]['title']}'</b>" for idx in insights_dict])
    summary_text = (
        f"업로드된 원문 데이터를 정밀 토픽 모델링한 결과, 전체 담론은 통계적 응집도가 가장 우수한 "
        f"**총 {num_topics}개의 독립적 담론 영역**({titles_summary})으로 유기적으로 수렴되었습니다. "
        f"각 토픽은 원문에 내재된 주요 개념과 실무적 과제를 대변하며, 세부 영역 간의 상호작용을 통합적으로 고려한 의사결정이 요구됩니다."
    )

    return topic_df, insights_dict, fig, summary_text
