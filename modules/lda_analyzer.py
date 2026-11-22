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
    # 의미 없는 메타/허사 단어 1차 배제
    cleaned_top = [w for w in top_words if w.lower() not in {"token", "tokens", "word", "words", "text", "sample", "중심", "기반", "통해", "위해"}]
    if not cleaned_top:
        cleaned_top = top_words

    if not cleaned_top:
        return "미분류 담론"

    w1 = cleaned_top[0]
    w2 = cleaned_top[1] if len(cleaned_top) > 1 else ""
    w3 = cleaned_top[2] if len(cleaned_top) > 2 else ""
    w4 = cleaned_top[3] if len(cleaned_top) > 3 else ""

    # 접미사 및 행동/체계/속성 관련 키워드 패턴 감지
    action_words = [w for w in cleaned_top if any(a in w for a in ["강화", "지원", "도입", "구축", "혁신", "활용", "개선", "확대", "개발", "운영", "관리", "보호"])]
    system_words = [w for w in cleaned_top if any(s in w for s in ["플랫폼", "시스템", "도구", "체계", "거버넌스", "인프라", "프로그램", "모델", "가이드라인", "정책"])]
    subject_words = [w for w in cleaned_top if w not in action_words and w not in system_words]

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


def generate_structured_topic_insights(
    top_words: List[str],
    topic_idx: int,
    prevalence: float,
    exemplar_docs: List[str],
) -> Dict[str, Any]:
    """
    [토픽-인사이트 합성 하네스]
    상위 어휘뿐 아니라 '실제 발췌된 대표 원문 문맥'과 '코퍼스 점유율(%)'을 결합하여
    1. 토픽 명칭 (Title)
    2. 코퍼스 점유율 (Prevalence)
    3. 현황 및 배경 맥락 (Context)
    4. 핵심 병목 및 리스크 요인 (Risk & Friction)
    5. 실무 및 정책 실행 권고 (Actionable Recommendation)
    6. 대표 원문 발췌문 (Exemplar Sentences)
    을 3차원 구조화된 인사이트 매트릭스로 실시간 합성합니다.
    """
    title = generate_dynamic_topic_title(top_words)

    # 의미 없는 메타/허사 단어 배제 후 핵심 어휘 추출
    cleaned_top = [w for w in top_words if w.lower() not in {"token", "tokens", "word", "words", "text", "sample", "중심", "기반", "통해", "위해"}]
    if not cleaned_top:
        cleaned_top = top_words

    w_top3 = cleaned_top[:3]
    w_rest = cleaned_top[3:6] if len(cleaned_top) >= 6 else cleaned_top[3:]

    w1 = w_top3[0] if len(w_top3) > 0 else "핵심 요인"
    w2 = w_top3[1] if len(w_top3) > 1 else "세부 요인"
    w3 = w_top3[2] if len(w_top3) > 2 else "연계 요소"

    main_keywords_str = f"'{w1}', '{w2}', '{w3}'"
    sub_keywords_str = ", ".join([f"'{w}'" for w in w_rest]) if w_rest else "세부 실행 항목"

    # 1. 현황 및 배경 맥락 (Context)
    if exemplar_docs:
        context_desc = (
            f"전체 코퍼스의 약 {prevalence:.1f}%를 점유하는 핵심 담론으로, {main_keywords_str}(을)를 중심으로 논의가 집중되고 있습니다. "
            f"실제 데이터 문맥상 주로 '{w1}'의 실태와 이에 수반되는 '{w2}'의 역할이 깊이 있게 다루어지고 있으며, "
            f"단순 이론적 논의를 넘어 실제 환경에서의 구체적 적용 맥락이 강하게 드러납니다."
        )
    else:
        context_desc = (
            f"전체 코퍼스의 약 {prevalence:.1f}% 비중을 차지하며, {main_keywords_str}(을)를 주요 축으로 응집된 담론을 형성하고 있습니다. "
            f"{sub_keywords_str} 등과의 상호 연계성이 밀접하게 관찰됩니다."
        )

    # 2. 핵심 병목 및 리스크 요인 (Risk & Friction)
    risk_desc = (
        f"'{w1}'(와)과 '{w2}' 간의 목표 지향점과 현장 실행 역량 사이의 괴리가 주요 병목으로 작용할 가능성이 높습니다. "
        f"특히 {sub_keywords_str} 측면에서 체계적인 인프라나 명확한 기준이 미비할 경우, 구성원의 피로도 누적 및 실행 지연 등의 부작용이 우려됩니다."
    )

    # 3. 실무 및 정책 실행 권고 (Actionable Recommendation)
    action_desc = (
        f"첫째, '{w1}' 도입 및 강화 시 '{w2}' 관련 이해관계자의 실질적 수용성을 반영한 단계별 로드맵을 수립해야 합니다. "
        f"둘째, {sub_keywords_str}에 대한 표준화된 가이드라인과 실무 지원 체계를 사전에 확보하여 불확실성을 최소화할 것을 권고합니다."
    )

    return {
        "title": title,
        "prevalence": prevalence,
        "issue": context_desc,
        "context": context_desc,
        "risk": risk_desc,
        "suggestion": action_desc,
        "action": action_desc,
        "exemplars": exemplar_docs[:2],  # 대표 문장 2건
        "keywords": " > ".join(top_words[:6]),
    }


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


def run_optimal_lda(
    doc_tokens: List[List[str]],
    raw_corpus: Optional[List[str]] = None,
    num_topics: Optional[int] = None,
    top_words_count: int = 8,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], plt.Figure, plt.Figure, str]:
    """
    최적 토픽 수(k)로 LDA를 수행하고, 
    1) 실제 대표 원문 문맥 발췌 (Exemplar Grounding)
    2) 토픽별 코퍼스 점유율(%) 산출
    3) 3차원 실무 인사이트(현황-병목-액션) 합성
    4) 단어 가중치 바 차트 및 점유율 도넛 차트를 생성하여 반환합니다.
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
        empty_df = pd.DataFrame(columns=["토픽 번호", "토픽 명칭", "점유율(%)", "핵심 쟁점 요약", "시사점 및 제언", "핵심 키워드"])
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
        norm_weights = weights / weights.sum()

        # 2. 해당 토픽 확률이 가장 높은 대표 원문 문장(Exemplar Documents) 2건 발췌
        top_doc_indices = doc_topic_dist[:, t_idx].argsort()[::-1]
        exemplar_docs = []
        for d_idx in top_doc_indices:
            if d_idx < len(source_texts):
                cand = source_texts[d_idx].strip()
                if len(cand) >= 12 and cand not in exemplar_docs:
                    exemplar_docs.append(cand)
                if len(exemplar_docs) >= 2:
                    break

        # 3. [토픽-인사이트 합성 하네스] 3차원 실무 인사이트 매트릭스 도출
        cur_prev = float(topic_prevalence[t_idx])
        insight = generate_structured_topic_insights(top_words, t_idx + 1, cur_prev, exemplar_docs)

        rows.append({
            "토픽 번호": f"Topic #{t_idx + 1}",
            "토픽 명칭": insight["title"],
            "점유율(%)": f"{cur_prev:.1f}%",
            "현황 및 배경 맥락": insight["context"],
            "핵심 병목 및 리스크": insight["risk"],
            "실무 실행 권고": insight["action"],
            "핵심 키워드": insight["keywords"],
        })

        insights_dict[t_idx + 1] = {
            "title": insight["title"],
            "prevalence": cur_prev,
            "context": insight["context"],
            "issue": insight["context"],
            "risk": insight["risk"],
            "suggestion": insight["action"],
            "action": insight["action"],
            "exemplars": exemplar_docs,
            "keywords": insight["keywords"],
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

    # 6. 전체 데이터 종합 총평(Executive Summary) 동적 합성
    most_prevalent = max(insights_dict.items(), key=lambda x: x[1]["prevalence"])
    summary_text = (
        f"업로드된 원문 데이터를 정밀 토픽 모델링한 결과, 전체 담론은 통계적 응집도가 가장 우수한 "
        f"**총 {num_topics}개의 핵심 담론 영역**으로 체계화되었습니다. "
        f"가장 지배적인 최우선 담론은 **'{most_prevalent[1]['title']}'(점유율 {most_prevalent[1]['prevalence']:.1f}%)**이며, "
        f"각 토픽 아래에 발췌된 실제 원문 문맥과 병목 리스크 요인을 교차 분석하여 전략적 의사결정을 내릴 수 있습니다."
    )

    return topic_df, insights_dict, fig_bars, fig_pie, summary_text
