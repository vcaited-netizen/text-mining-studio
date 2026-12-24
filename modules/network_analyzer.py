"""
키워드 의미 연결망 및 CNM 군집 분석 모듈 (modules/network_analyzer.py)

기능:
1. 상위 50개 키워드 기반 동출현(Co-occurrence) 행렬 및 무향 가중치 그래프 생성
2. 3대 중심성(연결, 매개, 근접) 산출 및 정렬 테이블 생성
3. 데이터 기반 100% 동적 [군집 명칭] 및 [심층 분석 내용] 도출
4. 데이터 값 및 분석값 기반 차등화된 3종 종합 시각화:
   - ① 전체 Spring Layout 네트워크 그래프 (중심성·빈도 비례 노드/엣지 차등화)
   - ② CNM 군집별 유도 서브그래프 그리드 (군집 내 허브 단어 가중치 차등화)
   - ③ 군집 간 상호연결 메타 그래프 (총 빈도/단어수 비례 원 크기, 연결 강도 비례 선 굵기·스타일, 한글 폰트 완벽 지원)
"""

from typing import List, Dict, Tuple, Optional, Any, Set
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
import matplotlib.pyplot as plt

from modules.font_manager import get_font_properties, setup_korean_font
from modules.korean_humanizer import attach_josa, humanize_community_insights


def extract_community_exemplars(raw_corpus: List[str], comm_words: List[str], top_n: int = 2) -> List[str]:
    """해당 군집의 핵심 단어들이 가장 많이 동시에 출현하는 대표 원문 문장을 발췌합니다."""
    if not raw_corpus or not comm_words:
        return []

    target_set = set(comm_words[:5])
    scored_sentences = []

    for sent in raw_corpus:
        clean_sent = sent.strip()
        if len(clean_sent) < 12:
            continue
        # 문장 내 군집 핵심 단어 출현 개수 계산
        overlap_count = sum(1 for w in target_set if w in clean_sent)
        if overlap_count >= 1:
            scored_sentences.append((overlap_count, len(clean_sent), clean_sent))

    # 출현 단어 수 내림차순, 문장 길이 적정선 정렬
    scored_sentences.sort(key=lambda x: (x[0], -abs(x[1] - 50)), reverse=True)

    exemplars = []
    seen = set()
    for _, _, sent in scored_sentences:
        if sent not in seen:
            exemplars.append(sent)
            seen.add(sent)
        if len(exemplars) >= top_n:
            break

    return exemplars


def generate_community_interpretation(comm_words: List[str], comm_total_freq: int = 0) -> Tuple[str, str]:
    """
    [HUMANIZE-KOREAN] 특정 도메인에 종속되지 않고, 업로드된 데이터 내 해당 군집의 상위 핵심 어휘들의
    연결 구조와 빈도 가중치를 바탕으로 한국어 조사를 자동 일치시켜 자연스러운 군집 명칭과 맥락을 합성합니다.
    """
    if not comm_words:
        return "미분류 군집", "소속 단어가 존재하지 않습니다."

    top_w = comm_words[:5]
    n_words = len(comm_words)
    freq_str = f"총 {comm_total_freq:,}회 출현" if comm_total_freq > 0 else ""

    w0_wa = attach_josa(top_w[0], "와/과")
    w1_eul = attach_josa(top_w[1], "을/를") if len(top_w) > 1 else ""

    if n_words >= 4:
        name = f"[{top_w[0]} · {top_w[1]}] 중심 {top_w[2]} 연계 클러스터"
        desc = (
            f"군집의 핵심 매개 허브인 '{w0_wa}' '{w1_eul}' 구심점으로 삼아, "
            f"'{top_w[2]}', '{top_w[3]}' 등의 세부 어휘가 유기적으로 결합된 핵심 의미 군집입니다. "
            f"({n_words}개 키워드 소속, {freq_str})"
        )
    elif n_words == 3:
        name = f"[{top_w[0]} · {top_w[1]}] 기반 {top_w[2]} 클러스터"
        desc = (
            f"'{w0_wa}' '{top_w[1]}' 사이의 긴밀한 상호작용을 바탕으로 '{top_w[2]}' 관련 의제가 "
            f"밀접하게 연결된 복합 담론 영역입니다. ({n_words}개 키워드, {freq_str})"
        )
    elif n_words == 2:
        name = f"[{top_w[0]} ↔ {top_w[1]}] 상호결합 클러스터"
        desc = f"'{w0_wa}' '{top_w[1]}' 두 핵심 어휘 간의 강력한 동시 출현 관계를 형성하는 집중 군집입니다."
    else:
        name = f"[{top_w[0]}] 단독 집중 클러스터"
        desc = f"'{top_w[0]}' 키워드를 중심으로 형성된 독립적 의미 노드입니다."

    return name, desc


def build_top50_cooccurrence_graph(
    doc_tokens: List[List[str]],
    top_n_keywords: int = 50,
    min_cooccurrence: int = 2,
    excluded_keywords: Optional[List[str]] = None,
) -> Tuple[nx.Graph, pd.DataFrame]:
    """상위 50개 키워드를 대상으로 동출현 행렬 및 NetworkX 가중치 그래프를 구축합니다."""
    excluded_set = set(excluded_keywords or [])

    word_counter = Counter()
    for tokens in doc_tokens:
        for t in tokens:
            if t not in excluded_set:
                word_counter[t] += 1

    target_words = {w for w, _ in word_counter.most_common(top_n_keywords)}

    pair_counter = Counter()
    for tokens in doc_tokens:
        unique_filtered = sorted(list(set(t for t in tokens if t in target_words)))
        for w1, w2 in combinations(unique_filtered, 2):
            pair_counter[(w1, w2)] += 1

    G = nx.Graph()
    for w in target_words:
        G.add_node(w, freq=word_counter[w])

    edge_rows = []
    for (w1, w2), weight in pair_counter.items():
        if weight >= min_cooccurrence:
            G.add_edge(w1, w2, weight=weight, distance=(1.0 / float(weight)))
            edge_rows.append({"단어1": w1, "단어2": w2, "동출현빈도": weight})

    edge_df = pd.DataFrame(edge_rows, columns=["단어1", "단어2", "동출현빈도"])
    if not edge_df.empty:
        edge_df = edge_df.sort_values(by="동출현빈도", ascending=False).reset_index(drop=True)
    return G, edge_df


def compute_centralities(G: nx.Graph) -> pd.DataFrame:
    """그래프의 3대 중심성(연결, 매개, 근접 중심성)을 계산하여 정렬된 데이터프레임으로 반환합니다."""
    if len(G.nodes) == 0:
        cols = ["순위", "키워드", "연결중심성", "매개중심성", "근접중심성", "연결노드수"]
        return pd.DataFrame(columns=cols)

    # 동출현 빈도(weight)가 높을수록 거리가 가깝도록 distance = 1 / weight 보장
    for u, v, d in G.edges(data=True):
        if "distance" not in d:
            w = float(d.get("weight", 1.0))
            d["distance"] = (1.0 / w) if w > 0 else 1.0

    deg_c = nx.degree_centrality(G)
    bet_c = nx.betweenness_centrality(G, weight="distance") if len(G.edges) > 0 else {n: 0.0 for n in G.nodes()}
    clo_c = nx.closeness_centrality(G)

    rows = []
    for node in G.nodes():
        rows.append({
            "키워드": node,
            "연결중심성": round(deg_c.get(node, 0.0), 4),
            "매개중심성": round(bet_c.get(node, 0.0), 4),
            "근접중심성": round(clo_c.get(node, 0.0), 4),
            "연결노드수": G.degree(node),
        })

    df = pd.DataFrame(rows).sort_values(by="연결중심성", ascending=False).reset_index(drop=True)
    df.insert(0, "순위", range(1, len(df) + 1))
    return df


def plot_full_spring_network(
    G: nx.Graph,
    title: str = "키워드 의미 연결망 전체 구조 (Spring Layout)",
) -> plt.Figure:
    """
    [시각화 1] 전체 Spring Layout 네트워크 그래프를 생성합니다.
    - 데이터 값 반영: 키워드 빈도 및 연결 중심성에 비례한 노드 크기 차등화 (400 ~ 2400)
    - 연결 강도 반영: 동출현 빈도에 비례한 선의 굵기(0.8 ~ 7.0px) 및 투명도 차등화
    """
    font_name = setup_korean_font()
    font_prop = get_font_properties()

    if len(G.nodes) == 0 or len(G.edges) == 0:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "표시할 네트워크 연결망이 없습니다.", ha="center", va="center", fontproperties=font_prop, fontsize=12)
        ax.axis("off")
        return fig

    fig, ax = plt.subplots(figsize=(10.5, 8.0), dpi=140)
    pos = nx.spring_layout(G, k=0.45, seed=42)

    # 데이터 분석값 기반 노드 크기 산출 (단어 빈도수 + 연결 차수 복합 가중치)
    node_freqs = [G.nodes[n].get("freq", 1) for n in G.nodes()]
    max_freq = max(node_freqs) if node_freqs else 1
    deg_dict = dict(G.degree())
    max_deg = max(deg_dict.values()) if deg_dict else 1

    node_sizes = []
    for n in G.nodes():
        f_ratio = G.nodes[n].get("freq", 1) / max_freq
        d_ratio = deg_dict.get(n, 1) / max_deg
        # 400 ~ 2500 스케일링
        size = 450 + (f_ratio * 0.5 + d_ratio * 0.5) * 2000
        node_sizes.append(size)

    # 연결 가중치에 따른 선 굵기 및 투명도 차등화
    weights = [G[u][v].get("weight", 1) for u, v in G.edges()]
    max_w = max(weights) if weights else 1
    edge_widths = [0.8 + ((w / max_w) ** 1.2) * 6.0 for w in weights]

    nx.draw_networkx_nodes(
        G, pos,
        node_size=node_sizes,
        node_color="#38BDF8",
        alpha=0.88,
        edgecolors="#0284C7",
        linewidths=1.3,
        ax=ax,
    )
    nx.draw_networkx_edges(
        G, pos,
        width=edge_widths,
        edge_color="#94A3B8",
        alpha=0.55,
        ax=ax,
    )

    labels = {n: n for n in G.nodes()}
    for node, (x, y) in pos.items():
        # 노드 크기에 맞춰 글자 크기 약간 차등
        node_idx = list(G.nodes()).index(node)
        sz = node_sizes[node_idx]
        font_sz = 9.0 if sz < 900 else (10.0 if sz < 1600 else 11.5)
        ax.text(x, y, labels[node], fontproperties=font_prop, fontsize=font_sz, weight="bold", ha="center", va="center", color="#0F172A")

    ax.set_title(title, fontproperties=font_prop, fontsize=14, weight="bold", pad=12)
    ax.margins(0.08)
    ax.axis("off")
    fig.tight_layout()

    return fig


def plot_cnm_subgraphs_grid(
    G: nx.Graph,
    communities: List[Set[str]],
    raw_corpus: Optional[List[str]] = None,
) -> Tuple[plt.Figure, pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """
    [시각화 2] CNM 군집별 세부 유도 서브그래프 그리드 및 심층 인사이트 매트릭스를 생성합니다.
    - [HUMANIZE-KOREAN & IMPECCABLE 적용]
    - 군집별 전략적 역할(중심 허브/매개 가교/전문 특화/신흥 주변) 자동 판정
    - 실제 원문 대표 문맥 발췌 (Exemplar Grounding)
    - 3차원 실무 전략 시사점(포지셔닝 ➔ 쟁점 역학 ➔ 실행 제언) 합성
    """
    font_name = setup_korean_font()
    font_prop = get_font_properties()
    palette = ["#EF4444", "#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4", "#84CC16"]

    valid_comms = [c for c in communities if len(c) >= 2]
    if not valid_comms:
        valid_comms = [c for c in communities if len(c) >= 1]

    if not valid_comms:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "유효한 군집이 없습니다.", ha="center", va="center", fontproperties=font_prop)
        ax.axis("off")
        return fig, pd.DataFrame(), {}

    num_comms = len(valid_comms)
    cols = 2 if num_comms <= 4 else 3
    rows = (num_comms + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.5 * rows), dpi=130, squeeze=False)
    summary_rows = []
    comm_insights_dict = {}

    # 군집별 중심성 점수 계산 (허브 및 브릿지 판정용)
    deg_centralities = nx.degree_centrality(G) if len(G.nodes) > 0 else {}
    bet_centralities = nx.betweenness_centrality(G, weight="distance") if len(G.nodes) > 0 and len(G.edges) > 0 else {}

    comm_deg_means = [np.mean([deg_centralities.get(w, 0.0) for w in comm]) for comm in valid_comms]
    comm_bet_means = [np.mean([bet_centralities.get(w, 0.0) for w in comm]) for comm in valid_comms]

    max_deg_idx = int(np.argmax(comm_deg_means)) if comm_deg_means else 0
    max_bet_idx = int(np.argmax(comm_bet_means)) if comm_bet_means else 0

    for idx, comm in enumerate(valid_comms):
        ax = axes[idx // cols, idx % cols]
        color = palette[idx % len(palette)]
        sub_G = G.subgraph(comm)

        sorted_words = sorted(list(comm), key=lambda w: sub_G.degree(w), reverse=True)
        total_freq = sum(G.nodes[w].get("freq", 1) for w in comm)

        # 1. 실제 대표 원문 문맥 발췌 (상위 3건)
        exemplars = extract_community_exemplars(raw_corpus or [], sorted_words, top_n=3)

        # 2. 역할 판정: 최대 연결 중심성 -> Hub, 최대 매개 중심성(허브 제외) -> Bridge
        is_hub = (idx == max_deg_idx)
        is_bridge = (idx == max_bet_idx and not is_hub)
        role_badge = "핵심 허브 (최고 연결중심성)" if is_hub else ("매개 가교 (최고 매개중심성)" if is_bridge else "전문 클러스터")

        # 3. 객관적 군집 구조 지표 산출 (내부 밀도, 타 군집 교차 연결 강도, 중심성 Top 키워드)
        internal_density = round(float(nx.density(sub_G)), 3) if len(sub_G.nodes()) >= 2 else 0.0
        comm_set = set(comm)
        cross_edges = 0
        cross_weight = 0
        for u in comm:
            for v in G.neighbors(u):
                if v not in comm_set:
                    cross_edges += 1
                    cross_weight += G[u][v].get("weight", 1)

        top_cent_words = [f"{w} ({deg_centralities.get(w, 0.0):.3f})" for w in sorted_words[:5]]
        auto_title = " · ".join(sorted_words[:3]) if sorted_words else f"군집 #{idx + 1}"

        insight = {
            "title": auto_title,
            "role_badge": role_badge,
            "top_words": sorted_words[:5],
            "top_centrality_words": top_cent_words,
            "word_count": len(comm),
            "total_freq": total_freq,
            "internal_density": internal_density,
            "cross_edges": cross_edges,
            "cross_weight": cross_weight,
            "exemplars": exemplars,
        }
        comm_insights_dict[idx + 1] = insight

        summary_rows.append({
            "군집 ID": f"군집 #{idx + 1}",
            "자동 추출 라벨": auto_title,
            "구조적 역할": role_badge,
            "중심성 Top 키워드": ", ".join(top_cent_words),
            "소속 단어수": len(comm),
            "총 출현빈도": f"{total_freq:,}회",
            "내부 연결 밀도": f"{internal_density:.3f}",
            "타 군집 연결(엣지/빈도)": f"{cross_edges}개 / {cross_weight:,}회",
        })

        if len(sub_G.edges()) > 0:
            sub_pos = nx.spring_layout(sub_G, seed=42)
            weights = [sub_G[u][v].get("weight", 1) for u, v in sub_G.edges()]
            max_w = max(weights) if weights else 1
            e_widths = [1.0 + ((w / max_w) ** 1.2) * 4.5 for w in weights]
            nx.draw_networkx_edges(sub_G, sub_pos, width=e_widths, edge_color="#CBD5E1", alpha=0.75, ax=ax)
        else:
            sub_pos = nx.circular_layout(sub_G)

        # 단어 빈도에 따른 노드 크기 차등화 (500 ~ 1300)
        sub_freqs = [G.nodes[n].get("freq", 1) for n in sub_G.nodes()]
        max_sub_f = max(sub_freqs) if sub_freqs else 1
        sub_node_sizes = [550 + (G.nodes[n].get("freq", 1) / max_sub_f) * 750 for n in sub_G.nodes()]

        nx.draw_networkx_nodes(
            sub_G, sub_pos,
            node_size=sub_node_sizes,
            node_color=color,
            alpha=0.88,
            edgecolors="#1E293B",
            linewidths=1.2,
            ax=ax,
        )

        for node, (x, y) in sub_pos.items():
            ax.text(x, y, node, fontproperties=font_prop, fontsize=9.0, weight="bold", ha="center", va="center", color="#FFFFFF")

        ax.set_title(f"군집 #{idx + 1}: {insight['title'][:16]} ({len(comm)}단어·{total_freq}회)", fontproperties=font_prop, fontsize=10.5, weight="bold", pad=8)
        ax.margins(0.15)
        ax.axis("off")

    for r in range(num_comms, rows * cols):
        axes[r // cols, r % cols].axis("off")

    fig.suptitle("CNM 군집별 세부 유도 서브그래프 (데이터 빈도 가중치 반영)", fontproperties=font_prop, fontsize=13.5, weight="bold", y=1.01)
    fig.tight_layout()

    return fig, pd.DataFrame(summary_rows), comm_insights_dict


def plot_community_meta_graph(
    G: nx.Graph,
    communities: List[Set[str]],
) -> plt.Figure:
    """
    [시각화 3] 군집 간 상호연결 메타 그래프 (Meta-Graph)
    - [폰트 깨짐 완전 해결]: edge 라벨 한글 폰트 명시 및 rotate=False 고정으로 뒤집힘 원천 차단
    - [원의 크기 차등화]: 군집 소속 단어수뿐만 아니라 '총 출현 빈도수'를 반영해 중요 군집 크기를 1,400 ~ 4,200으로 드라마틱하게 차등화
    - [선의 굵기 및 투명도 차등화]: 동출현 연결 강도에 따라 1.2px ~ 9.0px, 투명도 0.35 ~ 0.85로 시각적 위계 극대화
    - [선의 개수 및 스타일 차등화]: 핵심 연결선(상위)은 실선, 보조 연결선은 점선으로 구분
    - [여백 최적화]: 캔버스 가장자리 노드 잘림 방지 (scale=0.82, margins=0.22)
    """
    font_name = setup_korean_font()
    font_prop = get_font_properties()
    palette = ["#EF4444", "#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4", "#84CC16"]

    valid_comms = [c for c in communities if len(c) >= 1]
    if not valid_comms:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "메타 그래프를 생성할 군집이 없습니다.", ha="center", va="center", fontproperties=font_prop)
        ax.axis("off")
        return fig

    node_to_comm = {}
    comm_stats = []
    for c_id, comm in enumerate(valid_comms):
        for w in comm:
            node_to_comm[w] = c_id
        sorted_words = sorted(list(comm), key=lambda w: G.nodes[w].get("freq", 1), reverse=True)
        total_freq = sum(G.nodes[w].get("freq", 1) for w in comm)
        c_title, _ = generate_community_interpretation(sorted_words, comm_total_freq=total_freq)
        comm_stats.append({
            "id": c_id,
            "words": comm,
            "word_count": len(comm),
            "total_freq": total_freq,
            "title": c_title,
            "top_word": sorted_words[0] if sorted_words else "",
        })

    meta_G = nx.Graph()
    for stat in comm_stats:
        c_id = stat["id"]
        meta_G.add_node(
            c_id,
            word_count=stat["word_count"],
            total_freq=stat["total_freq"],
            title=stat["title"],
            top_word=stat["top_word"],
        )

    # 군집 간 동출현 연결 횟수 집계
    for u, v, data in G.edges(data=True):
        c_u = node_to_comm.get(u)
        c_v = node_to_comm.get(v)
        if c_u is not None and c_v is not None and c_u != c_v:
            w = data.get("weight", 1)
            if meta_G.has_edge(c_u, c_v):
                meta_G[c_u][c_v]["weight"] += w
            else:
                meta_G.add_edge(c_u, c_v, weight=w)

    fig, ax = plt.subplots(figsize=(8.8, 7.2), dpi=140)

    # 캔버스 경계선 잘림 방지를 위해 레이아웃 스케일을 0.80으로 축소 배치
    pos = nx.circular_layout(meta_G, scale=0.78)

    # 1. 데이터 분석값(단어수 + 총 출현빈도)에 따른 원의 크기(node_size) 계산
    max_freq = max(s["total_freq"] for s in comm_stats) if comm_stats else 1
    max_words = max(s["word_count"] for s in comm_stats) if comm_stats else 1

    node_sizes = []
    node_labels = {}
    for n in meta_G.nodes():
        node_data = meta_G.nodes[n]
        w_score = node_data["word_count"] / max_words
        f_score = node_data["total_freq"] / max_freq
        combined_score = (f_score * 0.65) + (w_score * 0.35)

        # 최소 1,500 ~ 최대 4,500 으로 시각적 차등을 극대화
        calc_size = 1500 + (combined_score ** 1.1) * 3000
        node_sizes.append(calc_size)

        # 노드 텍스트: 군집 ID, 대표 명칭, 통계치(단어수, 빈도수) 명확히 기재
        short_title = node_data["title"].replace(" 클러스터", "").replace(" 중심 연계망", "")
        if len(short_title) > 9:
            short_title = short_title[:8] + ".."
        label_text = f"군집 #{n + 1}\n[{short_title}]\n({node_data['word_count']}단어 | {node_data['total_freq']:,}회)"
        node_labels[n] = label_text

    node_colors = [palette[n % len(palette)] for n in meta_G.nodes()]

    # 2. 동출현 빈도에 따른 선의 굵기(edge_widths), 색상, 스타일 차등화
    edge_weights = [meta_G[u][v]["weight"] for u, v in meta_G.edges()]
    max_w = max(edge_weights) if edge_weights else 1
    min_w = min(edge_weights) if edge_weights else 0
    w_range = max_w - min_w if max_w > min_w else 1

    # 엣지 렌더링 (굵기 1.2px ~ 9.0px)
    for u, v, d in meta_G.edges(data=True):
        w = d["weight"]
        norm_w = (w - min_w) / w_range if w_range > 0 else 1.0
        width = 1.2 + (norm_w ** 1.3) * 7.8

        # 연결 강도에 따른 스타일 및 색상 차등화
        if norm_w >= 0.5:
            # 강한 연결: 굵은 실선, 짙은 슬레이트 색상
            e_color = "#334155"
            alpha = 0.85
            style = "solid"
        elif norm_w >= 0.2:
            # 중간 연결: 중간 실선
            e_color = "#64748B"
            alpha = 0.65
            style = "solid"
        else:
            # 약한 연결: 얇은 점선, 옅은 색상
            e_color = "#94A3B8"
            alpha = 0.45
            style = "dashed"

        nx.draw_networkx_edges(
            meta_G, pos,
            edgelist=[(u, v)],
            width=width,
            edge_color=e_color,
            alpha=alpha,
            style=style,
            ax=ax,
        )

    # 3. 노드 렌더링
    nx.draw_networkx_nodes(
        meta_G, pos,
        node_size=node_sizes,
        node_color=node_colors,
        alpha=0.92,
        edgecolors="#0F172A",
        linewidths=1.8,
        ax=ax,
    )

    # 4. 노드 텍스트 렌더링 (노드 크기에 비례한 글자 크기)
    for idx, (node, (x, y)) in enumerate(pos.items()):
        lbl = node_labels[node]
        n_size = node_sizes[idx]
        font_sz = 9.0 if n_size < 2200 else (10.0 if n_size < 3300 else 11.2)
        ax.text(
            x, y, lbl,
            fontproperties=font_prop,
            fontsize=font_sz,
            weight="bold",
            ha="center",
            va="center",
            color="#FFFFFF",
        )

    # 5. 엣지 라벨 렌더링 (폰트 깨짐 완전 해결 & rotate=False로 텍스트 뒤집힘 방지)
    for u, v, d in meta_G.edges(data=True):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        # 선의 중간 위치 계산
        mid_x = (x1 + x2) / 2.0
        mid_y = (y1 + y2) / 2.0

        weight_val = d["weight"]
        # 깨짐 없는 한글 "회" 명시
        label_text = f"{weight_val:,}회"

        # 둥근 모서리 박스 스타일
        bbox_style = dict(
            boxstyle="round,pad=0.32",
            facecolor="#FFFFFF",
            edgecolor="#64748B",
            linewidth=0.9,
            alpha=0.95,
        )

        ax.text(
            mid_x, mid_y,
            label_text,
            fontproperties=font_prop,
            fontsize=9.2,
            weight="bold",
            color="#1E293B",
            ha="center",
            va="center",
            rotation=0,  # 항상 수평 정자로 읽히도록 고정
            bbox=bbox_style,
            zorder=10,
        )

    # 캔버스 여백 넉넉히 설정 (노드가 원 밖으로 잘려나가지 않도록 24% 마진)
    ax.margins(0.24)
    ax.set_title(
        "CNM 군집 간 상호연결 메타 그래프 (총 빈도 및 상호 동출현 강도 반영)",
        fontproperties=font_prop,
        fontsize=13.5,
        weight="bold",
        pad=16,
    )
    ax.axis("off")
    fig.tight_layout()

    return fig


def build_interactive_network_plotly(
    G: nx.Graph,
    communities: Optional[List[Any]] = None,
    centrality_df: Optional[pd.DataFrame] = None,
) -> Optional[Any]:
    """
    Plotly를 이용해 마우스로 확대·드래그·호버 정보 확인이 가능한
    인터랙티브 의미 연결망 그래프를 생성합니다.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    if len(G.nodes) == 0:
        return None

    pos = nx.spring_layout(G, k=0.72, iterations=75, seed=42)

    # 노드별 군집 번호 매핑
    node_comm: Dict[str, int] = {}
    if communities:
        for idx, comm in enumerate(communities):
            for n in comm:
                node_comm[n] = idx + 1

    deg_cent = nx.degree_centrality(G)
    bet_cent = nx.betweenness_centrality(G, weight="distance") if len(G.edges) > 0 else {n: 0.0 for n in G.nodes}

    # 1. 엣지 트레이스
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.0, color="#CBD5E1"),
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    # 2. 군집별 노드 트레이스
    palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626", "#0891B2", "#4F46E5", "#BE123C"]
    comm_groups: Dict[int, List[str]] = {}
    for n in G.nodes():
        c_id = node_comm.get(n, 0)
        comm_groups.setdefault(c_id, []).append(n)

    max_freq = max((G.nodes[n].get("freq", 1) for n in G.nodes()), default=1)
    traces = [edge_trace]

    for c_id in sorted(comm_groups.keys()):
        nodes_in_c = comm_groups[c_id]
        nx_list, ny_list, sizes, texts, hovers = [], [], [], [], []
        for n in nodes_in_c:
            x, y = pos[n]
            nx_list.append(x)
            ny_list.append(y)
            f_val = G.nodes[n].get("freq", 1)
            sizes.append(16 + (f_val / max_freq) * 30)
            texts.append(n)
            neighbors = list(G.neighbors(n))[:5]
            hovers.append(
                f"<b>{n}</b><br>"
                f"소속 군집: {f'군집 #{c_id}' if c_id > 0 else '미분류'}<br>"
                f"출현 빈도: {f_val:,}회<br>"
                f"연결 중심성: {deg_cent.get(n, 0.0):.3f}<br>"
                f"매개 중심성: {bet_cent.get(n, 0.0):.3f}<br>"
                f"주요 연결어: {', '.join(neighbors) if neighbors else '-'}"
            )

        c_color = palette[(c_id - 1) % len(palette)] if c_id > 0 else "#64748B"
        traces.append(
            go.Scatter(
                x=nx_list,
                y=ny_list,
                mode="markers+text",
                name=f"군집 #{c_id}" if c_id > 0 else "기타",
                text=texts,
                textposition="top center",
                textfont=dict(size=11, color="#0F172A"),
                hoverinfo="text",
                hovertext=hovers,
                marker=dict(
                    size=sizes,
                    color=c_color,
                    line=dict(width=1.5, color="#FFFFFF"),
                    opacity=0.9,
                ),
            )
        )

    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title=dict(text="인터랙티브 의미 연결망 (마우스 확대 · 드래그 · 노드 호버)", font=dict(size=15, color="#0F172A")),
            showlegend=True,
            hovermode="closest",
            margin=dict(b=15, l=15, r=15, t=45),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="#F8FAFC",
            paper_bgcolor="#FFFFFF",
            height=560,
        ),
    )
    return fig


def run_full_network_analysis(
    doc_tokens: List[List[str]],
    top_n_keywords: int = 50,
    min_cooccurrence: int = 2,
    excluded_keywords: Optional[List[str]] = None,
    raw_corpus: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """동출현 상위 50개 기반 3대 중심성, 정적/인터랙티브 네트워크 및 객관적 군집 구조 지표를 반환합니다."""
    G, edge_df = build_top50_cooccurrence_graph(
        doc_tokens,
        top_n_keywords=top_n_keywords,
        min_cooccurrence=min_cooccurrence,
        excluded_keywords=excluded_keywords,
    )
    centrality_df = compute_centralities(G)
    fig_full = plot_full_spring_network(G)

    communities = []
    if len(G.nodes) > 0 and len(G.edges) > 0:
        communities = list(greedy_modularity_communities(G, weight="weight"))

    fig_subgrids, comm_summary_df, comm_insights_dict = plot_cnm_subgraphs_grid(
        G, communities, raw_corpus=raw_corpus
    )
    fig_meta = plot_community_meta_graph(G, communities)
    fig_interactive = build_interactive_network_plotly(G, communities, centrality_df)

    # 군집 간 교차 동출현 수치 기반 객관적 요약
    meta_insight_summary = ""
    if len(communities) >= 2:
        inter_comm_weights = []
        for i, c_a in enumerate(communities):
            for j, c_b in enumerate(communities):
                if i < j:
                    cross_weight = sum(G[u][v].get("weight", 1) for u in c_a for v in c_b if G.has_edge(u, v))
                    if cross_weight > 0:
                        inter_comm_weights.append((cross_weight, i + 1, j + 1))

        if inter_comm_weights:
            inter_comm_weights.sort(key=lambda x: x[0], reverse=True)
            top_w, t_a, t_b = inter_comm_weights[0]
            name_a = comm_insights_dict.get(t_a, {}).get("title", f"군집 #{t_a}")
            name_b = comm_insights_dict.get(t_b, {}).get("title", f"군집 #{t_b}")
            meta_insight_summary = (
                f"총 <b>{len(communities)}개 군집</b> 중 교차 동출현 빈도가 가장 높은 쌍은 "
                f"<b>군집 #{t_a} ({name_a})</b> ↔ <b>군집 #{t_b} ({name_b})</b>이며, "
                f"두 군집 간 총 <b>{top_w:,}회</b>의 상호 연결이 관찰되었습니다."
            )
        else:
            meta_insight_summary = f"총 {len(communities)}개 군집 간 교차 동출현 연결이 없는 독립 클러스터 구조입니다."

    return {
        "graph": G,
        "edge_df": edge_df,
        "centrality_df": centrality_df,
        "communities": communities,
        "comm_summary_df": comm_summary_df,
        "comm_insights": comm_insights_dict,
        "meta_insight_summary": meta_insight_summary,
        "fig_full": fig_full,
        "fig_subgrids": fig_subgrids,
        "fig_meta": fig_meta,
        "fig_interactive": fig_interactive,
    }
