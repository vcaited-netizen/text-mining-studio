"""
텍스트 마이닝 스튜디오 (text-mining-studio/app.py)

통합 한국어 텍스트 마이닝 및 시각화 Streamlit 웹 애플리케이션
- 사이드바: 데이터 업로드, 유형 A/B 분기, 전처리 설정
- Tab 1: 단어 빈도 & TF-IDF (도메인 보정 및 2종 워드클라우드)
- Tab 2: N-gram 연어 분석 (2, 3, 4-gram 자동 기본 산출)
- Tab 3: LDA 토픽 모델링 (최적 토픽 자동 결정 및 실무 심층 인사이트 리포트)
- Tab 4: 의미 연결망 & 군집 분석 (군집 명칭 및 구조적 맥락 리포트)
- Tab 5: 서식화 엑셀 리포트(I3 셀 차트 삽입) & 전체 차트 ZIP 다운로드
"""

import io
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# 코어 모듈 임포트
from modules.font_manager import setup_korean_font, get_font_properties
from modules.preprocessor import (
    load_file_content,
    detect_data_type,
    process_raw_text,
    parse_keyword_table,
    filter_and_rank_keywords,
    detect_synonym_candidates,
    HITLWorkflowRunner,
    KoreanNLPPreprocessor,
    SYNONYM_PRESETS,
    build_synonym_map_from_rules,
    get_stopword_preset,
    _KIWI_AVAILABLE,
)
from modules.freq_tfidf import (
    compute_tfidf,
    apply_domain_adjustments,
    generate_dual_wordclouds,
    plot_top100_horizontal_bars,
    plot_top100_pareto_curve,
    get_top100_concentration_summary,
)
from modules.ngram_analyzer import (
    extract_word_ngrams,
    plot_top_ngrams,
)
from modules.lda_analyzer import (
    find_optimal_k,
    run_optimal_lda,
)
from modules.network_analyzer import (
    run_full_network_analysis,
)
from modules.timeseries_analyzer import (
    detect_year_column,
    run_yearly_trend_analysis,
)
from modules.excel_exporter import (
    export_full_text_mining_report,
    create_charts_zip,
)
from modules.docx_exporter import (
    export_full_docx_report,
)


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 150) -> bytes:
    """Matplotlib Figure를 즉시 PNG bytes로 렌더링하고 메모리를 해제합니다."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def get_cached_preprocessor_res():
    """Kiwi 형태소 분석기 인스턴스를 앱 세션 전체에서 단 1회만 로드합니다."""
    from modules.preprocessor import get_korean_preprocessor
    return get_korean_preprocessor()


@st.cache_data(show_spinner=False)
def cached_load_data(file_bytes_or_path, filename: str):
    """업로드된 파일 바이트 또는 샘플 경로를 캐싱하여 반복 읽기를 방지합니다."""
    if isinstance(file_bytes_or_path, bytes):
        return load_file_content(io.BytesIO(file_bytes_or_path), filename)
    return load_file_content(file_bytes_or_path, filename)


@st.cache_data(show_spinner=False)
def cached_process_raw_text(
    file_key: str,
    raw_content,
    text_column,
    min_length: int,
    stopwords_tuple: tuple,
    synonym_items_tuple: tuple,
    clean_noise_toggle: bool,
    filter_max_df: bool,
    compound_mode: str,
    core_terms_tuple: tuple,
    normalize_spacing: bool,
):
    """전처리 파라미터 조합별로 Kiwi 형태소 분석 결과를 캐싱해 재실행 시 즉시 응답합니다."""
    _ = get_cached_preprocessor_res()
    return process_raw_text(
        raw_content,
        text_column=text_column,
        min_length=min_length,
        stopwords=set(stopwords_tuple),
        replacement_map=dict(synonym_items_tuple),
        auto_normalize=False,
        strip_structural_noise=clean_noise_toggle,
        apply_df_filter=filter_max_df,
        compound_mode=compound_mode,
        core_terms=set(core_terms_tuple),
        normalize_spacing=normalize_spacing,
        override_stopwords=True,
        return_details=True,
    )

# 1. 페이지 레이아웃 및 폰트 설정
st.set_page_config(
    page_title="글맥 인사이트 - 한국어 텍스트 분석 플랫폼",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

font_name = setup_korean_font()
font_prop = get_font_properties()

# UI 스타일 CSS (모던 인텔리전스 스튜디오 디자인 시스템 - 100% 오프라인 로컬 폰트 스택)
st.markdown(
"""
<style>
html, body, [class*="css"] {
    font-family: 'Pretendard', 'SUIT', 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif;
}
.stApp {
    background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%);
}
.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1480px;
}
/* 좌측 기본 사이드바 완전 숨김 (우측 컨트롤 패널로 통합) */
section[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none !important;
}
/* 우측 컨트롤 패널 헤더 */
.ctrl-panel-header {
    background: linear-gradient(135deg, #1E293B 0%, #312E81 100%);
    color: #FFFFFF;
    padding: 14px 18px;
    border-radius: 12px;
    margin-bottom: 14px;
    box-shadow: 0 4px 12px rgba(30, 41, 59, 0.16);
}
.ctrl-panel-title {
    font-size: 1.05rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.01em;
}
.ctrl-panel-sub {
    font-size: 0.78rem;
    color: #CBD5E1;
    margin-top: 2px;
}
/* 힙한 히어로 배너 */
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 55%, #312E81 100%);
    border-radius: 18px;
    padding: 26px 32px;
    margin-bottom: 22px;
    color: #FFFFFF;
    box-shadow: 0 12px 30px -10px rgba(30, 27, 75, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.08);
    position: relative;
    overflow: hidden;
}
.hero-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 8px;
}
.hero-badge-live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6EE7B7;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
    letter-spacing: 0.02em;
}
.hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0;
    color: #FFFFFF;
    line-height: 1.25;
}
.hero-subtitle {
    font-size: 0.96rem;
    color: #CBD5E1;
    margin-top: 6px;
    margin-bottom: 14px;
    line-height: 1.5;
}
.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #E2E8F0;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 4px 11px;
    border-radius: 8px;
}
/* 세그먼트 캡슐형 탭 바 */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: #EEF2F6;
    padding: 6px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
}
.stTabs [data-baseweb="tab"] {
    height: 42px;
    border-radius: 10px;
    padding: 0 16px;
    font-weight: 600;
    font-size: 0.9rem;
    color: #475569;
    background-color: transparent;
    border: none !important;
    transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #0F172A;
    background-color: rgba(255, 255, 255, 0.65);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
/* 메트릭 KPI 카드 */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 14px 18px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
}
/* Primary CTA 버튼 */
button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3) !important;
    transition: all 0.2s ease !important;
}
button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.45) !important;
    transform: translateY(-1px);
}
button[kind="secondary"] {
    border-radius: 10px !important;
    border: 1px solid #CBD5E1 !important;
    font-weight: 600 !important;
}
/* 사이드바 톤 정돈 */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
/* 온보딩 / 기능 카드 */
.glass-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.step-num {
    display: inline-block;
    background: #EEF2FF;
    color: #4F46E5;
    font-weight: 800;
    font-size: 0.78rem;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
}
.card-head {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 6px;
}
.card-desc {
    font-size: 0.88rem;
    color: #475569;
    line-height: 1.55;
}
.ready-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 100%);
    border: 1.5px solid #BAE6FD;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 16px;
    box-shadow: 0 6px 20px rgba(2, 132, 199, 0.08);
}
.summary-box {
    background: linear-gradient(135deg, #EFF6FF 0%, #F5F3FF 100%);
    border-left: 4px solid #4F46E5;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 16px;
    font-size: 0.94rem;
    color: #1E293B;
    line-height: 1.65;
}
.warning-box {
    background-color: #FFFBEB;
    border-left: 4px solid #F59E0B;
    padding: 12px 16px;
    border-radius: 8px;
    margin-bottom: 12px;
    color: #92400E;
}
.export-box {
    background: linear-gradient(135deg, #F0FDF4 0%, #ECFDF5 100%);
    border: 1px solid #86EFAC;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 18px;
}
</style>
""",
unsafe_allow_html=True,
)

st.markdown(
"""
<div class="hero-banner">
<div class="hero-top-row">
<span class="hero-title">🔬 글맥 인사이트</span>
<span class="hero-badge-live">● AI 오토파일럿 · 로컬 오프라인 보안</span>
</div>
<div class="hero-subtitle">문맥의 결을 읽고 숨은 맥락을 캐내는 차세대 한국어 텍스트 마이닝 & 전략 인사이트 스튜디오</div>
<div class="hero-pills">
<span class="hero-pill">✨ 스마트 노이즈 필터링</span>
<span class="hero-pill">📊 빈도 · TF-IDF · TOP 100</span>
<span class="hero-pill">🔗 N-gram 연어 탐색</span>
<span class="hero-pill">🧠 최적 LDA 토픽 모델링</span>
<span class="hero-pill">🕸️ 의미 연결망 · 군집 전략</span>
</div>
</div>
""",
unsafe_allow_html=True,
)

# 2. 세션 상태 관리
if "sample_selected" not in st.session_state:
    st.session_state.sample_selected = None
if "report_data" not in st.session_state:
    st.session_state.report_data = {}
if "report_charts" not in st.session_state:
    st.session_state.report_charts = {}
if "all_generated_charts" not in st.session_state:
    st.session_state.all_generated_charts = {}
if "domain_weights" not in st.session_state:
    st.session_state.domain_weights = {}

# LDA 단일 최적 분석 세션 상태
if "lda_optimal_res" not in st.session_state:
    st.session_state.lda_optimal_res = None
if "lda_optimal_k" not in st.session_state:
    st.session_state.lda_optimal_k = None

# 네트워크 분석 세션 상태
if "network_results" not in st.session_state:
    st.session_state.network_results = None

# HITL 어휘 통합(치환) 및 동의어 프리셋 세션 상태 (기본값: 사용 안 함)
if "approved_synonym_map" not in st.session_state:
    st.session_state.approved_synonym_map = {}
if "synonym_preset_selected" not in st.session_state:
    st.session_state.synonym_preset_selected = "없음 (원문 유지)"
if "synonym_rules" not in st.session_state:
    st.session_state.synonym_rules = []

# 분석 실행 여부 상태 관리
if "analysis_started" not in st.session_state:
    st.session_state.analysis_started = False
if "last_file_key" not in st.session_state:
    st.session_state.last_file_key = None
if "last_param_signature" not in st.session_state:
    st.session_state.last_param_signature = None

# ==========================================
# 3. 2-Column Studio 레이아웃 (좌측 메인 캔버스 + 우측 데이터·전처리 컨트롤)
# ==========================================
main_col, ctrl_col = st.columns([2.65, 1.0], gap="large")

with ctrl_col:
    with st.container(border=True):
        st.markdown(
"""
<div class="ctrl-panel-header">
<div class="ctrl-panel-title">🎛️ 데이터 &amp; 전처리 컨트롤</div>
<div class="ctrl-panel-sub">파일을 올리고 분석 조건을 설정한 뒤 실행하세요</div>
</div>
""",
unsafe_allow_html=True,
        )

        st.markdown("##### 📂 데이터 파일 관리")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            if st.button("📄 샘플 A (원문)", use_container_width=True, key="btn_ctrl_sample_a"):
                st.session_state.sample_selected = "sample_raw_text.txt"
        with col_s2:
            if st.button("📊 샘플 B (키워드)", use_container_width=True, key="btn_ctrl_sample_b"):
                st.session_state.sample_selected = "sample_keyword_table.csv"

        uploaded_file = st.file_uploader(
            "데이터 파일 업로드 (.txt, .csv, .xlsx, .xls)",
            type=["txt", "csv", "xlsx", "xls"],
            help="분석할 원문 텍스트 또는 집계된 키워드 표 파일을 업로드하세요.",
        )

        current_file = None
        current_filename = None

        if uploaded_file is not None:
            current_file = uploaded_file
            current_filename = uploaded_file.name
            st.session_state.sample_selected = None
            file_key = f"upload_{uploaded_file.name}_{uploaded_file.size}"
        elif st.session_state.sample_selected:
            sample_path = Path(__file__).parent / "sample_data" / st.session_state.sample_selected
            if sample_path.exists():
                current_file = str(sample_path)
                current_filename = st.session_state.sample_selected
                st.info(f"💡 샘플 로드됨: `{current_filename}`")
                file_key = f"sample_{current_filename}"
            else:
                file_key = None
        else:
            file_key = None

        if file_key != st.session_state.last_file_key:
            st.session_state.last_file_key = file_key
            st.session_state.analysis_started = False
            st.session_state.report_data = {}
            st.session_state.report_charts = {}
            st.session_state.all_generated_charts = {}
            st.session_state.domain_weights = {}
            st.session_state.lda_optimal_res = None
            st.session_state.lda_optimal_k = None
            st.session_state.network_results = None
            st.session_state.approved_synonym_map = {}

        raw_content = None
        active_type = "type_a"
        selected_col = None

        st.markdown("---")
        st.markdown("##### ⚙️ 전처리 파라미터")

        type_mode = st.radio(
            "데이터 유형",
            options=["자동 감지 (Auto)", "유형 A (원문 텍스트)", "유형 B (키워드 빈도표)"],
            index=0,
        )

        if current_file is not None:
            try:
                if uploaded_file is not None:
                    raw_content = cached_load_data(uploaded_file.getvalue(), current_filename)
                else:
                    raw_content = cached_load_data(current_file, current_filename)
                detected_type = detect_data_type(raw_content)

                if type_mode == "유형 A (원문 텍스트)":
                    active_type = "type_a"
                elif type_mode == "유형 B (키워드 빈도표)":
                    active_type = "type_b"
                else:
                    active_type = detected_type

                if isinstance(raw_content, pd.DataFrame) and active_type == "type_a":
                    if len(raw_content.columns) > 1:
                        cols_list = list(raw_content.columns)
                        text_hints = ["제목", "논문명", "국문", "초록", "본문", "내용", "원문", "텍스트", "title", "abstract", "content", "body", "text"]
                        default_col_idx = None
                        for idx_c, col_name in enumerate(cols_list):
                            if any(h in str(col_name).lower() for h in text_hints):
                                default_col_idx = idx_c
                                break
                        if default_col_idx is None:
                            best_len = -1.0
                            best_idx = 0
                            for idx_c, col_name in enumerate(cols_list):
                                if pd.api.types.is_string_dtype(raw_content[col_name]) or raw_content[col_name].dtype == "object":
                                    avg_l = raw_content[col_name].dropna().astype(str).str.len().mean()
                                    if pd.notna(avg_l) and avg_l > best_len:
                                        best_len = float(avg_l)
                                        best_idx = idx_c
                            default_col_idx = best_idx
                        selected_col = st.selectbox("분석 대상 텍스트 컬럼", cols_list, index=default_col_idx)
            except Exception as e:
                st.error(f"데이터 파일을 읽는 중 오류가 발생했습니다: {e}")
                current_file = None

        min_k = st.slider("최소 빈도수 (k)", min_value=1, max_value=30, value=2, step=1)
        exclude_top_1 = st.checkbox("1위 최빈 키워드 제외", value=False, help="너무 포괄적인 대표 주제어(예: '교육')를 제외하고 세부 담론을 확인합니다.")
        min_length = st.slider("최소 단어 길이", min_value=1, max_value=5, value=2)

        with st.expander("🧩 복합명사 분리 & 띄어쓰기 정규화", expanded=False):
            compound_mode_label = st.radio(
                "복합명사 처리 방식",
                options=["의미 단위 분리 (권장)", "원형 복합명사 유지", "형태소 최소 단위 분리"],
                index=0,
                help="예: '기초학력미달', '기초학력보장정책'에서 핵심어 '기초학력'을 분리 보존하여 빈도 분산을 방지합니다.",
            )
            compound_mode_map = {
                "의미 단위 분리 (권장)": "semantic",
                "원형 복합명사 유지": "combine",
                "형태소 최소 단위 분리": "split",
            }
            compound_mode = compound_mode_map[compound_mode_label]

            normalize_spacing = st.checkbox(
                "띄어쓰기 변형 정규화 ('기초 학력' → '기초학력')",
                value=True,
                help="동일 의미의 띄어쓰기 변형을 하나로 통합합니다.",
            )
            core_terms_text = st.text_input(
                "핵심 복합어 직접 지정 (쉼표 구분)",
                value="",
                placeholder="예: 기초학력, 고교학점제",
                help="긴 복합어 안에 포함되어 있을 때 반드시 온전한 한 단어로 분리·보존할 핵심어를 입력하세요.",
            )
            core_terms_set = {w.strip() for w in core_terms_text.replace("\n", ",").split(",") if w.strip()}

        with st.expander("🔤 동의어 치환 사전 (기본: 사용 안 함)", expanded=False):
            synonym_preset = st.selectbox(
                "동의어 사전 프리셋",
                options=["없음 (원문 유지)", "교육·학술", "IT·비즈니스", "사용자 직접 편집"],
                index=0,
                help="기본값은 원문 유지(치환 없음)입니다. 필요 시 프리셋을 선택하고 개별 규칙을 켜고 끌 수 있습니다.",
            )
            if synonym_preset != st.session_state.synonym_preset_selected:
                st.session_state.synonym_preset_selected = synonym_preset
                if synonym_preset == "사용자 직접 편집":
                    if not st.session_state.synonym_rules:
                        st.session_state.synonym_rules = [{"사용": True, "원래단어": "", "치환단어": "", "설명": "직접 입력"}]
                else:
                    st.session_state.synonym_rules = [dict(r) for r in SYNONYM_PRESETS.get(synonym_preset, [])]

            active_synonym_map = {}
            if synonym_preset != "없음 (원문 유지)":
                st.caption("체크박스로 치환 규칙을 켜거나 끌 수 있으며, **정확히 일치하는 토큰**만 치환됩니다.")
                rules_df = pd.DataFrame(st.session_state.synonym_rules or [{"사용": True, "원래단어": "", "치환단어": "", "설명": ""}])
                edited_rules_df = st.data_editor(
                    rules_df,
                    use_container_width=True,
                    num_rows="dynamic",
                    hide_index=True,
                    column_config={
                        "사용": st.column_config.CheckboxColumn("사용", default=True, width="small"),
                        "원래단어": st.column_config.TextColumn("원래단어", width="medium"),
                        "치환단어": st.column_config.TextColumn("치환단어", width="medium"),
                        "설명": st.column_config.TextColumn("설명", width="large"),
                    },
                    key="synonym_rules_editor",
                )
                st.session_state.synonym_rules = edited_rules_df.to_dict("records")
                active_synonym_map = build_synonym_map_from_rules(st.session_state.synonym_rules)
            else:
                st.caption("현재 원문 어휘를 있는 그대로 유지합니다.")

            for k_hitl, v_hitl in st.session_state.approved_synonym_map.items():
                if k_hitl not in active_synonym_map:
                    active_synonym_map[k_hitl] = v_hitl

        with st.expander("🚫 불용어 프리셋 & 제외 단어", expanded=False):
            stopword_preset = st.selectbox(
                "불용어 프리셋",
                options=["기본 한국어 불용어", "학술·논문용 불용어", "사용 안 함 (직접 입력만)"],
                index=0,
                help="선택한 프리셋의 불용어는 TF-IDF, N-gram, LDA, 네트워크 전체에 일괄 선적용됩니다.",
            )
            if stopword_preset == "학술·논문용 불용어":
                st.caption("포함 예시: 분석, 연구, 탐색, 영향, 사례, 방안, 중심, 고찰, 실태, 효과, 인식, 비교, 현황, 모형...")
            elif stopword_preset == "기본 한국어 불용어":
                st.caption("포함 예시: 것, 수, 등, 경우, 때문, 관련, 통해, 대한, 위해, 정도, 내용, 부분...")

            stopwords_add_text = st.text_area(
                "추가 불용어 (쉼표/줄바꿈 구분)",
                value="",
                placeholder="예: 도입, 활용, 학생",
            )
            stopwords_keep_text = st.text_input(
                "예외 살릴 단어 (제외 안 함)",
                value="",
                placeholder="예: 효과, 모형",
            )

            preset_sw_set = get_stopword_preset(stopword_preset)
            add_sw_set = {w.strip() for w in stopwords_add_text.replace("\n", ",").split(",") if w.strip()}
            keep_sw_set = {w.strip() for w in stopwords_keep_text.replace("\n", ",").split(",") if w.strip()}
            stopwords_set = (preset_sw_set | add_sw_set) - keep_sw_set

        with st.expander("🛡️ 스마트 노이즈 필터링", expanded=False):
            clean_noise_toggle = st.checkbox(
                "구조적 잡음 소거 (URL, 이메일, 날짜, 바이라인)",
                value=True,
                help="웹 링크, 이메일 주소, 기자명, 날짜/시간 포맷 등 문서 구조적 잡음을 자동 제거합니다.",
            )
            filter_max_df = st.checkbox(
                "초고빈도 배경어 자동 컷 (85% 이상 출현)",
                value=False,
                help="기본값 꺼짐(False): 특정 검색어로 수집한 논문 데이터에서는 검색 핵심어 자체가 85% 이상 등장할 수 있으므로 필요 시에만 켜세요.",
            )

        param_signature = (
            file_key,
            active_type,
            selected_col,
            min_k,
            exclude_top_1,
            min_length,
            clean_noise_toggle,
            filter_max_df,
            compound_mode,
            normalize_spacing,
            tuple(sorted(core_terms_set)),
            tuple(sorted(active_synonym_map.items())),
            tuple(sorted(stopwords_set)),
        )
        if st.session_state.last_param_signature is not None and param_signature != st.session_state.last_param_signature:
            st.session_state.lda_optimal_res = None
            st.session_state.lda_optimal_k = None
            st.session_state.network_results = None
            st.session_state.all_generated_charts = {}
            st.session_state.report_charts = {}
        st.session_state.last_param_signature = param_signature

        st.markdown("---")
        if st.button("🔍 분석", type="primary", use_container_width=True, key="btn_ctrl_analyze"):
            st.session_state.analysis_started = True
            st.session_state.lda_optimal_res = None
            st.session_state.lda_optimal_k = None
            st.session_state.network_results = None

# ==========================================
# 4. 좌측 메인 분석 캔버스
# ==========================================
with main_col:
    if current_file is None:
        st.markdown("#### 👋 환영합니다! 3단계로 텍스트 속 핵심 맥락을 발견하세요")
        w_col1, w_col2, w_col3 = st.columns(3)
        with w_col1:
            st.markdown(
"""
<div class="glass-card">
<div class="step-num">STEP 01</div>
<div class="card-head">📂 데이터 불러오기</div>
<div class="card-desc">우측 컨트롤 패널에서 <b>.txt, .csv, .xlsx</b> 파일을 업로드하거나, 아래 버튼으로 샘플 데이터를 바로 열어보세요.</div>
</div>
""",
unsafe_allow_html=True,
            )
        with w_col2:
            st.markdown(
"""
<div class="glass-card">
<div class="step-num">STEP 02</div>
<div class="card-head">⚙️ 스마트 정제 &amp; 분석</div>
<div class="card-desc">우측 패널에서 복합명사·불용어·동의어 옵션을 확인한 뒤, <b>🔍 분석</b> 단추를 눌러 형태소 분석을 시작합니다.</div>
</div>
""",
unsafe_allow_html=True,
            )
        with w_col3:
            st.markdown(
"""
<div class="glass-card">
<div class="step-num">STEP 03</div>
<div class="card-head">📑 인사이트 &amp; 원클릭 리포트</div>
<div class="card-desc">고대비 워드클라우드, TOP 100 랭킹, 토픽·군집 분석과 <b>한글(HWP) 호환 보고서·엑셀</b>을 다운로드하세요.</div>
</div>
""",
unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("#### ⚡ 원클릭 빠른 체험 (샘플 데이터 바로 열기)")
        q_col1, q_col2, q_col3 = st.columns([1.2, 1.2, 2.0])
        with q_col1:
            if st.button("📄 샘플 A (원문 텍스트) 불러오기", use_container_width=True, type="primary", key="btn_hero_sample_a"):
                st.session_state.sample_selected = "sample_raw_text.txt"
                st.rerun()
        with q_col2:
            if st.button("📊 샘플 B (키워드 빈도표) 불러오기", use_container_width=True, key="btn_hero_sample_b"):
                st.session_state.sample_selected = "sample_keyword_table.csv"
                st.rerun()
        with q_col3:
            st.caption("👉 또는 우측 **데이터 파일 관리** 패널에 문서를 드래그 앤 드롭하세요.")

        st.stop()

    if not st.session_state.analysis_started:
        type_label = "유형 A (원문 텍스트 · Kiwi 형태소 분석)" if active_type == "type_a" else "유형 B (키워드 빈도표)"
        noise_status = "구조적 잡음 + 85% 배경어 컷" if (clean_noise_toggle and filter_max_df) else ("구조적 잡음 소거" if clean_noise_toggle else "사용자 맞춤")
        st.markdown(
f"""
<div class="ready-card">
<div class="step-num" style="background:#DBEAFE; color:#1D4ED8;">READY TO ANALYZE</div>
<div class="card-head" style="font-size:1.25rem;">📂 {current_filename}</div>
<div class="card-desc" style="margin-top:6px;">
• <b>감지된 데이터 유형</b>: {type_label}<br>
• <b>설정된 필터 조건</b>: 최소 빈도 {min_k}회 이상 · 최소 글자 {min_length}자 · 노이즈 필터링 {noise_status}<br>
우측 컨트롤 패널에서 세부 파라미터를 조정한 뒤 아래 <b>🔍 분석 시작하기</b> 버튼을 눌러주세요.
</div>
</div>
""",
unsafe_allow_html=True,
        )
        if st.button("🔍 분석 시작하기", type="primary", key="btn_main_analyze"):
            st.session_state.analysis_started = True
            st.rerun()
        st.stop()
    prep_details: dict = {"removed_stopwords": {}, "outlier_stops": [], "applied_synonyms": {}, "auto_core_terms_count": 0}
    aligned_raw_docs: list = []

    try:
        with st.spinner("형태소 분석 및 텍스트 마이닝을 처리하고 있습니다..."):
            if active_type == "type_a":
                if not _KIWI_AVAILABLE:
                    st.error("Kiwi 형태소 분석기(kiwipiepy)가 필요합니다.")
                    st.stop()
                word_counter, doc_tokens, aligned_raw_docs, prep_details = cached_process_raw_text(
                    file_key=str(file_key),
                    raw_content=raw_content,
                    text_column=selected_col,
                    min_length=min_length,
                    stopwords_tuple=tuple(sorted(stopwords_set)),
                    synonym_items_tuple=tuple(sorted(active_synonym_map.items())),
                    clean_noise_toggle=clean_noise_toggle,
                    filter_max_df=filter_max_df,
                    compound_mode=compound_mode,
                    core_terms_tuple=tuple(sorted(core_terms_set)),
                    normalize_spacing=normalize_spacing,
                )
            else:
                word_counter, doc_tokens = parse_keyword_table(
                    raw_content if isinstance(raw_content, pd.DataFrame) else pd.read_csv(io.StringIO(raw_content)),
                    min_length=min_length,
                    stopwords=stopwords_set,
                    replacement_map=active_synonym_map,
                    normalize_spacing=normalize_spacing,
                )
                aligned_raw_docs = [" ".join(toks) for toks in doc_tokens]

            freq_df, meta = filter_and_rank_keywords(
                word_counter,
                min_frequency=min_k,
                exclude_top_one=exclude_top_1,
            )

    except Exception as e:
        st.error(f"데이터 전처리 중 오류가 발생했습니다: {e}")
        st.stop()

    # 상단 코퍼스 요약 KPI 대시보드 바
    top1_word = str(freq_df.iloc[0]["키워드"]) if not freq_df.empty else "-"
    top1_cnt = int(freq_df.iloc[0]["빈도수"]) if not freq_df.empty else 0
    total_freq_sum = int(freq_df["빈도수"].sum()) if not freq_df.empty else 0

    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    with kpi_c1:
        st.metric("분석 문서 · 단위 수", f"{len(doc_tokens):,}건", current_filename[:22])
    with kpi_c2:
        st.metric("정제된 고유 키워드", f"{len(freq_df):,}개", f"최소 빈도 {min_k}회 이상")
    with kpi_c3:
        st.metric("총 유효 출현 빈도", f"{total_freq_sum:,}회", "노이즈 필터링 완료")
    with kpi_c4:
        st.metric("최상위 핵심 키워드", top1_word, f"{top1_cnt:,}회 출현")

    # 전처리 투명성 요약 패널 ("무엇이 제거·치환되었는가")
    with st.expander("🔍 전처리 투명성 리포트 (제거된 불용어 · 85% 배경어 컷 · 동의어 치환 내역)", expanded=False):
        tp_c1, tp_c2, tp_c3 = st.columns(3)
        with tp_c1:
            rem_sw = prep_details.get("removed_stopwords", {})
            if rem_sw:
                top_rem = rem_sw.most_common(10) if hasattr(rem_sw, "most_common") else sorted(rem_sw.items(), key=lambda x: x[1], reverse=True)[:10]
                st.markdown("**🚫 제거된 불용어 Top 10**")
                st.caption(", ".join([f"`{w}`({c}회)" for w, c in top_rem]))
            else:
                st.markdown("**🚫 제거된 불용어**")
                st.caption("제거된 불용어 없음")
        with tp_c2:
            outliers = prep_details.get("outlier_stops", [])
            st.markdown("**✂️ 85% 초고빈도 자동 컷**")
            if filter_max_df and outliers:
                st.warning(f"자동 제외됨: {', '.join([f'`{w}`' for w in outliers])}")
            elif filter_max_df:
                st.caption("85% 초과 출현 단어 없음")
            else:
                st.caption("비활성화됨 (검색 주제어 보존 모드)")
        with tp_c3:
            syn_applied = prep_details.get("applied_synonyms", {})
            st.markdown("**🔤 동의어 치환 적용 내역**")
            if syn_applied:
                top_syn = syn_applied.most_common(8) if hasattr(syn_applied, "most_common") else list(syn_applied.items())[:8]
                st.caption(", ".join([f"`{k}`({c}회)" for k, c in top_syn]))
            else:
                st.caption("원문 유지 (치환 0건)")

    st.write("")

    # ==========================================
    # 5. 메인 탭 인터페이스
    # ==========================================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 빈도 · TF-IDF",
        "🔗 연어 (2·3·4-gram)",
        "🧠 토픽 · 인사이트",
        "🕸️ 의미 연결망 · 군집",
        "📅 시계열 트렌드",
        "📑 리포트 · 내보내기",
    ])

    # ------------------------------------------
    # Tab 1: 빈도, TF-IDF, 도메인 보정, 워드클라우드
    # ------------------------------------------
    with tab1:
        st.subheader("📊 핵심 단어 빈도 및 TF-IDF 가중치 분석")

        # ------------------------------------------
        # AI 오토파일럿 & 미세 조정 (HITL) 패널
        # ------------------------------------------
        if active_type == "type_a":
            # 현재 적용된 전처리 파이프라인 상태 요약 배너
            syn_desc = f"동의어 치환: <b>{synonym_preset}</b> ({len(active_synonym_map)}개 규칙)" if active_synonym_map else "동의어 치환: <b>사용 안 함 (원문 유지)</b>"
            st.markdown(
    f"""
    <div style="background-color:#F0FDF4; border:1px solid #BBF7D0; border-radius:10px; padding:11px 16px; font-size:0.88rem; color:#166534; margin-bottom:14px;">
    ✨ <b>[전처리 파이프라인 적용됨]</b> {syn_desc} · 복합명사: <b>{compound_mode_label}</b> · 불용어: <b>{stopword_preset}</b> ({len(stopwords_set)}개 제외)
    </div>
    """,
    unsafe_allow_html=True,
            )

            # 2. 원문 텍스트 문자열 확보
            full_text_str = None
            if isinstance(raw_content, str):
                full_text_str = raw_content
            elif isinstance(raw_content, pd.DataFrame):
                col_target = selected_col if selected_col and selected_col in raw_content.columns else raw_content.columns[0]
                full_text_str = "\n".join(raw_content[col_target].dropna().astype(str))

            # 3. 확신도 95% 이상의 핵심 선택지만 엄선 (최대 2~3건 이내)
            synonym_candidates = detect_synonym_candidates(
                list(word_counter.keys()),
                raw_text=full_text_str,
                max_suggestions=3,
            )

            # 기본적으로 접어두어(expanded=False) 사용자의 분석 흐름을 방해하지 않음
            if synonym_candidates or st.session_state.approved_synonym_map:
                with st.expander("⚙️ 고급 어휘 미세 조정 (전문가 선택 사항)", expanded=False):
                    if st.session_state.approved_synonym_map:
                        st.info(f"현재 사용자 추가 수렴 규칙 {len(st.session_state.approved_synonym_map)}건 적용 중")
                        if st.button("🔄 사용자 추가 규칙 초기화", key="btn_reset_hitl"):
                            st.session_state.approved_synonym_map = {}
                            st.session_state.network_results = None
                            st.session_state.lda_optimal_res = None
                            st.rerun()

                    if synonym_candidates:
                        st.write("필요한 경우에만 아래 유의어 수렴을 선택하여 적용할 수 있습니다:")
                        rule_checks = []
                        for idx, cand in enumerate(synonym_candidates):
                            v_str = ", ".join(cand["variants"])
                            c_form = cand["canonical_form"]
                            reason = cand["reason"]
                            if st.checkbox(f"**{v_str}** ➔ **`{c_form}`**  *({reason})*", value=True, key=f"hitl_rule_{idx}_{c_form}"):
                                rule_checks.append(cand)

                        if st.button("🚀 선택 규칙 적용", type="primary", key="btn_apply_hitl"):
                            runner = HITLWorkflowRunner()
                            res_st = runner.resume_with_decision("manual", rule_checks)
                            st.session_state.approved_synonym_map = res_st["final_output"]["replacement_map"]
                            st.session_state.network_results = None
                            st.session_state.lda_optimal_res = None
                            st.rerun()

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            total_tok = meta.get("total_tokens") or meta.get("total_token_count", 0)
            st.metric("총 추출 단어 수", f"{total_tok:,} 개")
        with m2:
            uniq_w = meta.get("unique_words") or meta.get("total_unique_words", 0)
            st.metric("고유 어휘 수", f"{uniq_w:,} 종")
        with m3:
            filt_w = meta.get("filtered_unique_words", 0)
            st.metric(f"필터 후 키워드 (≥ {min_k})", f"{filt_w:,} 종")
        with m4:
            top_info = meta.get("top_one_info")
            if top_info:
                stat = "제외됨" if meta.get("is_top_one_excluded") else "포함됨"
                st.metric("1위 최빈 키워드", f"'{top_info['keyword']}' ({top_info['count']}회)", delta=stat, delta_color="off" if meta.get("is_top_one_excluded") else "normal")

        st.markdown("---")

        excluded_list = [meta["top_one_info"]["keyword"]] if meta.get("is_top_one_excluded") and meta.get("top_one_info") else []

        raw_tfidf_df, initial_scores = compute_tfidf(
            doc_tokens,
            min_df=1,
            sublinear_tf=True,
            smooth_idf=True,
            excluded_keywords=excluded_list,
            domain_weights=st.session_state.domain_weights,
        )

        st.markdown("#### 📋 단어별 TF-IDF 및 도메인 가중치 조정 테이블")
        st.caption("💡 특정 단어의 중요도를 높이거나 낮추려면 아래 테이블의 **'도메인 가중치'**를 직접 수정하세요. 차트가 실시간으로 재계산됩니다.")

        edited_df = st.data_editor(
            raw_tfidf_df,
            use_container_width=True,
            height=280,
            disabled=["순위", "키워드", "TF-IDF(평균)", "보정 TF-IDF", "TF-IDF(최대)", "문서출현수(DF)"],
            column_config={
                "도메인 가중치": st.column_config.NumberColumn(
                    "도메인 가중치 (편집 가능)",
                    help="가중치 배율 (기본: 1.0). 0으로 설정 시 분석에서 배제됩니다.",
                    min_value=0.0,
                    max_value=10.0,
                    step=0.1,
                    format="%.1f",
                ),
                "보정 TF-IDF": st.column_config.NumberColumn("보정 TF-IDF", format="%.4f"),
                "TF-IDF(평균)": st.column_config.NumberColumn("기본 TF-IDF", format="%.4f"),
            },
            key="tfidf_editor",
        )

        final_tfidf_df, adjusted_weights = apply_domain_adjustments(raw_tfidf_df, edited_df)
        for _, row in final_tfidf_df.iterrows():
            st.session_state.domain_weights[str(row["키워드"])] = float(row["도메인 가중치"])

        st.session_state.report_data["단어빈도_TFIDF"] = final_tfidf_df

        st.markdown("---")
        st.subheader("🖼️ 빈도 기반 vs TF-IDF 가중치 기반 워드클라우드 비교")
        if freq_df.empty:
            st.warning("⚠️ 현재 조건(분석 대상 텍스트 컬럼 또는 최소 빈도수 k)에서 추출된 키워드가 없습니다. 좌측 사이드바에서 **'분석 대상 텍스트 컬럼'**을 확인하거나 **'최소 빈도수(k)'**를 1로 낮춰보세요.")
        else:
            wc_col1, wc_col2 = st.columns(2)

            freq_weights = dict(zip(freq_df["키워드"], freq_df["빈도수"]))
            fig_wc_freq, fig_wc_tfidf = generate_dual_wordclouds(freq_weights, adjusted_weights, top_n=60)

            png_wc_freq = _fig_to_png_bytes(fig_wc_freq, dpi=160)
            png_wc_tfidf = _fig_to_png_bytes(fig_wc_tfidf, dpi=160)
            st.session_state.all_generated_charts["01_워드클라우드_단순빈도"] = png_wc_freq
            st.session_state.all_generated_charts["02_워드클라우드_보정TFIDF"] = png_wc_tfidf
            st.session_state.report_charts["단어빈도_TFIDF"] = png_wc_tfidf

            with wc_col1:
                st.markdown("##### ① 출현 빈도(Frequency) 기반")
                st.image(png_wc_freq, use_container_width=True)

            with wc_col2:
                st.markdown("##### ② TF-IDF 가중치 기반 (도메인 보정 반영)")
                st.image(png_wc_tfidf, use_container_width=True)

        st.markdown("---")
        st.subheader("📈 상위 키워드 출현 빈도수 순위")
        if not freq_df.empty:
            chart_df = freq_df.head(15).iloc[::-1]
            fig_bar, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
            bars = ax.barh(chart_df["키워드"], chart_df["빈도수"], color="#3B82F6", edgecolor="#1D4ED8", height=0.62)
            ax.set_title("상위 핵심 키워드 출현 빈도수", fontproperties=font_prop, fontsize=13, weight="bold", pad=10)
            ax.set_xlabel("빈도수", fontproperties=font_prop, fontsize=10)
            for label in ax.get_yticklabels():
                label.set_fontproperties(font_prop)
                label.set_fontsize(10)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + (max(chart_df["빈도수"]) * 0.015), bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", ha="left", fontproperties=font_prop, fontsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            fig_bar.tight_layout()
            png_bar = _fig_to_png_bytes(fig_bar, dpi=140)
            st.image(png_bar, use_container_width=True)
            st.session_state.all_generated_charts["03_상위키워드_출현빈도_바차트"] = png_bar

            # ----------------------------------------------------
            # TOP 100 어휘 전수 랭킹 및 지프-파레토 롱테일 분석
            # ----------------------------------------------------
            st.markdown("---")
            st.subheader("📊 코퍼스 TOP 100 어휘 전수 랭킹 및 롱테일(Zipf-Pareto) 분석")
            st.caption("상위 15개 핵심 단어 외에도 코퍼스 전반을 구성하는 상위 100대 어휘의 전수 순위, 빈도수 및 누적 점유율을 심층 분석합니다.")

            actual_top_cnt = min(100, len(freq_df))
            top100_metrics = get_top100_concentration_summary(freq_df, top_n=100)

            # 4대 어휘 집중도 핵심 지표
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric("분석 대상 어휘", f"TOP {actual_top_cnt}개", f"전체 고유어휘 {top100_metrics['total_vocab']:,}개")
            with m_col2:
                st.metric("상위 10대 어휘 점유율", f"{top100_metrics['top10_share']}%", "핵심 담론 집중도")
            with m_col3:
                st.metric("상위 30대 어휘 점유율", f"{top100_metrics['top30_share']}%", "주요 논점 포괄도")
            with m_col4:
                st.metric("파레토 80% 도달 순위", f"상위 {top100_metrics['pareto_80_rank']}위", "전체 담론 80% 포섭")

            # 2종 뷰: 2열 전수 랭킹 바 차트 & 지프-파레토 곡선
            t100_tab1, t100_tab2 = st.tabs([
                f"📋 TOP {actual_top_cnt} 2열 전수 랭킹 차트 (1~50위 vs 51~100위)",
                f"📉 TOP {actual_top_cnt} 롱테일 & 누적 점유율 곡선 (지프의 법칙)",
            ])

            with t100_tab1:
                fig_top100_bars = plot_top100_horizontal_bars(freq_df, top_n=100)
                png_top100_bars = _fig_to_png_bytes(fig_top100_bars, dpi=140)
                st.image(png_top100_bars, use_container_width=True)
                st.session_state.all_generated_charts["04_TOP100_어휘_전수랭킹_바차트"] = png_top100_bars

            with t100_tab2:
                fig_top100_pareto = plot_top100_pareto_curve(freq_df, top_n=100)
                png_top100_pareto = _fig_to_png_bytes(fig_top100_pareto, dpi=140)
                st.image(png_top100_pareto, use_container_width=True)
                st.session_state.all_generated_charts["05_TOP100_롱테일_파레토곡선"] = png_top100_pareto

    # ------------------------------------------
    # Tab 2: N-gram 연어 분석 (2, 3, 4-gram 자동 렌더링)
    # ------------------------------------------
    with tab2:
        st.subheader("🔗 연어(Collocation) 및 연속 어휘 분석 (2-gram · 3-gram · 4-gram 자동 산출)")
        st.markdown("문맥 내 인접 어휘 결합(Word N-gram)을 **2, 3, 4-gram 크기별로 자동 산출**하여 한눈에 비교합니다.")

        ngram_min_freq = st.slider("연어 최소 출현 빈도수", min_value=1, max_value=10, value=2)

        ngram_data_dict = {}
        ngram_charts_dict = {}

        color_map = {2: "#10B981", 3: "#3B82F6", 4: "#8B5CF6"}
        label_prefix = "단어"
        col_name = "N-gram (연어)"

        for n_val in [2, 3, 4]:
            df_n = extract_word_ngrams(doc_tokens, n=n_val, min_freq=ngram_min_freq)

            ngram_data_dict[n_val] = df_n
            fig_n = plot_top_ngrams(
                df_n,
                ngram_col=col_name,
                count_col="출현빈도",
                top_n=15,
                title=f"{label_prefix} 단위 상위 {n_val}-gram 출현 빈도",
                color=color_map[n_val],
            )
            png_n = _fig_to_png_bytes(fig_n, dpi=150)
            ngram_charts_dict[n_val] = png_n
            st.session_state.all_generated_charts[f"04_연어분석_{label_prefix}_{n_val}gram"] = png_n

        combined_ngram_df = pd.concat([ngram_data_dict[2], ngram_data_dict[3], ngram_data_dict[4]], ignore_index=True)
        st.session_state.report_data["연어분석_Ngram"] = combined_ngram_df
        st.session_state.report_charts["연어분석_Ngram"] = ngram_charts_dict[2]

        st.markdown("---")

        ng_tab2, ng_tab3, ng_tab4, ng_tab_all = st.tabs([
            "🌿 2-gram (바이그램)",
            "🔷 3-gram (트라이그램)",
            "🔮 4-gram (포그램)",
            "📋 2·3·4-gram 통합 데이터표",
        ])

        with ng_tab2:
            c1, c2 = st.columns([1.1, 1.0])
            with c1:
                st.image(ngram_charts_dict[2], use_container_width=True)
            with c2:
                st.dataframe(ngram_data_dict[2], use_container_width=True, height=380, hide_index=True)
                if not ngram_data_dict[2].empty:
                    csv_2 = ngram_data_dict[2].to_csv(index=False).encode("utf-8-sig")
                    st.download_button("📥 2-gram 결과 다운로드 (CSV)", csv_2, f"ngram_2_{current_filename}.csv", "text/csv", key="btn_ng_2")

        with ng_tab3:
            c1, c2 = st.columns([1.1, 1.0])
            with c1:
                st.image(ngram_charts_dict[3], use_container_width=True)
            with c2:
                st.dataframe(ngram_data_dict[3], use_container_width=True, height=380, hide_index=True)
                if not ngram_data_dict[3].empty:
                    csv_3 = ngram_data_dict[3].to_csv(index=False).encode("utf-8-sig")
                    st.download_button("📥 3-gram 결과 다운로드 (CSV)", csv_3, f"ngram_3_{current_filename}.csv", "text/csv", key="btn_ng_3")

        with ng_tab4:
            c1, c2 = st.columns([1.1, 1.0])
            with c1:
                st.image(ngram_charts_dict[4], use_container_width=True)
            with c2:
                st.dataframe(ngram_data_dict[4], use_container_width=True, height=380, hide_index=True)
                if not ngram_data_dict[4].empty:
                    csv_4 = ngram_data_dict[4].to_csv(index=False).encode("utf-8-sig")
                    st.download_button("📥 4-gram 결과 다운로드 (CSV)", csv_4, f"ngram_4_{current_filename}.csv", "text/csv", key="btn_ng_4")

        with ng_tab_all:
            st.dataframe(combined_ngram_df, use_container_width=True, height=450, hide_index=True)
            if not combined_ngram_df.empty:
                csv_all = combined_ngram_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button("📥 2·3·4-gram 전체 통합 결과 다운로드 (CSV)", csv_all, f"ngram_all_{current_filename}.csv", "text/csv", key="btn_ng_all")

    # ------------------------------------------
    # Tab 3: 최적 LDA 토픽 분석 & 실무 인사이트
    # ------------------------------------------
    with tab3:
        st.subheader("🧠 최적 LDA 토픽 분석 및 실무 심층 인사이트 리포트")
        st.markdown("통계적 Coherence 점수가 가장 우수한 **단일 최적 토픽 수($k$)**를 자동으로 도출하여 핵심 담론 구조와 실무적 시사점을 제시합니다.")

        # 기본 최적 k 자동 탐색
        if st.session_state.lda_optimal_k is None:
            st.session_state.lda_optimal_k = find_optimal_k(doc_tokens, min_k=2, max_k=6)

        lda_ctl1, lda_ctl2 = st.columns([1.2, 1.0])
        with lda_ctl1:
            chosen_k = st.number_input(
                "선택된 최적 토픽 수 (k)",
                min_value=2,
                max_value=8,
                value=st.session_state.lda_optimal_k,
                help="통계적 일관성(Coherence) 분석에 의해 자동으로 산출된 최적 토픽 수입니다. 필요 시 수동 조정 가능합니다.",
            )
        with lda_ctl2:
            st.write("")
            st.write("")
            run_opt_lda_btn = st.button("🚀 최적 토픽 분석 및 인사이트 실행", use_container_width=True)

        # 분석 실행 및 세션 캐싱 (1:1 정렬된 aligned_raw_docs 사용 + PNG bytes 저장, 구버전 세션 키 호환 방어)
        if run_opt_lda_btn or (st.session_state.lda_optimal_res is None) or ("png_fig" not in st.session_state.lda_optimal_res) or (st.session_state.lda_optimal_k != chosen_k):
            with st.spinner("단일 최적 토픽 모델링 및 구조 분석을 처리 중입니다..."):
                topic_df, insights_dict, fig_lda_opt, fig_pie, summary_text = run_optimal_lda(
                    doc_tokens,
                    raw_corpus=aligned_raw_docs,
                    num_topics=chosen_k,
                    top_words_count=8,
                )
                png_lda_opt = _fig_to_png_bytes(fig_lda_opt, dpi=150)
                png_lda_pie = _fig_to_png_bytes(fig_pie, dpi=150)
                st.session_state.lda_optimal_res = {
                    "topic_df": topic_df,
                    "insights_dict": insights_dict,
                    "png_fig": png_lda_opt,
                    "png_pie": png_lda_pie,
                    "summary": summary_text,
                }
                st.session_state.lda_optimal_k = chosen_k
                st.session_state.report_data["토픽모델링_LDA"] = topic_df
                st.session_state.report_charts["토픽모델링_LDA"] = png_lda_opt
                st.session_state.all_generated_charts["06_최적LDA_토픽확률분포"] = png_lda_opt
                st.session_state.all_generated_charts["06_최적LDA_점유율분포"] = png_lda_pie

        res_lda = st.session_state.lda_optimal_res

        if res_lda:
            # 1. 종합 담론 총평 박스 (Executive Summary)
            st.markdown(
                f"""
                <div class="summary-box">
                    <b>📌 데이터 전체 담론 요약</b><br>
                    {res_lda['summary']}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 2. 토픽별 데이터 근거 기반 카드 (실제 원문 상위 3건 및 동시출현 단어쌍)
            st.subheader(f"🏷️ 총 {len(res_lda['insights_dict'])}대 추출 토픽별 객관적 구조 분석")

            for t_idx, t_data in res_lda["insights_dict"].items():
                prev_val = t_data.get("prevalence", 0.0)
                exemplar_list = t_data.get("exemplars", [])
                cooccur_str = t_data.get("cooccurrence", "")

                with st.container(border=True):
                    col_h1, col_h2 = st.columns([3.5, 1.2])
                    with col_h1:
                        st.markdown(f"### 🏷️ Topic #{t_idx}: {t_data['title']}")
                    with col_h2:
                        st.markdown(
                            f"""
                            <div style="text-align:right; margin-top:8px;">
                                <span style="background-color:#EFF6FF; color:#1D4ED8; font-weight:700; padding:6px 12px; border-radius:12px; border:1px solid #BFDBFE; font-size:0.9rem;">
                                    점유율 {prev_val:.1f}%
                                </span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown(f"<span style='color:#334155; font-size:0.9rem;'>🔑 <b>핵심 키워드(가중치)</b>: {t_data['keywords']}</span>", unsafe_allow_html=True)
                    if cooccur_str:
                        st.markdown(f"<span style='color:#4F46E5; font-size:0.88rem;'>🔗 <b>주요 동시출현 단어쌍</b>: {cooccur_str}</span>", unsafe_allow_html=True)
                    st.write("")

                    if exemplar_list:
                        quotes_text = "\n\n".join([f"> 💬 **{i+1}.** *\"{ex}\"*" for i, ex in enumerate(exemplar_list)])
                        st.info(f"**[해당 토픽 대표 문서 (원문 상위 {len(exemplar_list)}건)]**\n\n{quotes_text}")

            st.markdown("---")
            # 3. 시각화: 단어 가중치 바 차트 & 점유율 도넛 차트
            st.subheader("📊 최적 토픽 모델링 시각화 분석")
            col_viz1, col_viz2 = st.columns([1.3, 1.0])
            with col_viz1:
                st.image(res_lda["png_fig"], use_container_width=True)
            with col_viz2:
                if res_lda.get("png_pie"):
                    st.image(res_lda["png_pie"], use_container_width=True)

            st.markdown("---")
            # 4. 정형 요약 테이블
            st.subheader("📋 토픽 분석 종합 데이터 테이블")
            st.dataframe(res_lda["topic_df"], use_container_width=True, hide_index=True)

    # ------------------------------------------
    # Tab 4: 의미 연결망 & 군집 분석 (인사이트 리포트)
    # ------------------------------------------
    with tab4:
        st.subheader("🕸️ 키워드 의미 연결망 및 군집 구조 분석")

        if active_type == "type_b":
            st.markdown(
                """
                <div class="warning-box">
                    ⚠️ <b>안내</b>: 현재 업로드된 데이터는 '키워드 집계표'입니다. 문맥 기반 의미 연결망은 비정형 원문 텍스트(유형 A) 업로드 시 최적화됩니다.
                </div>
                """,
                unsafe_allow_html=True,
            )

        net_param_c1, net_param_c2, net_param_c3 = st.columns([1.0, 1.0, 1.2])
        with net_param_c1:
            top_k_net = st.slider("네트워크 구성 키워드 수", min_value=20, max_value=60, value=50)
        with net_param_c2:
            min_co_occ = st.slider("최소 동출현 빈도", min_value=1, max_value=10, value=2)
        with net_param_c3:
            st.write("")
            st.write("")
            run_net_btn = st.button("🚀 의미 연결망 & 군집 분석 실행", use_container_width=True)

        if run_net_btn or (st.session_state.network_results is None) or ("png_full" not in st.session_state.network_results):
            with st.spinner("키워드 동출현 중심성 및 군집 구조를 분석하고 있습니다..."):
                net_res = run_full_network_analysis(
                    doc_tokens,
                    top_n_keywords=top_k_net,
                    min_cooccurrence=min_co_occ,
                    excluded_keywords=excluded_list,
                    raw_corpus=aligned_raw_docs,
                )
                # Figure 객체는 즉시 PNG bytes로 렌더링 후 메모리 해제
                net_res["png_full"] = _fig_to_png_bytes(net_res.pop("fig_full"), dpi=150)
                net_res["png_subgrids"] = _fig_to_png_bytes(net_res.pop("fig_subgrids"), dpi=150)
                net_res["png_meta"] = _fig_to_png_bytes(net_res.pop("fig_meta"), dpi=150)
                st.session_state.network_results = net_res

                st.session_state.report_charts["네트워크_중심성"] = net_res["png_full"]
                st.session_state.all_generated_charts["07_네트워크_전체SpringLayout"] = net_res["png_full"]
                st.session_state.all_generated_charts["08_네트워크_CNM유도서브그래프그리드"] = net_res["png_subgrids"]
                st.session_state.all_generated_charts["09_네트워크_CNM메타그래프"] = net_res["png_meta"]

        res = st.session_state.network_results
        if res:
            st.subheader("🧩 도출된 핵심 군집별 객관적 구조 분석")

            comm_insights = res.get("comm_insights", {})
            if comm_insights:
                for c_idx, c_info in comm_insights.items():
                    with st.container(border=True):
                        col_ch1, col_ch2 = st.columns([3.5, 1.4])
                        with col_ch1:
                            st.markdown(f"### 🧩 군집 #{c_idx}: {c_info['title']}")
                        with col_ch2:
                            st.markdown(
                                f"""
                                <div style="text-align:right; margin-top:8px;">
                                    <span style="background-color:#F1F5F9; color:#0F172A; font-weight:700; padding:5px 10px; border-radius:10px; border:1px solid #CBD5E1; font-size:0.84rem;">
                                        {c_info.get('role_badge', '클러스터')}
                                    </span>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        st.markdown(
                            f"<span style='color:#334155; font-size:0.9rem;'>🔑 <b>중심성 Top 키워드</b>: {', '.join(c_info.get('top_centrality_words', c_info.get('top_words', [])))}</span>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"<span style='color:#4F46E5; font-size:0.88rem;'>📐 <b>구조 지표</b>: 소속 {c_info.get('word_count', 0)}개 단어 (총 {c_info.get('total_freq', 0):,}회) · 내부 연결 밀도 <b>{c_info.get('internal_density', 0.0):.3f}</b> · 타 군집 교차 연결 <b>{c_info.get('cross_edges', 0)}개 ({c_info.get('cross_weight', 0):,}회)</b></span>",
                            unsafe_allow_html=True,
                        )
                        st.write("")

                        exemplars = c_info.get("exemplars", [])
                        if exemplars:
                            quotes_net = "\n\n".join([f"> 💬 **{i+1}.** *\"{ex}\"*" for i, ex in enumerate(exemplars)])
                            st.info(f"**[해당 군집 대표 문서 (원문 상위 {len(exemplars)}건)]**\n\n{quotes_net}")

            st.markdown("---")
            st.subheader("🌐 1. 전체 키워드 의미 연결망")
            net_view_tab1, net_view_tab2 = st.tabs(["🖱️ 인터랙티브 탐색 뷰 (확대 · 드래그 · 호버)", "🖼️ 고해상도 정적 이미지 (보고서용)"])
            with net_view_tab1:
                if res.get("fig_interactive") is not None:
                    st.plotly_chart(res["fig_interactive"], use_container_width=True)
                else:
                    st.image(res["png_full"], use_container_width=True)
            with net_view_tab2:
                st.image(res["png_full"], use_container_width=True)

            st.markdown("---")
            st.subheader("🧩 2. 군집별 세부 연결 서브그래프")
            st.image(res["png_subgrids"], use_container_width=True)

            st.markdown("---")
            st.subheader("🔄 3. 군집 간 상호 연계 메타 그래프 (Meta-Graph)")
            st.image(res["png_meta"], use_container_width=True)

            if res.get("meta_insight_summary"):
                st.markdown(
                    f"""
                    <div class="summary-box" style="margin-top:14px;">
                        <b>🔄 군집 간 교차 연결 요약</b><br>
                        {res['meta_insight_summary']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("---")
            st.subheader("📋 4. 군집 구조 요약표 & 키워드 중심성 분석표")
            if not res["comm_summary_df"].empty:
                st.dataframe(res["comm_summary_df"], use_container_width=True, hide_index=True)
            st.dataframe(res["centrality_df"], use_container_width=True, height=280, hide_index=True)
            st.session_state.report_data["네트워크_중심성"] = res["centrality_df"]

    # ------------------------------------------
    # Tab 5: 시계열(연도별) 트렌드 분석
    # ------------------------------------------
    with tab5:
        st.subheader("📅 시계열(연도별) 문서 및 핵심 키워드 트렌드 분석")
        if isinstance(raw_content, pd.DataFrame) and active_type == "type_a":
            detected_y_col = detect_year_column(raw_content)
            all_cols = list(raw_content.columns)
            default_y_idx = all_cols.index(detected_y_col) if detected_y_col in all_cols else 0
            year_col_sel = st.selectbox("연도/날짜 컬럼 선택", options=all_cols, index=default_y_idx)

            top_kws_list = freq_df["키워드"].tolist() if not freq_df.empty else []
            top_n_trend = st.slider("추이 비교할 상위 키워드 수", min_value=2, max_value=8, value=5)

            doc_trend_df, kw_trend_df, fig_doc_t, fig_kw_t = run_yearly_trend_analysis(
                raw_content,
                year_col=year_col_sel,
                text_col=selected_col,
                doc_tokens=doc_tokens,
                aligned_raw_docs=aligned_raw_docs,
                top_keywords=top_kws_list,
                top_n_kw=top_n_trend,
            )
            if not doc_trend_df.empty:
                png_doc_t = _fig_to_png_bytes(fig_doc_t, dpi=140)
                png_kw_t = _fig_to_png_bytes(fig_kw_t, dpi=140)
                st.session_state.all_generated_charts["10_시계열_연도별문서추이"] = png_doc_t
                st.session_state.all_generated_charts["11_시계열_핵심키워드추이"] = png_kw_t
                st.session_state.report_data["시계열_트렌드"] = kw_trend_df

                ts_c1, ts_c2 = st.columns(2)
                with ts_c1:
                    st.image(png_doc_t, use_container_width=True)
                    st.dataframe(doc_trend_df, use_container_width=True, hide_index=True)
                with ts_c2:
                    st.image(png_kw_t, use_container_width=True)
                    st.dataframe(kw_trend_df, use_container_width=True, hide_index=True)
            else:
                plt.close(fig_doc_t)
                plt.close(fig_kw_t)
                st.info(f"선택하신 `{year_col_sel}` 컬럼에서 4자리 연도(예: 2020~2026)를 찾지 못했습니다. 발행년/날짜 컬럼을 선택해 주세요.")
        else:
            st.info("📅 시계열 트렌드 분석은 **연도/날짜 컬럼이 포함된 CSV 또는 엑셀(.xlsx/.xls) 원문 파일**을 업로드했을 때 활성화됩니다.")

    # ------------------------------------------
    # Tab 6: 서식화 엑셀 리포트 & ZIP 다운로드
    # ------------------------------------------
    with tab6:
        st.subheader("📑 분석 리포트 및 시각화 패키지 다운로드")

        st.markdown(
            """
            <div class="export-box">
                <b>💼 분석 종합 결과물 다운로드 안내</b><br>
                • <b>다중 워크시트 서식화 엑셀 (.xlsx)</b>: 각 분석 시트의 정형 데이터와 <b>모든 시각화 이미지</b>가 누락 없이 삽입된 데이터 보고서<br>
                • <b>한글(HWP) 호환 워드 보고서 (.docx)</b>: 표·차트가 A4 용지에 맞춰 수록되어 <b>한글(HWP)에서 그대로 열어 .hwp로 저장</b>할 수 있는 문서형 보고서<br>
                • <b>시각화 차트 일괄 패키지 (.zip)</b>: 생성된 전체 고해상도 PNG 이미지 일괄 압축
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_col1, btn_col2, btn_col3 = st.columns(3)

        with btn_col1:
            st.markdown("#### 📊 1. 종합 엑셀 (.xlsx)")
            if st.button("🚀 엑셀 리포트 생성 (.xlsx)", use_container_width=True):
                with st.spinner("다중 시트 서식화 및 모든 차트 이미지를 삽입 중입니다..."):
                    excel_bytes = export_full_text_mining_report(
                        st.session_state.report_data,
                        st.session_state.report_charts,
                        chart_cell="I3",
                        all_charts_dict=st.session_state.all_generated_charts,
                    )
                    st.success(f"✅ 엑셀 생성 완료! ({len(st.session_state.all_generated_charts)}종 차트 포함)")
                    st.download_button(
                        label="📥 엑셀 다운로드 (.xlsx)",
                        data=excel_bytes.getvalue(),
                        file_name=f"Glmaek_Report_{current_filename}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

        with btn_col2:
            st.markdown("#### 📄 2. 한글(HWP) 호환 (.docx)")
            if st.button("📝 워드 보고서 생성 (.docx)", use_container_width=True):
                with st.spinner("한글(HWP) 호환 문서형 보고서(.docx)를 생성 중입니다..."):
                    docx_meta = {
                        "filename": current_filename,
                        "doc_count": len(doc_tokens),
                        "vocab_count": len(freq_df),
                        "total_freq": total_freq_sum,
                        "prep_summary": f"최소빈도 {min_k}, 복합명사({compound_mode_label}), 불용어({stopword_preset}), 동의어({synonym_preset})",
                    }
                    docx_bytes = export_full_docx_report(
                        st.session_state.report_data,
                        all_charts_dict=st.session_state.all_generated_charts,
                        meta_info=docx_meta,
                    )
                    st.success(f"✅ 워드 보고서 생성 완료! (한글 HWP에서 바로 열기 가능)")
                    st.download_button(
                        label="📥 워드/HWP용 다운로드 (.docx)",
                        data=docx_bytes.getvalue(),
                        file_name=f"Glmaek_Report_{current_filename}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        use_container_width=True,
                    )

        with btn_col3:
            st.markdown("#### 🖼️ 3. 차트 이미지 (.zip)")
            if st.button("📦 전체 차트 PNG 압축 (.zip)", use_container_width=True):
                with st.spinner("생성된 모든 시각화 차트를 PNG로 압축 패키징 중입니다..."):
                    zip_bytes = create_charts_zip(st.session_state.all_generated_charts, dpi=200)
                    st.success(f"✅ 총 {len(st.session_state.all_generated_charts)}종 압축 완료!")
                    st.download_button(
                        label=f"📥 차트 ZIP 다운로드 ({len(st.session_state.all_generated_charts)}개)",
                        data=zip_bytes.getvalue(),
                        file_name=f"Glmaek_Charts_{current_filename}.zip",
                        mime="application/zip",
                        use_container_width=True,
                    )
