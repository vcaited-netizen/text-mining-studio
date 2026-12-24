"""
한글(HWP)·MS Word 호환 종합 분석 보고서(.docx) 내보내기 모듈 (modules/docx_exporter.py)

기능:
1. 분석 개요(파일명, 문서 수, 키워드 수, 적용 전처리 조건) 요약 표 생성
2. 5대 분석 영역별 데이터 표(상위 핵심 행) 및 사이트에서 생성된 모든 시각화 이미지 삽입
3. 한글(HWP) '파일 -> 불러오기' 및 MS Word에서 깨짐 없이 바로 편집/저장 가능한 표준 DOCX 포맷 생성
"""

import io
from datetime import datetime
from typing import Dict, Optional, Any, List, Tuple
import pandas as pd

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import qn, nsdecls
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False


def _set_korean_font(run_or_style: Any, font_name: str = "맑은 고딕") -> None:
    """한글(HWP)과 Word 모두에서 한글이 깨지지 않도록 동아시아 폰트를 명시합니다."""
    run_or_style.font.name = font_name
    rPr = run_or_style._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), font_name)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    """표 셀의 배경 음영 색상을 지정합니다."""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _add_dataframe_table(doc: Any, df: pd.DataFrame, max_rows: int = 20, header_hex: str = "1E3A8A") -> None:
    """데이터프레임을 깔끔한 격자 표로 변환해 문서에 추가합니다."""
    if df is None or df.empty:
        p = doc.add_paragraph("해당 영역의 분석 데이터가 없습니다.")
        if p.runs:
            _set_korean_font(p.runs[0])
        return

    sub_df = df.head(max_rows).copy()
    cols = list(sub_df.columns)

    table = doc.add_table(rows=len(sub_df) + 1, cols=len(cols))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # 헤더 행
    hdr_cells = table.rows[0].cells
    for c_idx, col_name in enumerate(cols):
        cell = hdr_cells[c_idx]
        _set_cell_shading(cell, header_hex)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(col_name))
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
        _set_korean_font(run)

    # 데이터 행
    for r_idx, (_, row) in enumerate(sub_df.iterrows(), start=1):
        row_cells = table.rows[r_idx].cells
        bg_hex = "F8FAFC" if r_idx % 2 == 0 else "FFFFFF"
        for c_idx, col_name in enumerate(cols):
            val = row[col_name]
            val_str = "" if pd.isna(val) else str(val)
            cell = row_cells[c_idx]
            if bg_hex != "FFFFFF":
                _set_cell_shading(cell, bg_hex)
            p = cell.paragraphs[0]
            run = p.add_run(val_str)
            run.font.size = Pt(8.5)
            run.font.color.rgb = RGBColor(30, 41, 59)
            _set_korean_font(run)

    if len(df) > max_rows:
        note_p = doc.add_paragraph(f"※ 전체 {len(df):,}건 중 상위 {max_rows}건이 보고서에 수록되었습니다. (전체 데이터는 엑셀 리포트 참조)")
        if note_p.runs:
            note_p.runs[0].font.size = Pt(8.5)
            note_p.runs[0].font.color.rgb = RGBColor(100, 116, 139)
            _set_korean_font(note_p.runs[0])


def _classify_chart_section(chart_key: str) -> str:
    if any(k in chart_key for k in ("워드클라우드", "출현빈도", "TOP100", "롱테일", "파레토")):
        return "단어빈도_TFIDF"
    if "연어분석" in chart_key or "gram" in chart_key.lower():
        return "연어분석_Ngram"
    if "LDA" in chart_key or "토픽" in chart_key:
        return "토픽모델링_LDA"
    if "네트워크" in chart_key or "CNM" in chart_key:
        return "네트워크_중심성"
    if "시계열" in chart_key or "연도별" in chart_key:
        return "시계열_트렌드"
    return "기타_시각화"


def _format_chart_caption(chart_key: str) -> str:
    parts = chart_key.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        return f"[그림 {parts[0]}] {parts[1].replace('_', ' ')}"
    return f"[그림] {chart_key.replace('_', ' ')}"


def _append_chart_image(doc: Any, chart_key: str, fig_or_bytes: Any, width_inches: float = 6.0) -> None:
    """Matplotlib Figure 또는 PNG bytes를 A4 폭에 맞춰 문서에 삽입합니다."""
    if fig_or_bytes is None:
        return
    img_buf = io.BytesIO()
    if isinstance(fig_or_bytes, (bytes, bytearray)):
        img_buf.write(fig_or_bytes)
    else:
        fig_or_bytes.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
    img_buf.seek(0)

    cap_p = doc.add_paragraph()
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(3)
    cap_run = cap_p.add_run(_format_chart_caption(chart_key))
    cap_run.bold = True
    cap_run.font.size = Pt(9.5)
    cap_run.font.color.rgb = RGBColor(30, 58, 138)
    _set_korean_font(cap_run)

    img_p = doc.add_paragraph()
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.add_run().add_picture(img_buf, width=Inches(width_inches))


def export_full_docx_report(
    data_dict: Dict[str, pd.DataFrame],
    all_charts_dict: Optional[Dict[str, Any]] = None,
    meta_info: Optional[Dict[str, Any]] = None,
) -> io.BytesIO:
    """
    한글(HWP) 및 MS Word에서 그대로 열람·편집 가능한 종합 분석 보고서(.docx)를 생성합니다.
    """
    if not _DOCX_AVAILABLE:
        raise ImportError("python-docx 패키지가 설치되어 있지 않습니다. (pip install python-docx)")

    all_charts_dict = all_charts_dict or {}
    meta_info = meta_info or {}

    doc = Document()

    # 기본 본문 스타일 한글 폰트 지정
    normal_style = doc.styles["Normal"]
    _set_korean_font(normal_style)
    normal_style.font.size = Pt(10)

    # 1. 문서 타이틀
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_p.add_run("🔬 글맥 인사이트 텍스트 마이닝 종합 분석 보고서")
    title_run.bold = True
    title_run.font.size = Pt(18)
    title_run.font.color.rgb = RGBColor(15, 23, 42)
    _set_korean_font(title_run)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = sub_p.add_run(f"생성 일시: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  분석 파일: {meta_info.get('filename', '-')}")
    sub_run.font.size = Pt(9.5)
    sub_run.font.color.rgb = RGBColor(100, 116, 139)
    _set_korean_font(sub_run)

    # 2. 분석 조건 및 요약 표
    if meta_info:
        summary_df = pd.DataFrame([
            {"항목": "분석 파일명", "내용": str(meta_info.get("filename", "-"))},
            {"항목": "분석 문서(단위) 수", "내용": f"{meta_info.get('doc_count', 0):,}건"},
            {"항목": "정제된 고유 키워드 수", "내용": f"{meta_info.get('vocab_count', 0):,}개"},
            {"항목": "총 유효 출현 빈도", "내용": f"{meta_info.get('total_freq', 0):,}회"},
            {"항목": "전처리 조건 요약", "내용": str(meta_info.get("prep_summary", "-"))},
        ])
        h_sum = doc.add_heading("0. 분석 개요 및 전처리 설정", level=2)
        if h_sum.runs:
            _set_korean_font(h_sum.runs[0])
        _add_dataframe_table(doc, summary_df, max_rows=10, header_hex="334155")

    # 3. 차트 섹션별 분류
    grouped_charts: Dict[str, List[Tuple[str, Any]]] = {}
    for c_key, c_fig in all_charts_dict.items():
        if c_fig is None:
            continue
        sec = _classify_chart_section(c_key)
        grouped_charts.setdefault(sec, []).append((c_key, c_fig))

    section_specs = [
        ("단어빈도_TFIDF", "1. 핵심 단어 빈도 및 TF-IDF 분석", "1E40AF", 25),
        ("연어분석_Ngram", "2. N-gram 연어(Collocation) 분석", "065F46", 20),
        ("토픽모델링_LDA", "3. LDA 토픽 모델링 구조 분석", "7C3AED", 15),
        ("네트워크_중심성", "4. 의미 연결망 및 중심성 분석", "B45309", 20),
        ("시계열_트렌드", "5. 시계열(연도별) 트렌드 분석", "0F766E", 20),
    ]

    used_chart_secs = set()
    for sec_key, sec_title, hex_color, max_r in section_specs:
        df_sec = data_dict.get(sec_key)
        charts_sec = grouped_charts.get(sec_key, [])
        if (df_sec is None or df_sec.empty) and not charts_sec:
            continue

        doc.add_paragraph()
        h = doc.add_heading(sec_title, level=2)
        if h.runs:
            _set_korean_font(h.runs[0])

        if df_sec is not None and not df_sec.empty:
            _add_dataframe_table(doc, df_sec, max_rows=max_r, header_hex=hex_color)

        for c_key, c_fig in charts_sec:
            _append_chart_image(doc, c_key, c_fig)
        used_chart_secs.add(sec_key)

    # 미분류 차트 누락 방지
    for sec_key, charts_sec in grouped_charts.items():
        if sec_key not in used_chart_secs and charts_sec:
            h = doc.add_heading(f"기타 시각화 ({sec_key})", level=2)
            if h.runs:
                _set_korean_font(h.runs[0])
            for c_key, c_fig in charts_sec:
                _append_chart_image(doc, c_key, c_fig)

    out_buf = io.BytesIO()
    doc.save(out_buf)
    out_buf.seek(0)
    return out_buf
