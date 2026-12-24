"""
다중 시트 서식화 및 차트 이미지 자동 삽입 엑셀/ZIP 내보내기 모듈 (modules/excel_exporter.py)

기능:
1. 다중 분석 결과 시트 구성:
   - [단어빈도_TFIDF], [연어분석_Ngram], [토픽모델링_LDA], [네트워크_중심성]
2. 전문 비즈니스 보고서 서식 적용:
   - 헤더 테마 색상 채우기, 굵은 흰색 글씨, 수직/수평 정렬
   - 얇은 테두리(Border), 숫자/문자 정렬 구분, 열 너비 자동 맞춤
3. Matplotlib 차트 이미지를 각 시트의 지정된 셀(I3)에 openpyxl로 자동 삽입
4. 모든 시각화 차트 PNG 이미지를 일괄 압축한 ZIP 파일 생성 지원
"""

import io
import math
import zipfile
import tempfile
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple
import pandas as pd
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as OpenpyxlImage


def style_worksheet(ws: Any, df: pd.DataFrame, header_fill_color: str = "1E3A8A") -> None:
    """
    워크시트의 헤더 및 데이터 셀에 스타일 서식을 적용하고 열 너비를 자동 조정합니다.
    """
    header_font = Font(name="맑은 고딕", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color=header_fill_color, end_color=header_fill_color, fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

    data_font = Font(name="맑은 고딕", size=10)
    data_align_center = Alignment(horizontal="center", vertical="center")
    data_align_right = Alignment(horizontal="right", vertical="center")

    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    # 1. 헤더 서식 적용 (1행)
    ws.row_dimensions[1].height = 28
    for col_idx in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        cell.border = thin_border

    # 2. 데이터 셀 서식 적용 (긴 텍스트 줄바꿈 및 동적 행 높이)
    for row_idx in range(2, len(df) + 2):
        max_lines = 1
        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = data_font
            cell.border = thin_border
            val = cell.value
            if isinstance(val, (int, float)):
                cell.alignment = data_align_right
            else:
                val_str = str(val or "")
                line_cnt = max(val_str.count("\n") + 1, int(math.ceil(len(val_str) / 36)) if len(val_str) > 36 else 1)
                if line_cnt > max_lines:
                    max_lines = line_cnt
                if "\n" in val_str or len(val_str) > 30:
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
                else:
                    cell.alignment = data_align_center
        ws.row_dimensions[row_idx].height = min(max(max_lines * 18, 22), 150)

    # 3. 열 너비 자동 계산 (한글/특수문자 길이 보정 + 상한선 55 적용)
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            # 줄바꿈이 있는 경우 가장 긴 줄 기준으로 너비 측정
            for sub_line in val_str.splitlines() or [""]:
                length = sum(2 if ord(c) > 127 else 1 for c in sub_line)
                if length > max_len:
                    max_len = length
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 55)


def insert_chart_to_sheet(
    ws: Any,
    fig: Optional[Any],
    cell_pos: str = "I3",
    width_px: int = 640,
) -> int:
    """
    Matplotlib Figure 객체 또는 이미 렌더링된 PNG bytes를 워크시트의 특정 셀에 삽입합니다.
    삽입된 이미지가 차지하는 대략적인 엑셀 행(row) 수를 반환하여 다음 이미지와 겹치지 않도록 합니다.
    """
    if fig is None:
        return 0

    img_buf = io.BytesIO()
    if isinstance(fig, (bytes, bytearray)):
        img_buf.write(fig)
    else:
        fig.savefig(img_buf, format="png", dpi=140, bbox_inches="tight")
    img_buf.seek(0)

    try:
        xl_img = OpenpyxlImage(img_buf)
        orig_w = float(xl_img.width) if xl_img.width else 0.0
        orig_h = float(xl_img.height) if xl_img.height else 0.0

        xl_img.width = width_px
        if orig_w > 0 and orig_h > 0:
            xl_img.height = int(width_px * (orig_h / orig_w))
        elif not isinstance(fig, (bytes, bytearray)):
            fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
            xl_img.height = int(width_px * (fig_h / fig_w)) if fig_w > 0 else 400
        else:
            xl_img.height = 400

        ws.add_image(xl_img, cell_pos)
        # 엑셀 기본 행 높이(약 20pt ≈ 26px) 기준으로 이미지가 차지하는 행 수 반환
        return max(int(math.ceil(xl_img.height / 25.5)), 12)
    except Exception:
        return 0


def _classify_chart_to_sheet(chart_key: str) -> str:
    """차트 키 이름을 분석하여 가장 적합한 보고서 시트명을 반환합니다."""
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


def _format_chart_title(chart_key: str) -> str:
    """차트 식별 키를 사람이 읽기 좋은 제목으로 변환합니다."""
    parts = chart_key.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        return f"📌 [{parts[0]}] {parts[1].replace('_', ' ')}"
    return f"📌 {chart_key.replace('_', ' ')}"


def _insert_multiple_charts(
    ws: Any,
    charts: List[Tuple[str, plt.Figure]],
    start_col_idx: int,
    start_row: int = 2,
    width_px: int = 640,
) -> None:
    """워크시트 우측 영역에 여러 개의 차트를 제목과 함께 세로로 겹침 없이 순차 삽입합니다."""
    col_letter = get_column_letter(start_col_idx)
    title_font = Font(name="맑은 고딕", size=11, bold=True, color="1E3A8A")
    cur_row = start_row

    for chart_key, fig in charts:
        if fig is None:
            continue
        title_cell = ws[f"{col_letter}{cur_row}"]
        title_cell.value = _format_chart_title(chart_key)
        title_cell.font = title_font

        img_cell = f"{col_letter}{cur_row + 1}"
        used_rows = insert_chart_to_sheet(ws, fig, cell_pos=img_cell, width_px=width_px)
        cur_row += (used_rows + 3) if used_rows > 0 else 2


def export_full_text_mining_report(
    data_dict: Dict[str, pd.DataFrame],
    charts_dict: Optional[Dict[str, plt.Figure]] = None,
    chart_cell: str = "I3",
    all_charts_dict: Optional[Dict[str, plt.Figure]] = None,
) -> io.BytesIO:
    """
    모든 분석 데이터프레임과 사이트에서 생성된 전체 시각화 차트를 결합한 완성형 멀티 시트 엑셀 파일을 생성합니다.

    Args:
        data_dict: {"시트명": pd.DataFrame, ...}
        charts_dict: {"시트명": plt.Figure, ...} (하위 호환용 대표 차트)
        chart_cell: 단일 차트 삽입 시 기준 셀 위치 (기본 "I3")
        all_charts_dict: 사이트에서 생성된 전체 차트 딕셔너리 (제공 시 모든 차트를 시트별로 누락 없이 삽입)

    Returns:
        io.BytesIO: 엑셀 파일 바이너리 스트림
    """
    charts_dict = charts_dict or {}
    all_charts_dict = all_charts_dict or {}
    output = io.BytesIO()

    wb = openpyxl.Workbook()
    if "Sheet" in wb.sheetnames:
        wb.remove(wb["Sheet"])

    theme_colors = {
        "단어빈도_TFIDF": "1E40AF",  # Blue
        "연어분석_Ngram": "065F46",  # Emerald Green
        "토픽모델링_LDA": "7C3AED",  # Purple
        "네트워크_중심성": "B45309",  # Amber
        "기타_시각화": "334155",     # Slate
    }

    # all_charts_dict의 모든 차트를 시트별로 그룹핑하여 단 1장도 누락되지 않도록 구성
    grouped_charts: Dict[str, List[Tuple[str, plt.Figure]]] = {}
    for c_key, c_fig in all_charts_dict.items():
        if c_fig is None:
            continue
        target_sheet = _classify_chart_to_sheet(c_key)
        grouped_charts.setdefault(target_sheet, []).append((c_key, c_fig))

    used_chart_sheets = set()

    for sheet_name, df in data_dict.items():
        if df is None or df.empty:
            continue

        clean_sheet_name = sheet_name[:31]
        ws = wb.create_sheet(title=clean_sheet_name)

        # 1. 데이터 입력
        ws.append(list(df.columns))
        for _, row in df.iterrows():
            ws.append([None if pd.isna(v) else v for v in row])

        # 2. 스타일 서식 적용
        color = theme_colors.get(sheet_name, "1E3A8A")
        style_worksheet(ws, df, header_fill_color=color)

        # 데이터 표와 겹치지 않는 시작 열 계산 (최소 I열=9, 표가 넓으면 마지막 열 + 2칸)
        start_col_idx = max(len(df.columns) + 2, 9)

        # 3. 해당 시트에 속한 모든 차트 삽입 (all_charts_dict 우선, 없으면 charts_dict 폴백)
        if sheet_name in grouped_charts and grouped_charts[sheet_name]:
            _insert_multiple_charts(ws, grouped_charts[sheet_name], start_col_idx=start_col_idx, start_row=2)
            used_chart_sheets.add(sheet_name)
        elif sheet_name in charts_dict and charts_dict[sheet_name] is not None:
            insert_chart_to_sheet(ws, charts_dict[sheet_name], cell_pos=chart_cell)

    # 데이터 시트는 없지만 생성된 차트만 존재하는 그룹(또는 미분류 차트)이 있다면 별도 시트로 추가해 100% 누락 방지
    for c_sheet, c_list in grouped_charts.items():
        if c_sheet not in used_chart_sheets and c_list:
            ws_extra = wb.create_sheet(title=f"{c_sheet[:25]}_차트")
            ws_extra["A1"] = f"📊 {c_sheet} 시각화 모음"
            ws_extra["A1"].font = Font(name="맑은 고딕", size=13, bold=True, color="1E3A8A")
            _insert_multiple_charts(ws_extra, c_list, start_col_idx=1, start_row=3)

    if not wb.sheetnames:
        ws = wb.create_sheet(title="결과없음")
        ws.cell(row=1, column=1, value="분석 결과 데이터가 존재하지 않습니다.")

    wb.save(output)
    output.seek(0)
    return output


def create_charts_zip(
    charts_dict: Dict[str, plt.Figure],
    dpi: int = 200,
) -> io.BytesIO:
    """
    분석 과정에서 생성된 모든 Matplotlib 시각화 차트를 고화질 PNG 파일로 변환하여
    하나의 ZIP 파일로 압축 생성합니다.

    Args:
        charts_dict: {"차트_식별명": plt.Figure, ...}
        dpi: PNG 저장 해상도 (기본 200 DPI)

    Returns:
        io.BytesIO: ZIP 파일 바이너리 스트림
    """
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, fig in charts_dict.items():
            if fig is None:
                continue
            if isinstance(fig, (bytes, bytearray)):
                img_bytes = bytes(fig)
            else:
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", dpi=dpi, bbox_inches="tight")
                img_bytes = img_buf.getvalue()

            # 안전한 파일명 생성
            safe_name = name.replace(" ", "_").replace("/", "_")
            zf.writestr(f"{safe_name}.png", img_bytes)

    zip_buffer.seek(0)
    return zip_buffer
