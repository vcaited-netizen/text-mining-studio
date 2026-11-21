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
import zipfile
import tempfile
from pathlib import Path
from typing import Dict, Optional, Any, List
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

    # 2. 데이터 셀 서식 적용
    for row_idx in range(2, len(df) + 2):
        ws.row_dimensions[row_idx].height = 20
        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = data_font
            cell.border = thin_border
            val = cell.value
            if isinstance(val, (int, float)):
                cell.alignment = data_align_right
            else:
                cell.alignment = data_align_center

    # 3. 열 너비 자동 계산 (한글/특수문자 길이 보정)
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            length = sum(2 if ord(c) > 127 else 1 for c in val_str)
            if length > max_len:
                max_len = length
        ws.column_dimensions[col_letter].width = max(max_len + 4, 12)


def insert_chart_to_sheet(
    ws: Any,
    fig: Optional[plt.Figure],
    cell_pos: str = "I3",
    width_px: int = 620,
) -> None:
    """
    Matplotlib Figure 객체를 고해상도 PNG로 렌더링하여 워크시트의 특정 셀(기본 I3)에 삽입합니다.
    """
    if fig is None:
        return

    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png", dpi=140, bbox_inches="tight")
    img_buf.seek(0)

    try:
        xl_img = OpenpyxlImage(img_buf)
        xl_img.width = width_px
        # 원본 종횡비 유지
        fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
        xl_img.height = int(width_px * (fig_h / fig_w)) if fig_w > 0 else 400
        ws.add_image(xl_img, cell_pos)
    except Exception as e:
        # 이미지 삽입 오류 시 시트 저장에 영향을 주지 않도록 예외 처리
        pass


def export_full_text_mining_report(
    data_dict: Dict[str, pd.DataFrame],
    charts_dict: Optional[Dict[str, plt.Figure]] = None,
    chart_cell: str = "I3",
) -> io.BytesIO:
    """
    모든 분석 데이터프레임과 시각화 차트를 결합한 완성형 멀티 시트 엑셀 파일을 생성합니다.

    Args:
        data_dict: {"시트명": pd.DataFrame, ...}
        charts_dict: {"시트명": plt.Figure, ...}
        chart_cell: 차트 이미지가 배치될 기준 셀 위치 (기본 "I3")

    Returns:
        io.BytesIO: 엑셀 파일 바이너리 스트림
    """
    charts_dict = charts_dict or {}
    output = io.BytesIO()

    wb = openpyxl.Workbook()
    if "Sheet" in wb.sheetnames:
        wb.remove(wb["Sheet"])

    theme_colors = {
        "단어빈도_TFIDF": "1E40AF",  # Blue
        "연어분석_Ngram": "065F46",  # Emerald Green
        "토픽모델링_LDA": "7C3AED",  # Purple
        "네트워크_중심성": "B45309",  # Amber
    }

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

        # 3. 차트 이미지 I3 셀 삽입
        if sheet_name in charts_dict and charts_dict[sheet_name] is not None:
            insert_chart_to_sheet(ws, charts_dict[sheet_name], cell_pos=chart_cell)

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
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=dpi, bbox_inches="tight")
            img_buf.seek(0)

            # 안전한 파일명 생성
            safe_name = name.replace(" ", "_").replace("/", "_")
            zf.writestr(f"{safe_name}.png", img_buf.getvalue())

    zip_buffer.seek(0)
    return zip_buffer
