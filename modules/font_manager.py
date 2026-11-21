"""
한글 폰트 관리 모듈 (modules/font_manager.py)

기능:
1. NanumBarunGothic 폰트 자동 탐색 및 로컬/온라인 다운로드 캐싱
2. Matplotlib 한글 폰트 및 마이너스 부호(-) 깨짐 방지 설정
3. OS별(Windows, Mac, Linux/Streamlit Cloud) Fallback 한글 폰트 지원
4. WordCloud 등 서드파티 라이브러리용 폰트 파일 실제 경로(font_path) 제공
"""

import sys
import logging
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

logger = logging.getLogger(__name__)

# 기본 폰트 다운로드 URL (네이버 나눔바른고딕 TTF)
NANUM_BARUN_GOTHIC_URL = (
    "https://github.com/google/fonts/raw/main/ofl/nanumbarungothic/NanumBarunGothic-Regular.ttf"
)

# 기본 에셋 및 폰트 저장 경로
BASE_DIR = Path(__file__).resolve().parent.parent
FONT_DIR = BASE_DIR / "assets" / "fonts"
NANUM_BARUN_GOTHIC_PATH = FONT_DIR / "NanumBarunGothic.ttf"


def ensure_font_dir() -> Path:
    """폰트 저장 디렉토리를 생성하고 경로를 반환합니다."""
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    return FONT_DIR


def download_nanum_font(target_path: Path = NANUM_BARUN_GOTHIC_PATH) -> bool:
    """
    나눔바른고딕 폰트 파일이 로컬에 없는 경우 안전하게 다운로드합니다.
    다운로드 실패 시 False를 반환합니다.
    """
    if target_path.exists() and target_path.stat().st_size > 10000:
        return True

    try:
        import requests
        logger.info(f"나눔바른고딕 폰트 다운로드 시작: {NANUM_BARUN_GOTHIC_URL}")
        ensure_font_dir()
        response = requests.get(NANUM_BARUN_GOTHIC_URL, timeout=15)
        response.raise_for_status()

        with open(target_path, "wb") as f:
            f.write(response.content)
        logger.info(f"나눔바른고딕 폰트 다운로드 완료: {target_path}")
        return True
    except Exception as e:
        logger.warning(f"나눔바른고딕 폰트 다운로드 실패: {e}")
        return False


def setup_korean_font(preferred_font: str = "NanumBarunGothic") -> str:
    """
    Matplotlib에 한글 폰트를 설정하고 음수 기호 깨짐을 방지합니다.

    Returns:
        str: 최종 설정된 폰트 이름
    """
    ensure_font_dir()
    applied_font_name = "sans-serif"

    # 1. assets/fonts/NanumBarunGothic.ttf 확인 또는 다운로드
    font_file_available = NANUM_BARUN_GOTHIC_PATH.exists()
    if not font_file_available:
        font_file_available = download_nanum_font(NANUM_BARUN_GOTHIC_PATH)

    if font_file_available and NANUM_BARUN_GOTHIC_PATH.exists():
        try:
            fm.fontManager.addfont(str(NANUM_BARUN_GOTHIC_PATH))
            font_prop = fm.FontProperties(fname=str(NANUM_BARUN_GOTHIC_PATH))
            applied_font_name = font_prop.get_name()
            plt.rcParams["font.family"] = applied_font_name
            plt.rcParams["font.sans-serif"] = [applied_font_name, "Malgun Gothic", "NanumGothic", "AppleGothic", "DejaVu Sans", "sans-serif"]
            logger.info(f"로컬 폰트 적용 성공: {applied_font_name}")
        except Exception as e:
            logger.warning(f"로컬 폰트 등록 실패, 시스템 폰트로 대체: {e}")
            applied_font_name = _fallback_system_font()
    else:
        # 2. 시스템 폰트 탐색 및 적용
        applied_font_name = _fallback_system_font()

    # font.sans-serif 최우선 순위 등록 (NetworkX 등 라이브러리 기본 sans-serif 폰트 깨짐 원천 방지)
    plt.rcParams["font.sans-serif"] = [applied_font_name, "Malgun Gothic", "NanumGothic", "AppleGothic", "DejaVu Sans", "sans-serif"]
    # 마이너스 기호 깨짐 방지 (필수 설정)
    plt.rcParams["axes.unicode_minus"] = False

    return applied_font_name


def _fallback_system_font() -> str:
    """OS 환경에 맞는 시스템 한글 폰트를 검색하여 설정합니다."""
    available_fonts = {f.name for f in fm.fontManager.ttflist}

    candidate_fonts = [
        "NanumBarunGothic",
        "NanumGothic",
        "Malgun Gothic",        # Windows
        "AppleGothic",          # macOS
        "Noto Sans CJK KR",     # Linux/Debian
        "Noto Sans KR",
        "Gulim",
        "Dotum",
    ]

    for candidate in candidate_fonts:
        if candidate in available_fonts:
            plt.rcParams["font.family"] = candidate
            return candidate

    # OS별 강제 기본값
    if sys.platform.startswith("win"):
        plt.rcParams["font.family"] = "Malgun Gothic"
        return "Malgun Gothic"
    elif sys.platform == "darwin":
        plt.rcParams["font.family"] = "AppleGothic"
        return "AppleGothic"
    else:
        plt.rcParams["font.family"] = "sans-serif"
        return "sans-serif"


def get_font_properties() -> fm.FontProperties:
    """Matplotlib 렌더링 시 명시적으로 전달할 수 있는 FontProperties 인스턴스를 반환합니다."""
    if NANUM_BARUN_GOTHIC_PATH.exists():
        return fm.FontProperties(fname=str(NANUM_BARUN_GOTHIC_PATH))
    font_name = setup_korean_font()
    return fm.FontProperties(family=font_name)


def get_font_path() -> str:
    """WordCloud 등 폰트 파일 경로가 필요한 모듈을 위해 폰트 절대 경로를 반환합니다."""
    if NANUM_BARUN_GOTHIC_PATH.exists():
        return str(NANUM_BARUN_GOTHIC_PATH)
    
    # 윈도우 기본 폰트 경로 확인
    if sys.platform.startswith("win"):
        win_malgun = Path("C:/Windows/Fonts/malgun.ttf")
        if win_malgun.exists():
            return str(win_malgun)
    elif sys.platform == "darwin":
        mac_apple = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
        if mac_apple.exists():
            return str(mac_apple)

    # 기본 다운로드 재시도
    download_nanum_font(NANUM_BARUN_GOTHIC_PATH)
    if NANUM_BARUN_GOTHIC_PATH.exists():
        return str(NANUM_BARUN_GOTHIC_PATH)

    return ""


# 모듈 임포트 시 기본 환경 초기화
setup_korean_font()
