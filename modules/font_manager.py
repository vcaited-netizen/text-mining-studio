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

# 100% 로컬 오프라인 폰트 전용 모드 (외부 네트워크 트래픽 발생 0건 보장)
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
    외부 네트워크 트래픽 차단 모드:
    원격 네트워크를 통한 폰트 자동 다운로드를 전면 중지하고,
    오직 로컬에 이미 파일이 존재하는 경우에만 True를 반환합니다.
    """
    if target_path.exists() and target_path.stat().st_size > 10000:
        return True
    return False


def setup_korean_font(preferred_font: str = "NanumBarunGothic") -> str:
    """
    Matplotlib에 한글 폰트를 설정하고 음수 기호 깨짐을 방지합니다.
    외부 네트워크 트래픽을 전혀 발생시키지 않고, 100% 로컬 시스템 폰트만 안전하게 활용합니다.

    Returns:
        str: 최종 설정된 폰트 이름
    """
    applied_font_name = "sans-serif"

    # 1. 로컬 assets/fonts/에 파일이 이미 있는 경우 우선 적용
    if NANUM_BARUN_GOTHIC_PATH.exists() and NANUM_BARUN_GOTHIC_PATH.stat().st_size > 10000:
        try:
            fm.fontManager.addfont(str(NANUM_BARUN_GOTHIC_PATH))
            font_prop = fm.FontProperties(fname=str(NANUM_BARUN_GOTHIC_PATH))
            applied_font_name = font_prop.get_name()
            plt.rcParams["font.family"] = applied_font_name
            plt.rcParams["font.sans-serif"] = [applied_font_name, "Malgun Gothic", "NanumGothic", "AppleGothic", "DejaVu Sans", "sans-serif"]
            logger.info(f"로컬 번들 폰트 적용: {applied_font_name}")
            plt.rcParams["axes.unicode_minus"] = False
            return applied_font_name
        except Exception as e:
            logger.warning(f"로컬 번들 폰트 등록 실패, 시스템 폰트로 대체: {e}")

    # 2. 외부 트래픽 없이 로컬 시스템 폰트 탐색 및 즉시 적용
    applied_font_name = _fallback_system_font()
    plt.rcParams["font.sans-serif"] = [applied_font_name, "Malgun Gothic", "NanumGothic", "AppleGothic", "DejaVu Sans", "sans-serif"]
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
    """WordCloud 등 폰트 파일 경로가 필요한 모듈을 위해 로컬 시스템 폰트 절대 경로를 반환합니다. (외부 트래픽 시도 0건 보장)"""
    if NANUM_BARUN_GOTHIC_PATH.exists() and NANUM_BARUN_GOTHIC_PATH.stat().st_size > 10000:
        return str(NANUM_BARUN_GOTHIC_PATH)

    # 1. 윈도우 기본 폰트 경로 확인
    if sys.platform.startswith("win"):
        win_candidates = [
            Path("C:/Windows/Fonts/malgun.ttf"),
            Path("C:/Windows/Fonts/malgunbd.ttf"),
            Path("C:/Windows/Fonts/gulim.ttc"),
            Path("C:/Windows/Fonts/batang.ttc"),
        ]
        for font_p in win_candidates:
            if font_p.exists():
                return str(font_p)

    # 2. macOS 기본 폰트 경로 확인
    elif sys.platform == "darwin":
        mac_candidates = [
            Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
            Path("/Library/Fonts/AppleGothic.ttf"),
        ]
        for font_p in mac_candidates:
            if font_p.exists():
                return str(font_p)

    # 3. Linux/기타 기본 폰트 경로 확인
    else:
        linux_candidates = [
            Path("/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf"),
            Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ]
        for font_p in linux_candidates:
            if font_p.exists():
                return str(font_p)

    # Matplotlib fontManager에 캐싱된 폰트 파일 경로 탐색
    try:
        font_name = setup_korean_font()
        matched = fm.findfont(font_name, fallback_to_default=True)
        if matched and Path(matched).exists():
            return str(matched)
    except Exception:
        pass

    return ""


# 모듈 임포트 시 기본 환경 초기화
setup_korean_font()
