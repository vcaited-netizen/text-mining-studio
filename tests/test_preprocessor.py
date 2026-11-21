"""
모듈 기능 단위 검증 테스트 스크립트 (tests/test_preprocessor.py)
"""

import sys
from pathlib import Path

# 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.font_manager import setup_korean_font, get_font_properties
from modules.preprocessor import (
    load_file_content,
    detect_data_type,
    process_raw_text,
    parse_keyword_table,
    filter_and_rank_keywords,
    KoreanNLPPreprocessor,
    HITLWorkflowRunner,
)
import matplotlib.pyplot as plt


def test_font_manager():
    print("=== [1] Font Manager 테스트 ===")
    font_name = setup_korean_font()
    print(f"[OK] 설정된 폰트 이름: {font_name}")
    print(f"[OK] axes.unicode_minus: {plt.rcParams['axes.unicode_minus']}")
    assert plt.rcParams["axes.unicode_minus"] is False, "unicode_minus가 False여야 합니다."
    prop = get_font_properties()
    print(f"[OK] FontProperties 객체 획득: {prop.get_name()}")


def test_korean_nlp_and_hitl():
    print("\n=== [2] 0-Gap 형태소 분석 및 LangGraph HITL 하네스 테스트 ===")
    sample_text = """
    최근 교육부는 중고등 교육 혁신과 학생 맞춤형 진로 설계를 위해 고교학점제 도입을 전면 추진하고 있다.
    고교 학생들의 학점제 운영 역량을 신장하기 위해 교원 연수를 확대한다.
    특히 중·고등 연계 교육을 강화하고, 학교생활기록부 기록의 신뢰도를 높인다.
    현장에서는 생기부 기재 격차를 줄이고 학생부 종합전형의 투명성을 확보해야 한다는 지적이 나온다.
    """
    # 1. 0-Gap 전처리
    prep = KoreanNLPPreprocessor()
    res = prep.extract_keywords_and_ngrams(sample_text)
    print("Top 키워드:", list(res["keyword_counts"].items())[:7])
    print("Top 2-gram (물리적 인접 보존):", res["bigrams"][:3])

    assert "고교학점제" in res["keyword_counts"], "'고교학점제'가 0-Gap 단일 복합명사로 보존되어야 합니다."
    assert "학교생활기록부" in res["keyword_counts"], "'학교생활기록부'가 0-Gap 단일 복합명사로 보존되어야 합니다."

    # 2. HITL 하네스
    runner = HITLWorkflowRunner()
    tid, state = runner.start_until_review(sample_text)
    print(f"[*] Thread ID: {tid}")
    print("[*] AI 제안 규칙들 (Interrupt 시점):")
    for prop in state.get("ai_suggestions", []):
        print(f"    - {prop['variants']} -> 대표어: {prop['canonical_form']} ({prop['reason']})")

    user_approved = state.get("ai_suggestions", [])
    final_state = runner.resume_with_decision(tid, user_approved)
    print("\n[*] 최종 파이프라인 완료 결과:")
    print("최종 키워드 수렴 결과:", list(final_state["final_output"]["final_keywords"].items())[:7])
    print("✅ 0-Gap 복합명사 및 HITL 어휘 수렴 검증 완료!")


if __name__ == "__main__":
    test_font_manager()
    test_korean_nlp_and_hitl()
