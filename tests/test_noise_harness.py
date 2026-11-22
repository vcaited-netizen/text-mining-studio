"""
스마트 노이즈 필터링 하네스 단위 테스트 (tests/test_noise_harness.py)
"""
import sys
import os
from pathlib import Path

# 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.preprocessor import (
    clean_structural_noise,
    clean_text,
    KoreanNLPPreprocessor,
    filter_document_frequency_outliers,
    NoiseFilteringHarness,
    process_raw_text,
)

def test_structural_noise_cleaning():
    raw_sample = """
    [서울=연합뉴스 홍길동 기자] 최근 인공지능 기술이 급격히 발전하고 있다.
    자세한 내용은 https://ai-tech.org 또는 contact@deepmind.com 으로 문의바랍니다.
    문의전화 02-1234-5678, 작성일 2024년 5월 12일 14시 30분.
    무단 전재 및 재배포 금지.
    """
    cleaned = clean_structural_noise(raw_sample)
    
    # 검증: URL, 이메일, 전화번호, 바이라인, 날짜 소거 여부
    assert "https://" not in cleaned, "URL 미제거"
    assert "contact@deepmind.com" not in cleaned, "이메일 미제거"
    assert "02-1234-5678" not in cleaned, "전화번호 미제거"
    assert "2024년" not in cleaned, "날짜 미제거"
    assert "홍길동 기자" not in cleaned, "바이라인 미제거"
    print("✅ 1단계 구조적 노이즈 소거 테스트 통과")

def test_numeric_and_unit_filtering():
    sample_text = "우리 회사는 1위 목표를 위해 10개 프로젝트와 50억원 예산을 투입해 2024년 사업을 추진한다."
    prep = KoreanNLPPreprocessor()
    res = prep.extract_keywords_and_ngrams(sample_text)
    keywords = set(res["tokens"])

    # 1위, 10개, 50억원, 2024년, 추진 등이 키워드에서 배제되었는지 검증
    for forbidden in ["1위", "10개", "50억원", "2024년", "추진"]:
        assert forbidden not in keywords, f"금지 단어 '{forbidden}'이 키워드에 포함됨"
    
    # '프로젝트', '예산', '사업' 등 의미 있는 키워드는 보존
    assert "프로젝트" in keywords, "'프로젝트' 보존 실패"
    assert "예산" in keywords, "'예산' 보존 실패"
    print("✅ 2단계 & 3단계 계량 단위 및 상투어/공허명사 차단 테스트 통과")

def test_max_df_outlier_filtering():
    # 4개 문서 모두에 '연구'라는 단어가 들어가고, 세부 주제가 다른 코퍼스
    corpus = [
        ["연구", "인공지능", "딥러닝"],
        ["연구", "자연어처리", "형태소"],
        ["연구", "컴퓨터비전", "객체인식"],
        ["연구", "음성인식", "신경망"],
    ]
    # max_df_ratio 0.85 -> 4개 중 4개(100%)에 등장한 '연구'는 도메인 배경어로 제거되어야 함
    filtered, outliers = filter_document_frequency_outliers(corpus, max_df_ratio=0.85)
    assert "연구" in outliers, "배경어 '연구' 식별 실패"
    for doc in filtered:
        assert "연구" not in doc, "필터링 후 문서에 '연구'가 여전히 잔존함"
    print("✅ 4단계 통계적 배경어(Max-DF Outlier) 필터링 테스트 통과")

def test_full_harness():
    sample_corpus = [
        "[홍길동 기자] 본 연구는 인공지능 기반 고교학점제 운영 현황을 살펴본다. 2024.05.01",
        "자세한 사항은 http://test.com 참고. 학생 맞춤형 교육과정을 추진한다.",
        "인공지능 교육을 통해 학생들의 문제해결력을 신장한다.",
    ]
    harness = NoiseFilteringHarness()
    result = harness.process_corpus(sample_corpus, min_length=2)
    kw_counts = result["keyword_counts"]
    
    # '기자', 'http', '사항', '현황', '추진' 등이 제거되었는지
    for junk in ["기자", "사항", "현황", "추진"]:
        assert junk not in kw_counts, f"잡음 '{junk}'이 카운트에 잔존"
    print("✅ 통합 NoiseFilteringHarness 코퍼스 파이프라인 통과")

if __name__ == "__main__":
    test_structural_noise_cleaning()
    test_numeric_and_unit_filtering()
    test_max_df_outlier_filtering()
    test_full_harness()
    print("\n🎉 모든 4단계 노이즈 필터링 하네스 테스트 100% 통과!")
