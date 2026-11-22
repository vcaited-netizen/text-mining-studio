"""
토픽-인사이트 합성 하네스 단위 테스트 (tests/test_lda_insight_harness.py)
"""
import sys
from pathlib import Path

# 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.lda_analyzer import (
    generate_dynamic_topic_title,
    generate_structured_topic_insights,
    find_optimal_k,
    run_optimal_lda,
)

def test_lda_insight_synthesis():
    # 샘플 코퍼스
    doc_tokens = [
        ["인공지능", "고교학점제", "학생", "진로", "맞춤형", "선택"],
        ["고교학점제", "교원", "연수", "역량", "운영", "지원"],
        ["학교생활기록부", "기록", "평가", "신뢰도", "대입", "공정성"],
        ["생기부", "기재", "격차", "종합전형", "투명성", "보장"],
        ["인공지능", "디지털", "교과서", "플랫폼", "인프라", "구축"],
    ]
    raw_corpus = [
        "최근 교육부는 인공지능 기반 고교학점제 도입을 통해 학생 맞춤형 진로 설계를 추진하고 있다.",
        "고교학점제의 성공적 안착을 위해 교원들의 전문성 신장 연수와 행정적 운영 지원을 확대한다.",
        "학교생활기록부 기록의 공정성과 평가 신뢰도를 높여 대학입시의 투명성을 강화해야 한다.",
        "현장에서는 생기부 기재 격차를 해소하고 학생부 종합전형의 신뢰를 회복해야 한다는 지적이 나온다.",
        "인공지능 및 디지털 교과서 활용을 위한 학교 내 디지털 플랫폼 인프라 구축이 시급하다.",
    ]

    # 1. run_optimal_lda 실행 검증
    topic_df, insights_dict, fig_bars, fig_pie, summary_text = run_optimal_lda(
        doc_tokens,
        raw_corpus=raw_corpus,
        num_topics=2,
        top_words_count=5,
    )

    assert not topic_df.empty, "토픽 결과 데이터프레임 생성 실패"
    assert len(insights_dict) == 2, "2개 토픽 딕셔너리 생성 실패"
    assert fig_bars is not None, "바 차트 생성 실패"
    assert fig_pie is not None, "점유율 도넛 차트 생성 실패"
    assert len(summary_text) > 20, "종합 총평 생성 실패"

    # 2. 각 토픽 데이터 구조 검증
    for t_idx, t_data in insights_dict.items():
        assert "title" in t_data, f"Topic #{t_idx} 제목 누락"
        assert "prevalence" in t_data, f"Topic #{t_idx} 점유율 누락"
        assert t_data["prevalence"] > 0, f"Topic #{t_idx} 점유율이 0임"
        assert "context" in t_data, f"Topic #{t_idx} 현황 맥락 누락"
        assert "risk" in t_data, f"Topic #{t_idx} 리스크 요인 누락"
        assert "action" in t_data, f"Topic #{t_idx} 실무 제언 누락"
        assert "exemplars" in t_data, f"Topic #{t_idx} 대표 발췌문 누락"
        assert len(t_data["exemplars"]) > 0, f"Topic #{t_idx} 대표 발췌문이 비어있음"
        print(f"✅ Topic #{t_idx}: {t_data['title']} (점유율: {t_data['prevalence']:.1f}%)")
        print(f"   - 대표 문맥 발췌: \"{t_data['exemplars'][0][:30]}...\"")
        print(f"   - 핵심 병목/리스크: {t_data['risk'][:40]}...")

    print("\n🎉 토픽-인사이트 합성 하네스(Topic-to-Insight Synthesis) 단위 테스트 100% 통과!")

if __name__ == "__main__":
    test_lda_insight_synthesis()
