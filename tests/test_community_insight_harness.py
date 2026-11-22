"""
네트워크 군집 심층 인사이트 하네스 단위 테스트 (tests/test_community_insight_harness.py)
"""
import sys
from pathlib import Path

# 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.network_analyzer import (
    run_full_network_analysis,
    extract_community_exemplars,
)

def test_community_insight_synthesis():
    doc_tokens = [
        ["인공지능", "고교학점제", "학생", "진로", "맞춤형", "선택"],
        ["고교학점제", "교원", "연수", "역량", "운영", "지원"],
        ["학교생활기록부", "기록", "평가", "신뢰도", "대입", "공정성"],
        ["학교생활기록부", "기재", "격차", "종합전형", "투명성", "보장"],
        ["인공지능", "디지털", "교과서", "플랫폼", "인프라", "구축"],
        ["인공지능", "학생", "진로", "플랫폼"],
        ["학교생활기록부", "평가", "대입", "종합전형"],
    ]
    raw_corpus = [
        "최근 교육부는 인공지능 기반 고교학점제 도입을 통해 학생 맞춤형 진로 설계를 추진하고 있다.",
        "고교학점제의 성공적 안착을 위해 교원들의 전문성 신장 연수와 행정적 운영 지원을 확대한다.",
        "학교생활기록부 기록의 공정성과 평가 신뢰도를 높여 대학입시의 투명성을 강화해야 한다.",
        "현장에서는 생기부 기재 격차를 해소하고 학생부 종합전형의 신뢰를 회복해야 한다는 지적이 나온다.",
        "인공지능 및 디지털 교과서 활용을 위한 학교 내 디지털 플랫폼 인프라 구축이 시급하다.",
        "인공지능 교육을 통해 학생들의 맞춤형 진로 탐색을 플랫폼 형태로 지원한다.",
        "학교생활기록부 기반 평가 방식의 신뢰도를 높이고 대입 종합전형을 개편해야 한다.",
    ]

    res = run_full_network_analysis(
        doc_tokens,
        top_n_keywords=20,
        min_cooccurrence=1,
        raw_corpus=raw_corpus,
    )

    assert "comm_insights" in res, "comm_insights 딕셔너리 누락"
    assert "meta_insight_summary" in res, "meta_insight_summary 누락"
    assert len(res["comm_insights"]) > 0, "군집 인사이트가 비어있음"

    for c_idx, c_info in res["comm_insights"].items():
        assert "title" in c_info, f"군집 #{c_idx} 제목 누락"
        assert "role_badge" in c_info, f"군집 #{c_idx} 역할 배지 누락"
        assert "position" in c_info, f"군집 #{c_idx} 포지셔닝 누락"
        assert "dynamics" in c_info, f"군집 #{c_idx} 쟁점 역학 누락"
        assert "strategy" in c_info, f"군집 #{c_idx} 전략 제언 누락"
        print(f"✅ 군집 #{c_idx}: {c_info['title']} ({c_info['role_badge']})")
        print(f"   - 포지셔닝: {c_info['position'][:40]}...")
        print(f"   - 전략 제언: {c_info['strategy'][:40]}...")
        if c_info["exemplars"]:
            print(f"   - 대표 문맥 발췌: \"{c_info['exemplars'][0][:30]}...\"")

    print(f"\n✅ 군집 간 메타 상호연계 총평:\n{res['meta_insight_summary'][:100]}...")
    print("\n🎉 네트워크 군집 심층 인사이트 하네스 단위 테스트 100% 통과!")

if __name__ == "__main__":
    test_community_insight_synthesis()
