"""
3단계 LDA 및 네트워크/CNM 모듈 단위 테스트 (tests/test_step3.py)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.preprocessor import load_file_content, process_raw_text
from modules.lda_analyzer import evaluate_lda_topic_range, run_lda_model, plot_scenario_comparison_bars
from modules.network_analyzer import run_full_network_analysis
import matplotlib.pyplot as plt

def test_step3_pipeline():
    print("=== [1] 샘플 텍스트 로드 및 전처리 ===")
    sample_path = Path("sample_data/sample_raw_text.txt")
    raw_text = load_file_content(str(sample_path))
    counter, doc_tokens = process_raw_text(raw_text, min_length=2)
    print(f"[OK] 문서 수: {len(doc_tokens)}, 총 단어수: {sum(counter.values())}")

    print("\n=== [2] LDA 토픽 모델링 및 Coherence 평가 ===")
    eval_df, fig_eval, best_k = evaluate_lda_topic_range(doc_tokens, min_k=2, max_k=4)
    print(f"[OK] Coherence 평가 결과 행 수: {len(eval_df)}, 최적 k: {best_k}")
    plt.close(fig_eval)

    df_sc1, details_sc1 = run_lda_model(doc_tokens, num_topics=2, topic_labels={1: "교육혁신", 2: "AI도구"})
    df_sc2, details_sc2 = run_lda_model(doc_tokens, num_topics=3)
    print(f"[OK] 시나리오 1 요약:\n{df_sc1[['토픽 번호', '토픽 명칭(정성해석)']]}")

    fig_comp = plot_scenario_comparison_bars(details_sc1, details_sc2)
    print("[OK] 시나리오 비교 바 차트 생성 완료")
    plt.close(fig_comp)

    print("\n=== [3] 네트워크 및 3종 시각화 ===")
    net_res = run_full_network_analysis(doc_tokens, top_n_keywords=50, min_cooccurrence=1)
    print(f"[OK] 중심성 데이터 행 수: {len(net_res['centrality_df'])}")
    print(f"[OK] 군집 수: {len(net_res['communities'])}")
    plt.close(net_res['fig_full'])
    plt.close(net_res['fig_subgrids'])
    plt.close(net_res['fig_meta'])

    print("\n✨ 3단계 모든 모듈 기능 검증 완료!")

if __name__ == "__main__":
    test_step3_pipeline()
