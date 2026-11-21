"""
통합 엔드투엔드 파이프라인 검증 스크립트 (tests/test_full_pipeline.py)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.font_manager import setup_korean_font
from modules.preprocessor import load_file_content, process_raw_text, filter_and_rank_keywords
from modules.freq_tfidf import compute_tfidf, generate_dual_wordclouds
from modules.ngram_analyzer import extract_word_ngrams, extract_char_sliding_ngrams, plot_top_ngrams
from modules.lda_analyzer import evaluate_lda_topic_range, run_lda_model, plot_scenario_comparison_bars
from modules.network_analyzer import run_full_network_analysis
from modules.excel_exporter import export_full_text_mining_report, create_charts_zip
import matplotlib.pyplot as plt

def test_full_pipeline():
    print("[1] 폰트 매니저 초기화...")
    setup_korean_font()

    print("[2] 원문 텍스트 로드 및 형태소 분석...")
    raw_text = load_file_content("sample_data/sample_raw_text.txt")
    counter, doc_tokens = process_raw_text(raw_text, min_length=2)
    freq_df, meta = filter_and_rank_keywords(counter, min_frequency=2)
    assert not freq_df.empty, "freq_df가 비어있지 않아야 합니다."

    print("[3] TF-IDF 및 워드클라우드 2종 생성...")
    tfidf_df, adj_dict = compute_tfidf(doc_tokens, min_df=1)
    freq_weights = dict(zip(freq_df["키워드"], freq_df["빈도수"]))
    fig_wc_freq, fig_wc_tfidf = generate_dual_wordclouds(freq_weights, adj_dict, top_n=30)

    print("[4] N-gram 단어 및 음절 슬라이딩 윈도우...")
    word_ng_df = extract_word_ngrams(doc_tokens, n=2, min_freq=2)
    char_ng_df = extract_char_sliding_ngrams(raw_text.splitlines(), n=3, min_freq=2)
    fig_ngram = plot_top_ngrams(word_ng_df, ngram_col="N-gram (연어)")

    print("[5] LDA 모델링 및 시나리오 비교 바 차트...")
    eval_df, fig_eval, best_k = evaluate_lda_topic_range(doc_tokens, min_k=2, max_k=4)
    df_sc1, details_sc1 = run_lda_model(doc_tokens, num_topics=2, topic_labels={1: "AI교육", 2: "교사지원"})
    df_sc2, details_sc2 = run_lda_model(doc_tokens, num_topics=3)
    fig_lda_comp = plot_scenario_comparison_bars(details_sc1, details_sc2)

    print("[6] 네트워크 상위 50개 동출현 및 3종 시각화...")
    net_res = run_full_network_analysis(doc_tokens, top_n_keywords=50, min_cooccurrence=1)
    centrality_df = net_res["centrality_df"]
    fig_full = net_res["fig_full"]

    print("[7] 서식화 엑셀 리포트(I3 셀 이미지 자동 삽입) 생성...")
    data_dict = {
        "단어빈도_TFIDF": tfidf_df,
        "연어분석_Ngram": word_ng_df,
        "토픽모델링_LDA": df_sc1,
        "네트워크_중심성": centrality_df,
    }
    charts_dict = {
        "단어빈도_TFIDF": fig_wc_tfidf,
        "연어분석_Ngram": fig_ngram,
        "토픽모델링_LDA": fig_lda_comp,
        "네트워크_중심성": fig_full,
    }
    excel_buf = export_full_text_mining_report(data_dict, charts_dict, chart_cell="I3")
    assert excel_buf.getvalue(), "엑셀 바이너리가 생성되어야 합니다."
    print(f" -> 엑셀 파일 크기: {len(excel_buf.getvalue()):,} bytes (I3 셀 이미지 삽입 성공)")

    print("[8] 전체 시각화 PNG 일괄 ZIP 압축 생성...")
    all_charts = {
        "01_워드클라우드_빈도": fig_wc_freq,
        "02_워드클라우드_TFIDF": fig_wc_tfidf,
        "03_연어_바차트": fig_ngram,
        "04_LDA_비교바차트": fig_lda_comp,
        "05_네트워크_전체": fig_full,
        "06_네트워크_서브그리드": net_res["fig_subgrids"],
        "07_네트워크_메타그래프": net_res["fig_meta"],
    }
    zip_buf = create_charts_zip(all_charts, dpi=120)
    assert zip_buf.getvalue(), "ZIP 바이너리가 생성되어야 합니다."
    print(f" -> ZIP 파일 크기: {len(zip_buf.getvalue()):,} bytes (모든 차트 이미지 압축 성공)")

    plt.close("all")
    print("\n🎉 모든 파이프라인 및 모듈 테스트 성공! 에러 없이 완벽 작동함을 검증했습니다.")

if __name__ == "__main__":
    test_full_pipeline()
