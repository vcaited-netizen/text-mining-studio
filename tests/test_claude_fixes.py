"""
클로드 리뷰 3대 핵심 수정사항 TDD 검증 테스트 (tests/test_claude_fixes.py)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import modules.preprocessor as prep_mod
from modules.network_analyzer import build_top50_cooccurrence_graph, compute_centralities


def test_1_network_zero_edges_and_betweenness_distance():
    # 1-a: 연결(엣지)이 0개일 때 KeyError 없이 정상 반환되어야 함
    doc_tokens = [["사과", "바나나"], ["포도", "딸기"]]
    G_empty, edge_df_empty = build_top50_cooccurrence_graph(doc_tokens, min_cooccurrence=10)
    assert len(G_empty.edges) == 0
    assert list(edge_df_empty.columns) == ["단어1", "단어2", "동출현빈도"]
    cent_empty = compute_centralities(G_empty)
    assert len(cent_empty) == len(G_empty.nodes)

    # 1-b: 매개중심성 거리 역수(distance=1/weight) 검증
    # A-B가 10번 동출현(매우 가까움, distance=0.1), A-C와 C-B는 각 1번 동출현(멀음, distance=1.0+1.0=2.0)
    # 따라서 A-B 직통 경로가 최단 경로이며 중간다리 C의 매개중심성은 0.0이어야 함.
    docs_weighted = [["A", "B"]] * 10 + [["A", "C"], ["C", "B"]]
    G_w, _ = build_top50_cooccurrence_graph(docs_weighted, min_cooccurrence=1)
    cent_w = compute_centralities(G_w)
    c_bet = float(cent_w.loc[cent_w["키워드"] == "C", "매개중심성"].iloc[0])
    assert c_bet == 0.0, f"Expected C betweenness == 0.0 (via distance=1/weight), got {c_bet}"


def test_2_app_csv_utf8_sig_bytes_encoding():
    app_src = (Path(__file__).parent.parent / "app.py").read_text(encoding="utf-8")
    to_csv_lines = [line.strip() for line in app_src.splitlines() if ".to_csv(" in line]
    assert len(to_csv_lines) > 0, "No to_csv calls found in app.py"
    for line in to_csv_lines:
        assert '.to_csv(index=False).encode("utf-8-sig")' in line, f"Bad CSV export line: {line}"


def test_3_preprocessor_no_structural_noise_strip_when_disabled():
    call_count = 0
    orig_fn = prep_mod.clean_structural_noise

    def spy_clean_structural_noise(text: str) -> str:
        nonlocal call_count
        call_count += 1
        return orig_fn(text)

    prep_mod.clean_structural_noise = spy_clean_structural_noise
    try:
        prep_mod.process_raw_text(
            "웹사이트 https://example.com 방문 2024년 5월 12일 테스트",
            strip_structural_noise=False,
            apply_df_filter=False,
        )
    finally:
        prep_mod.clean_structural_noise = orig_fn

    assert call_count == 0, f"clean_structural_noise was called {call_count} times even when strip_structural_noise=False"


if __name__ == "__main__":
    failures = 0
    for fn in [
        test_1_network_zero_edges_and_betweenness_distance,
        test_2_app_csv_utf8_sig_bytes_encoding,
        test_3_preprocessor_no_structural_noise_strip_when_disabled,
    ]:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as e:
            failures += 1
            print(f"[FAIL] {fn.__name__}: {type(e).__name__}: {e}")
    sys.exit(failures)
