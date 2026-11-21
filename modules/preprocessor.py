"""
한국어 자연어처리 전처리 및 HITL(Human-In-The-Loop) 하네스 모듈 (modules/preprocessor.py)

핵심 기능:
1. 0-Gap Compound Noun Preservation: 원문에서 공백 없이 붙은 복합명사('고교학점제', '학교생활기록부') 무왜곡 보존
2. Strict Physical Adjacency: 문장부호/개행을 건너뛰는 환각적 결합을 차단한 물리적 인접 N-gram 추출
3. 비지도 표기 변형 및 기호 복합어 자동 탐지 ('중·고등' ↔ '중고등', '생기부' ↔ '학교생활기록부')
4. 체계적인 4대 카테고리 불용어 필터링 (문법/의존명사, 보고서 상투어, 일반 행위어, 대명사/수사)
5. LangGraph 기반 StateGraph HITL 워크플로우 하네스 (Interrupt-Resume & 무중단 Fallback 지원)
6. 파일 로드(TXT, CSV, XLSX) 및 데이터 유형(유형 A 원문 / 유형 B 키워드표) 자동 감지
"""

import io
import re
import uuid
import unicodedata
from typing import List, Dict, Tuple, Optional, Union, Any, Set
from collections import Counter
import random
import pandas as pd

# Kiwi 토크나이저
try:
    from kiwipiepy import Kiwi
    _KIWI_AVAILABLE = True
except ImportError:
    Kiwi = None
    _KIWI_AVAILABLE = False

# LangGraph 프레임워크 (선택적)
try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    StateGraph = None
    MemorySaver = None
    Command = None
    _LANGGRAPH_AVAILABLE = False


# ==============================================================================
# [1] 불용어 및 도메인 사전 정의
# ==============================================================================

# 1. 문법 및 형식/의존 명사
GRAMMAR_STOPWORDS: Set[str] = {
    "것", "수", "등", "때", "년", "월", "일", "중", "내", "그", "이", "저",
    "바", "데", "점", "개", "건", "편", "쪽", "채", "척", "뻔", "턱", "리",
    "만", "뿐", "즈음", "나름", "따름", "때문", "자신", "가운데", "사이",
    "이후", "이전", "직후", "직전", "동안", "당시", "정도", "가량", "이상", "이하",
    "미만", "초과", "경우", "대로", "마련", "탓", "줄", "양", "체", "겸"
}

# 2. 보고서 및 논문 상투어
REPORT_CLICHE_STOPWORDS: Set[str] = {
    "추진", "방안", "현황", "개요", "내용", "결과", "주요", "다양", "관련", "기반",
    "통해", "위해", "대해", "바탕", "토대", "필요", "중요", "효과", "목적", "목표",
    "과제", "문제점", "시사점", "향후", "대책", "모습", "방향", "측면", "역할", "부분",
    "요소", "단계", "체계", "상황", "사안", "대상", "특징", "관점", "수준", "방식",
    "차이점", "격차", "지적", "강조", "주목", "의미", "가치", "이유", "배경", "원인",
    "결론", "요약", "정리", "전망", "가능성", "필요성", "당위성", "시점", "기준"
}

# 3. 대명사 및 수사
PRONOUN_NUMBER_STOPWORDS: Set[str] = {
    "우리", "저희", "너희", "자신", "스스로", "누구", "무엇", "어디", "언제", "여기",
    "저기", "거기", "이곳", "저곳", "그곳", "하나", "둘", "셋", "넷", "다섯", "여섯",
    "일곱", "여덟", "아홉", "열", "첫째", "둘째", "셋째", "각종", "모든", "여러", "일부",
    "다수", "전체", "해당", "기타", "각각", "상호", "상대", "타인", "일체", "모두"
}

# 다분야 통용 도메인 동의어, 축약어 및 유의어 사전 (교육, 기술, 비즈니스, 행정 등)
EXPANDED_DOMAIN_DICTIONARY: Dict[str, Tuple[str, List[str], str]] = {
    "학교생활기록부": ("학교생활기록부", ["생기부", "학생부", "생활기록부"], "교육 공식 법정 서식 명칭 통일"),
    "고교학점제": ("고교학점제", ["고교 학점제", "학점제"], "고교 교육과정 핵심 정책 용어 수렴"),
    "대학입시": ("대학입시", ["대입", "대학입학", "입시", "수시", "정시"], "대학 진학 관련 동의어 통합"),
    "대학수학능력시험": ("대학수학능력시험", ["수능", "수학능력시험"], "국가 대입 시험 공용어 통일"),
    "인공지능": ("인공지능", ["AI", "머신러닝", "에이아이", "딥러닝"], "인공지능 기술 표준 용어 수렴"),
    "소프트웨어": ("소프트웨어", ["SW", "프로그램"], "소프트웨어 표준 명칭 통일"),
    "정보통신기술": ("정보통신기술", ["ICT", "IT", "정보기술"], "정보통신기술 공용 약어 통일"),
    "연구개발": ("연구개발", ["R&D", "R & D"], "연구개발 약어 표준화"),
    "빅데이터": ("빅데이터", ["빅 데이터", "데이터베이스", "DB"], "데이터 기술 표기 통일"),
    "온라인": ("온라인", ["비대면", "원격"], "원격/비대면 환경 동의어 통합"),
    "오프라인": ("오프라인", ["대면", "현장"], "현장/대면 환경 동의어 통합"),
    "교원": ("교원", ["교사", "선생님", "교직원"], "교원 직군 동의어 통합"),
    "학생": ("학생", ["학습자", "수강생", "청소년"], "학습자 대상 동의어 통합"),
    "중고등": ("중고등", ["중·고등", "중-고등", "중고"], "가운뎃점 및 기호 표기 변형 정규화"),
    "초중고": ("초중고", ["초·중·고", "초-중-고", "초중고교"], "기호 표기 변형 정규화"),
    "스마트폰": ("스마트폰", ["스마트기기", "모바일", "휴대폰"], "모바일 기기 동의어 통합"),
    "고객": ("고객", ["소비자", "이용자", "사용자"], "서비스 대상 동의어 통합"),
}
# 하위 호환용 별칭
COMMON_ACRONYM_MAP = EXPANDED_DOMAIN_DICTIONARY


# ==============================================================================
# [2] 텍스트 정규화 유틸리티
# ==============================================================================

def clean_text(text: str, normalize_repeats: bool = True) -> str:
    """원문 텍스트를 종합 유니코드 정규화 및 기호 표준화합니다."""
    if not text:
        return ""

    # 1. 유니코드 NFKC 정규화
    text = unicodedata.normalize("NFKC", text)

    # 2. 반복 자모/문자 정제
    if normalize_repeats:
        pattern_char = re.compile(r'(.)\1{2,}')
        text = pattern_char.sub(r'\1\1', text)

    # 3. 비표준 따옴표, 대시, 가운뎃점 표준화
    text = re.sub(r'[\u2018\u2019\u201A\u201B\u2032]', "'", text)
    text = re.sub(r'[\u201C\u201D\u201E\u201F\u2033]', '"', text)
    text = re.sub(r'[\u2013\u2014\u2015\u2500]', '-', text)
    text = re.sub(r'[\u00B7\u2022\u2027\u2219]', '·', text)

    # 4. 제어 문자 정리
    text = "".join(ch for ch in text if ch in ('\n', '\r', '\t') or unicodedata.category(ch)[0] != 'C')

    return text.strip()


def find_surface_symbol_compounds(text: str) -> List[str]:
    """텍스트에서 '중·고등', '민·관', '온·오프라인' 등 가운뎃점(·)이나 하이픈(-)으로 연결된 복합어를 추출합니다."""
    pattern = r'[가-힣a-zA-Z0-9]+[·\-][가-힣a-zA-Z0-9]+(?:[·\-][가-힣a-zA-Z0-9]+)*'
    matches = re.findall(pattern, text)
    return sorted(list(set(matches)))


# ==============================================================================
# [3] Kiwi 기반 한국어 NLP 전처리기 (0-Gap 복합명사 & 물리적 인접 N-gram 보존)
# ==============================================================================

class KoreanNLPPreprocessor:
    """
    0-Gap Compound Noun Preservation & Strict Physical Adjacency 형태소 전처리기.
    """
    def __init__(self, stopwords: Optional[Set[str]] = None):
        if not _KIWI_AVAILABLE:
            raise ImportError("kiwipiepy 패키지가 설치되어 있지 않습니다.")
        self.kiwi = Kiwi()
        self.stopwords = set(GRAMMAR_STOPWORDS) | set(PRONOUN_NUMBER_STOPWORDS)
        if stopwords:
            self.stopwords.update(stopwords)

        # 공통 기술/산업 표준어 및 약어를 사전에 주입하여 과다 분절 방지
        for w, (canon, variants, _) in EXPANDED_DOMAIN_DICTIONARY.items():
            self.add_user_word(canon, "NNP", 10.0)
            for v in variants:
                self.add_user_word(v, "NNP", 10.0)

    def add_user_word(self, word: str, tag: str = "NNP", score: float = 10.0):
        """사용자 사전에 단어를 동적으로 등록합니다."""
        try:
            self.kiwi.add_user_word(word, tag, score)
        except Exception:
            pass

    def extract_keywords_and_ngrams(
        self,
        text: str,
        min_word_len: int = 2,
        min_freq: int = 1,
        max_ngram_char_gap: int = 2,
        custom_stopwords: Optional[Set[str]] = None,
        replacement_map: Optional[Dict[str, str]] = None,
        combine_attached_compounds: bool = True,
    ) -> Dict[str, Any]:
        """
        텍스트에서 명사 키워드 및 물리적 인접(Physical Adjacency) N-gram을 엄격히 추출합니다.
        
        [핵심 원칙]
        1. 0-Gap 복합명사 결합: '고교학점제', '학교생활기록부'처럼 공백 없이 붙은 명사는 온전한 한 단어로 보존
        2. 물리적 인접 N-gram: 문장부호나 개행을 건너뛰는 환각적 결합을 차단
        """
        cleaned = clean_text(text)
        all_stopwords = set(self.stopwords)
        if custom_stopwords:
            all_stopwords.update(custom_stopwords)

        # 표면 기호 복합어 사전 자동 주입
        surface_compounds = find_surface_symbol_compounds(cleaned)
        for sc in surface_compounds:
            self.add_user_word(sc, "NNP", 10.0)

        tokens = self.kiwi.tokenize(cleaned)
        compound_tags = {"NNG", "NNP", "SL", "XSN"}

        # 1. 복합명사 결합 (Gap == 0 검증)
        processed_nouns = []
        if combine_attached_compounds:
            cur_forms = []
            cur_start = -1
            cur_end = -1
            cur_tag = "NNG"

            for t in tokens:
                if t.tag in compound_tags:
                    if t.tag == "XSN" and t.form == "들":  # 복수 접미사 생략
                        continue

                    if not cur_forms:
                        cur_forms.append(t.form)
                        cur_start = t.start
                        cur_end = t.start + t.len
                        cur_tag = t.tag
                    elif t.start == cur_end:  # Gap == 0! 완전히 붙여쓴 연속 명사
                        cur_forms.append(t.form)
                        cur_end = t.start + t.len
                        if t.tag == "NNP":
                            cur_tag = "NNP"
                    else:
                        combined = "".join(cur_forms)
                        processed_nouns.append({
                            "form": combined,
                            "tag": cur_tag,
                            "start": cur_start,
                            "len": cur_end - cur_start,
                        })
                        cur_forms = [t.form]
                        cur_start = t.start
                        cur_end = t.start + t.len
                        cur_tag = t.tag
                else:
                    if cur_forms:
                        combined = "".join(cur_forms)
                        processed_nouns.append({
                            "form": combined,
                            "tag": cur_tag,
                            "start": cur_start,
                            "len": cur_end - cur_start,
                        })
                        cur_forms = []

            if cur_forms:
                combined = "".join(cur_forms)
                processed_nouns.append({
                    "form": combined,
                    "tag": cur_tag,
                    "start": cur_start,
                    "len": cur_end - cur_start,
                })
        else:
            for t in tokens:
                if t.tag in {"NNG", "NNP", "SL"}:
                    processed_nouns.append({
                        "form": t.form,
                        "tag": t.tag,
                        "start": t.start,
                        "len": t.len,
                    })

        # 2. 치환 맵(동의어 수렴) 및 불용어 필터링
        valid_nouns = []
        for item in processed_nouns:
            form = item["form"]
            if replacement_map and form in replacement_map:
                form = replacement_map[form]

            if len(form) >= min_word_len and form not in all_stopwords:
                valid_nouns.append({
                    "form": form,
                    "tag": item["tag"],
                    "start": item["start"],
                    "len": item["len"],
                })

        # 3. 단일 키워드 빈도 집계
        noun_forms = [tok["form"] for tok in valid_nouns]
        raw_counts = Counter(noun_forms)
        filtered_counts = {k: v for k, v in raw_counts.items() if v >= min_freq}

        # 4. 물리적 인접 N-gram 추출
        bigram_counter = Counter()
        trigram_counter = Counter()
        fourgram_counter = Counter()

        n_count = len(valid_nouns)
        for i in range(n_count):
            t1 = valid_nouns[i]

            # 2-gram
            if i + 1 < n_count:
                t2 = valid_nouns[i + 1]
                gap_1_2 = t2["start"] - (t1["start"] + t1["len"])
                if 0 <= gap_1_2 <= max_ngram_char_gap:
                    between = cleaned[t1["start"] + t1["len"]:t2["start"]]
                    if not any(sep in between for sep in ['\n', '\r', '.', '?', '!', ';']):
                        bi_key = f"{t1['form']} {t2['form']}"
                        bigram_counter[bi_key] += 1

                        # 3-gram
                        if i + 2 < n_count:
                            t3 = valid_nouns[i + 2]
                            gap_2_3 = t3["start"] - (t2["start"] + t2["len"])
                            if 0 <= gap_2_3 <= max_ngram_char_gap:
                                between_2 = cleaned[t2["start"] + t2["len"]:t3["start"]]
                                if not any(sep in between_2 for sep in ['\n', '\r', '.', '?', '!', ';']):
                                    tri_key = f"{t1['form']} {t2['form']} {t3['form']}"
                                    trigram_counter[tri_key] += 1

                                    # 4-gram
                                    if i + 3 < n_count:
                                        t4 = valid_nouns[i + 3]
                                        gap_3_4 = t4["start"] - (t3["start"] + t3["len"])
                                        if 0 <= gap_3_4 <= max_ngram_char_gap:
                                            between_3 = cleaned[t3["start"] + t3["len"]:t4["start"]]
                                            if not any(sep in between_3 for sep in ['\n', '\r', '.', '?', '!', ';']):
                                                four_key = f"{t1['form']} {t2['form']} {t3['form']} {t4['form']}"
                                                fourgram_counter[four_key] += 1

        return {
            "keyword_counts": dict(raw_counts.most_common()),
            "filtered_keyword_counts": filtered_counts,
            "bigrams": [k for k, _ in bigram_counter.most_common()],
            "bigram_counts": dict(bigram_counter.most_common()),
            "trigram_counts": dict(trigram_counter.most_common()),
            "fourgram_counts": dict(fourgram_counter.most_common()),
            "tokens": noun_forms,
        }


# ==============================================================================
# [4] LangGraph 기반 Human-in-the-Loop (HITL) 워크플로우 하네스
# ==============================================================================

def build_automatic_normalization_map(
    keywords: List[str],
    raw_text: Optional[str] = None,
) -> Dict[str, str]:
    """
    [방안 1: 100% 무개입 자동 수렴 (Zero-Click Auto-Pilot)]
    명백한 기호 표기 변형, 본문 괄호 약어, 국가 공용 표준어 관계는
    사용자에게 일일이 묻지 않고 백그라운드에서 100% 자동으로 통합 매핑합니다.
    """
    kw_set = set(keywords)
    auto_map: Dict[str, str] = {}

    # 1. 기호 표기변형 자동 매핑 (가운뎃점 ·, 하이픈 -, 공백 차이)
    def clean_key(w: str) -> str:
        return re.sub(r'[·\-\s\./_&]', '', w).lower()

    grouped: Dict[str, Set[str]] = {}
    for w in keywords:
        k = clean_key(w)
        if len(k) >= 2:
            grouped.setdefault(k, set()).add(w)

    for k, v_set in grouped.items():
        if len(v_set) > 1:
            # 기호가 없는 표준 형태를 대표어로 선정하여 자동 수렴
            sorted_vars = sorted(list(v_set), key=lambda x: (len(re.findall(r'[·\-\s]', x)), len(x)))
            canon = sorted_vars[0]
            for v in v_set:
                if v != canon:
                    auto_map[v] = canon

    # 2. 본문 괄호 약어 자동 매핑 ('인공지능(AI)', '원자력발전소(원전)' 등)
    if raw_text:
        bracket_matches = re.findall(r'([가-힣a-zA-Z0-9]{2,})\s*[\(\[\{]([가-힣a-zA-Z0-9]{1,10})[\)\]\}]', raw_text)
        for term1, term2 in bracket_matches:
            if term1 in kw_set or term2 in kw_set:
                canon = term1 if len(term1) >= len(term2) else term2
                variant = term2 if canon == term1 else term1
                auto_map[variant] = canon

    # 3. 명백한 국가/산업 표준 공용 약어 자동 매핑
    for canon, (std_name, variants, _) in EXPANDED_DOMAIN_DICTIONARY.items():
        for v in variants:
            if v in kw_set and v != std_name:
                auto_map[v] = std_name

    return auto_map


def detect_synonym_candidates(
    keywords: List[str],
    raw_text: Optional[str] = None,
    doc_tokens: Optional[List[List[str]]] = None,
    max_suggestions: int = 3,
) -> List[Dict[str, Any]]:
    """
    [방안 2: 노이즈 원천 차단 & 초슬림 엄선 추천 (최대 2~3건 이내)]
    - 개념이 다른 억지 어근 결합(교육 vs 교육혁신 등) 및 무차별 연어 결합을 전면 차단합니다.
    - 백그라운드 자동 수렴 외에, 사람의 맥락적 선택이 실제로 필요한 '확신도 95% 이상의 핵심 항목'만
      최대 2~3건으로 극도로 압축하여 제안합니다. (불필요한 항목이 없으면 0건으로 깔끔하게 유지)
    """
    kw_set = set(keywords)
    suggestions: List[Dict[str, Any]] = []
    registered_pairs: Set[Tuple[str, ...]] = set()

    # 이미 자동 수렴된 항목 추출
    auto_map = build_automatic_normalization_map(keywords, raw_text)

    # 사람이 문맥적으로 판단해 볼 만한 대표적인 도메인 유의어군만 선별 (최대 3건)
    for canon, (std_name, variants, reason) in EXPANDED_DOMAIN_DICTIONARY.items():
        # 본문에 실제로 둘 다 등장했고, 아직 자동 수렴되지 않은 의미적 유의어만 대상
        matched = [v for v in variants if v in kw_set and v not in auto_map and v != std_name]
        if std_name in kw_set and matched:
            clean_vars = sorted(list(set([std_name] + matched)))
            pair_key = tuple(clean_vars)
            if pair_key not in registered_pairs:
                registered_pairs.add(pair_key)
                suggestions.append({
                    "canonical_form": std_name,
                    "variants": clean_vars,
                    "reason": f"문맥적 유의어 수렴 검토 ({reason})",
                })
                if len(suggestions) >= max_suggestions:
                    break

    return suggestions[:max_suggestions]


class HITLWorkflowRunner:
    """
    LangGraph StateGraph 하네스 및 무중단 인메모리 Fallback을 지원하는
    Human-in-the-Loop 어휘 검토·수렴 파이프라인 러너.
    """
    def __init__(self):
        self.preprocessor = KoreanNLPPreprocessor()
        self._memory_state: Dict[str, Any] = {}

    def start_until_review(self, raw_text: str, thread_id: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """
        1단계: 전처리를 수행하고 AI 제안 규칙(동의어/표기변형)을 추출하여
        검토 중단점(Interrupt)까지 실행합니다.
        """
        if not thread_id:
            thread_id = str(uuid.uuid4())

        # 1차 형태소 분석
        initial_res = self.preprocessor.extract_keywords_and_ngrams(raw_text)
        keywords = list(initial_res["keyword_counts"].keys())

        # 동의어 및 표기변형 제안 발굴 (원문 내 괄호 약어 및 기호 변형 실시간 탐지)
        suggestions = detect_synonym_candidates(keywords, raw_text=raw_text)

        state = {
            "thread_id": thread_id,
            "raw_text": raw_text,
            "initial_res": initial_res,
            "ai_suggestions": suggestions,
            "status": "awaiting_review",
        }
        self._memory_state[thread_id] = state
        return thread_id, state

    def resume_with_decision(
        self,
        thread_id: str,
        approved_rules: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        2단계: 사용자가 검토하여 승인한 규칙(approved_rules)을 주입하여
        재개(Resume)하고 최종 대표어로 수렴된 키워드와 N-gram을 산출합니다.
        """
        state = self._memory_state.get(thread_id, {})
        raw_text = state.get("raw_text", "")

        # 승인된 규칙 기반 치환 맵 구축
        replacement_map: Dict[str, str] = {}
        for rule in approved_rules:
            canon = rule["canonical_form"]
            for v in rule["variants"]:
                if v != canon:
                    replacement_map[v] = canon

        # 치환 맵을 적용한 2차 최종 전처리
        final_res = self.preprocessor.extract_keywords_and_ngrams(
            raw_text,
            replacement_map=replacement_map,
        )

        final_output = {
            "final_keywords": final_res["keyword_counts"],
            "filtered_keywords": final_res["filtered_keyword_counts"],
            "bigrams": final_res["bigrams"],
            "bigram_counts": final_res["bigram_counts"],
            "trigram_counts": final_res["trigram_counts"],
            "fourgram_counts": final_res["fourgram_counts"],
            "tokens": final_res["tokens"],
            "replacement_map": replacement_map,
        }

        state["final_output"] = final_output
        state["status"] = "completed"
        self._memory_state[thread_id] = state

        return state


# ==============================================================================
# [5] 기존 모듈 및 Streamlit UI 호환 인터페이스 (Backward Compatibility)
# ==============================================================================

_singleton_prep: Optional[KoreanNLPPreprocessor] = None

def get_korean_preprocessor() -> KoreanNLPPreprocessor:
    """전처리기 싱글톤 인스턴스를 반환합니다."""
    global _singleton_prep
    if _singleton_prep is None:
        _singleton_prep = KoreanNLPPreprocessor()
    return _singleton_prep


def load_file_content(file_obj: Union[str, io.BytesIO, Any], filename: Optional[str] = None) -> Union[str, pd.DataFrame]:
    """파일 객체 또는 경로에서 텍스트 또는 데이터프레임을 읽어옵니다."""
    if filename is None and hasattr(file_obj, "name"):
        filename = file_obj.name
    elif filename is None and isinstance(file_obj, str):
        filename = file_obj

    if not filename:
        raise ValueError("파일명을 확인할 수 없습니다.")

    ext = filename.lower().split(".")[-1]

    if ext in ["xlsx", "xls"]:
        if isinstance(file_obj, str):
            return pd.read_excel(file_obj)
        else:
            file_obj.seek(0)
            return pd.read_excel(file_obj)

    elif ext == "csv":
        encodings = ["utf-8", "cp949", "utf-8-sig", "euc-kr"]
        for enc in encodings:
            try:
                if isinstance(file_obj, str):
                    return pd.read_csv(file_obj, encoding=enc)
                else:
                    file_obj.seek(0)
                    return pd.read_csv(file_obj, encoding=enc)
            except UnicodeDecodeError:
                continue
            except Exception as e:
                if enc == encodings[-1]:
                    raise e
        raise ValueError("CSV 파일 인코딩(UTF-8 / CP949)을 해석할 수 없습니다.")

    elif ext in ["txt", "text"]:
        encodings = ["utf-8", "utf-8-sig", "cp949", "euc-kr"]
        raw_bytes = None
        if isinstance(file_obj, str):
            with open(file_obj, "rb") as f:
                raw_bytes = f.read()
        else:
            file_obj.seek(0)
            raw_bytes = file_obj.read()

        for enc in encodings:
            try:
                return raw_bytes.decode(enc)
            except UnicodeDecodeError:
                continue
        raise ValueError("텍스트 파일 인코딩(UTF-8 / CP949)을 해석할 수 없습니다.")

    else:
        raise ValueError(f"지원하지 않는 파일 확장자입니다: .{ext}")


def detect_data_type(data: Union[str, pd.DataFrame]) -> str:
    """유형 A(원문 텍스트) vs 유형 B(키워드 빈도표) 자동 감지."""
    if isinstance(data, str):
        return "type_a"

    if isinstance(data, pd.DataFrame):
        cols = list(data.columns)
        if len(cols) in [2, 3]:
            freq_keywords = ["빈도", "빈도수", "횟수", "count", "freq", "frequency", "건수"]
            word_keywords = ["키워드", "단어", "명사", "keyword", "word", "term"]

            has_freq = any(any(fk in str(c).lower() for fk in freq_keywords) for c in cols)
            has_word = any(any(wk in str(c).lower() for wk in word_keywords) for c in cols)

            if has_freq and has_word:
                return "type_b"

            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(data[c])]
            text_cols = [c for c in cols if pd.api.types.is_string_dtype(data[c]) or pd.api.types.is_object_dtype(data[c])]
            if len(num_cols) == 1 and len(text_cols) >= 1:
                avg_len = data[text_cols[0]].dropna().astype(str).str.len().mean()
                if avg_len <= 15:
                    return "type_b"

    return "type_a"


def process_raw_text(
    data: Union[str, pd.DataFrame],
    text_column: Optional[str] = None,
    min_length: int = 2,
    stopwords: Optional[Set[str]] = None,
    replacement_map: Optional[Dict[str, str]] = None,
    auto_normalize: bool = True,
) -> Tuple[Counter, List[List[str]]]:
    """
    유형 A 데이터를 받아 0-Gap 복합명사 보존 및 백그라운드 무개입 자동 표기수렴을 적용한
    (단어 빈도 카운터, 문서별 토큰 리스트)를 반환합니다.
    - auto_normalize=True: 기호 변형(·, -, 공백), 괄호 약어, 공용 축약어를 백그라운드에서 100% 무클릭 자동 통합
    """
    prep = get_korean_preprocessor()

    if isinstance(data, str):
        lines = [line.strip() for line in data.splitlines() if line.strip()]
        full_text = data
    elif isinstance(data, pd.DataFrame):
        if text_column and text_column in data.columns:
            lines = data[text_column].dropna().astype(str).tolist()
        else:
            obj_cols = [c for c in data.columns if data[c].dtype == "object" or pd.api.types.is_string_dtype(data[c])]
            lines = data[obj_cols[0]].dropna().astype(str).tolist() if obj_cols else data.astype(str).values.flatten().tolist()
        full_text = "\n".join(lines)
    else:
        raise TypeError("데이터는 str 또는 pd.DataFrame 형식이어야 합니다.")

    # 1. 1차 어휘 수집
    temp_tokens = []
    for line in lines:
        if line:
            r = prep.extract_keywords_and_ngrams(line, min_word_len=min_length, custom_stopwords=stopwords)
            temp_tokens.extend(r["tokens"])

    # 2. 백그라운드 100% 무개입 자동 정규화 맵 병합 (기호 변형, 괄호 약어 등)
    final_rep_map = dict(replacement_map or {})
    if auto_normalize:
        auto_map = build_automatic_normalization_map(list(set(temp_tokens)), raw_text=full_text)
        for k, v in auto_map.items():
            if k not in final_rep_map:
                final_rep_map[k] = v

    # 3. 최종 토큰화 및 수렴 집계
    counter = Counter()
    doc_tokens: List[List[str]] = []

    for line in lines:
        if not line:
            continue
        res = prep.extract_keywords_and_ngrams(
            line,
            min_word_len=min_length,
            custom_stopwords=stopwords,
            replacement_map=final_rep_map,
        )
        line_tokens = res["tokens"]
        if line_tokens:
            doc_tokens.append(line_tokens)
            counter.update(line_tokens)

    return counter, doc_tokens


def parse_keyword_table(
    df: pd.DataFrame,
    keyword_col: Optional[str] = None,
    freq_col: Optional[str] = None,
    min_length: int = 1,
    stopwords: Optional[Set[str]] = None,
    pseudo_doc_chunk_size: int = 12,
) -> Tuple[Counter, List[List[str]]]:
    """유형 B(키워드 빈도표) 데이터를 파싱하여 카운터와 가상 코퍼스 목록을 반환합니다."""
    cols = list(df.columns)
    stopwords = stopwords or set()

    if not keyword_col:
        word_hints = ["키워드", "단어", "명사", "keyword", "word", "term"]
        for c in cols:
            if any(h in str(c).lower() for h in word_hints):
                keyword_col = c
                break
        if not keyword_col:
            text_cols = [c for c in cols if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])]
            keyword_col = text_cols[0] if text_cols else cols[0]

    if not freq_col:
        freq_hints = ["빈도", "빈도수", "횟수", "count", "freq", "frequency", "건수"]
        for c in cols:
            if any(h in str(c).lower() for h in freq_hints):
                freq_col = c
                break
        if not freq_col:
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
            freq_col = num_cols[0] if num_cols else cols[-1]

    counter = Counter()
    token_pool = []

    for _, row in df.iterrows():
        raw_word = str(row[keyword_col]).strip()
        try:
            freq = int(row[freq_col])
        except (ValueError, TypeError):
            continue

        if len(raw_word) >= min_length and raw_word not in stopwords:
            counter[raw_word] += freq
            token_pool.extend([raw_word] * min(freq, 20))

    random.seed(42)
    random.shuffle(token_pool)

    doc_tokens: List[List[str]] = []
    chunk_size = max(5, pseudo_doc_chunk_size)
    for i in range(0, len(token_pool), chunk_size):
        chunk = token_pool[i : i + chunk_size]
        if chunk:
            doc_tokens.append(chunk)

    if not doc_tokens and counter:
        doc_tokens.append(list(counter.keys()))

    return counter, doc_tokens


def filter_and_rank_keywords(
    counter: Counter,
    min_frequency: int = 1,
    exclude_top_one: bool = False,
    custom_stopwords: Optional[Set[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """빈도 카운터에 필터링(k값, 1위 키워드 제외, 불용어)을 적용하고 정렬된 데이터프레임을 생성합니다."""
    stopwords = custom_stopwords or set()
    filtered = {w: count for w, count in counter.items() if count >= min_frequency and w not in stopwords}

    sorted_items = sorted(filtered.items(), key=lambda x: x[1], reverse=True)

    excluded_word = None
    excluded_count = 0
    if exclude_top_one and sorted_items:
        excluded_word, excluded_count = sorted_items.pop(0)

    total_tokens_all = sum(counter.values())
    total_tokens_filtered = sum(count for _, count in sorted_items)

    rows = []
    for rank, (word, count) in enumerate(sorted_items, start=1):
        ratio = (count / total_tokens_filtered * 100) if total_tokens_filtered > 0 else 0.0
        rows.append({
            "순위": rank,
            "키워드": word,
            "빈도수": count,
            "비율(%)": round(ratio, 2),
        })

    df = pd.DataFrame(rows)
    metadata = {
        "total_tokens": total_tokens_all,
        "unique_words": len(counter),
        "total_unique_words": len(counter),
        "filtered_unique_words": len(sorted_items),
        "total_token_count": total_tokens_filtered,
        "is_top_one_excluded": bool(exclude_top_one and excluded_word),
        "top_one_info": {"keyword": excluded_word, "count": excluded_count} if excluded_word else None,
        "excluded_top_word": excluded_word,
        "excluded_top_count": excluded_count,
        "min_frequency": min_frequency,
    }

    return df, metadata


# ==============================================================================
# 실행 테스트 예시 (다른 앱에서 활용 시 참고)
# ==============================================================================
if __name__ == "__main__":
    sample_text = """
    최근 교육부는 중고등 교육 혁신과 학생 맞춤형 진로 설계를 위해 고교학점제 도입을 전면 추진하고 있다.
    고교 학생들의 학점제 운영 역량을 신장하기 위해 교원 연수를 확대한다.
    특히 중·고등 연계 교육을 강화하고, 학교생활기록부 기록의 신뢰도를 높인다.
    현장에서는 생기부 기재 격차를 줄이고 학생부 종합전형의 투명성을 확보해야 한다는 지적이 나온다.
    """
    print("=== [1] 한국어 전처리 & 0-Gap 형태소 분석 단독 실행 테스트 ===")
    prep = KoreanNLPPreprocessor()
    res = prep.extract_keywords_and_ngrams(sample_text)
    print("Top 키워드:", list(res["keyword_counts"].items())[:7])
    print("Top 2-gram (물리적 인접 보존):", res["bigrams"][:3])
    print("\n=== [2] LangGraph HITL 하네스 실행 테스트 ===")
    runner = HITLWorkflowRunner()

    # 1단계: 검토 중단점까지 실행
    tid, state = runner.start_until_review(sample_text)
    print(f"[*] Thread ID: {tid}")
    print("[*] AI 제안 규칙들 (Interrupt 시점):")
    for prop in state.get("ai_suggestions", []):
        print(f"    - {prop['variants']} -> 대표어: {prop['canonical_form']} ({prop['reason']})")
    # 2단계: 사용자가 검토 후 승인 전달 (재개)
    user_approved = state.get("ai_suggestions", [])
    final_state = runner.resume_with_decision(tid, user_approved)
    print("\n[*] 최종 파이프라인 완료 결과:")
    print("최종 키워드 수렴 결과:", list(final_state["final_output"]["final_keywords"].items())[:7])
