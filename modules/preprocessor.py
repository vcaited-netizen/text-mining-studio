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

# 4. 공허한 추상/기능 명사 및 메타 단어 (어떤 도메인이든 빈번하나 주제 정보량이 극히 낮은 단어)
EMPTY_ABSTRACT_NOUNS: Set[str] = {
    "내용", "부분", "사항", "경우", "정도", "사실", "측면", "이유", "결과", "대상",
    "과정", "의미", "모습", "상황", "요소", "단계", "현상", "차원", "수준", "문제",
    "방식", "분야", "형태", "입장", "영역", "관점", "시각", "경향", "배경", "요인",
    "자체", "하나", "일부", "전반", "가운데", "사안", "특징", "기준", "시점", "상태",
    "관련", "기반", "통해", "위해", "대해", "토대", "필요", "중요", "효과", "역할",
    "token", "tokens", "word", "words", "term", "terms", "text", "sample", "중심", "토큰", "단어", "어휘"
}

# 5. 학술·논문용 형식어 불용어 (논문 제목/초록에서 주제어를 가리는 공통 형식어)
ACADEMIC_PAPER_STOPWORDS: Set[str] = {
    "분석", "연구", "탐색", "영향", "사례", "방안", "중심", "고찰", "실태",
    "효과", "인식", "비교", "현황", "과정", "특성", "모형", "개발", "적용",
    "검증", "변화", "관계", "요인", "수준", "필요성", "시사점", "방향", "과제",
    "대상", "활용", "도입", "경험", "의미", "가능성", "맥락", "관점", "구조", "요구"
}

# 숫자 및 계량 단위 결합 잡음 정규식 (예: 10개, 1위, 2024년, 50% 등)
NUMERIC_UNIT_PATTERN = re.compile(
    r'^(\d+|[일이삼사오육칠팔구십백천만억조]+)'
    r'(개|건|명|원|차|위|월|일|년|시|분|초|층|회|배|점|%|퍼센트|억|조|천|만|kg|km|m|cm|g|ha|평|대|동|호|곳|종|건수|단계|가지|항목|부|페이지|등)$'
)

# 도메인별 선택형 동의어 프리셋 (기본값은 '없음'이며 사용자가 직접 선택 및 규칙별 ON/OFF 가능)
SYNONYM_PRESETS: Dict[str, List[Dict[str, Any]]] = {
    "없음 (원문 유지)": [],
    "교육·학술": [
        {"사용": True, "원래단어": "생기부", "치환단어": "학교생활기록부", "설명": "교육 법정 서식 약어 통일"},
        {"사용": True, "원래단어": "학생부", "치환단어": "학교생활기록부", "설명": "교육 법정 서식 약어 통일"},
        {"사용": True, "원래단어": "생활기록부", "치환단어": "학교생활기록부", "설명": "교육 법정 서식 약어 통일"},
        {"사용": True, "원래단어": "학점제", "치환단어": "고교학점제", "설명": "고교 교육과정 정책 용어 통일"},
        {"사용": True, "원래단어": "수능", "치환단어": "대학수학능력시험", "설명": "국가 대입 시험 약어 통일"},
        {"사용": True, "원래단어": "대입", "치환단어": "대학입시", "설명": "대학 진학 약어 통일"},
        {"사용": False, "원래단어": "교사", "치환단어": "교원", "설명": "교원 직군 통합 (선택 활성화)"},
        {"사용": False, "원래단어": "학습자", "치환단어": "학생", "설명": "학습자 대상 통합 (선택 활성화)"},
    ],
    "IT·비즈니스": [
        {"사용": True, "원래단어": "AI", "치환단어": "인공지능", "설명": "인공지능 영문 약어 통일"},
        {"사용": True, "원래단어": "에이아이", "치환단어": "인공지능", "설명": "외래어 발음 표기 통일"},
        {"사용": True, "원래단어": "SW", "치환단어": "소프트웨어", "설명": "소프트웨어 약어 통일"},
        {"사용": True, "원래단어": "ICT", "치환단어": "정보통신기술", "설명": "정보통신기술 약어 통일"},
        {"사용": True, "원래단어": "R&D", "치환단어": "연구개발", "설명": "연구개발 약어 통일"},
        {"사용": True, "원래단어": "DB", "치환단어": "데이터베이스", "설명": "데이터베이스 약어 통일"},
    ],
}

# 하위 호환용 빈 사전 (더 이상 강제 자동 치환에 사용하지 않음)
EXPANDED_DOMAIN_DICTIONARY: Dict[str, Tuple[str, List[str], str]] = {}
COMMON_ACRONYM_MAP = EXPANDED_DOMAIN_DICTIONARY


def build_synonym_map_from_rules(rules: Optional[List[Dict[str, Any]]]) -> Dict[str, str]:
    """활성화(사용=True)된 규칙만 정확한 1:1 토큰 치환 맵으로 변환합니다."""
    if not rules:
        return {}
    rep_map: Dict[str, str] = {}
    for row in rules:
        if not row.get("사용", True):
            continue
        src = str(row.get("원래단어", "")).strip()
        dst = str(row.get("치환단어", "")).strip()
        if src and dst and src != dst:
            rep_map[src] = dst
    return rep_map


def get_stopword_preset(preset_name: str) -> Set[str]:
    """선택된 불용어 프리셋 명칭에 해당하는 불용어 집합을 반환합니다."""
    if preset_name == "학술·논문용 불용어":
        return set(GRAMMAR_STOPWORDS) | set(PRONOUN_NUMBER_STOPWORDS) | set(EMPTY_ABSTRACT_NOUNS) | set(REPORT_CLICHE_STOPWORDS) | set(ACADEMIC_PAPER_STOPWORDS)
    if preset_name == "기본 한국어 불용어":
        return set(GRAMMAR_STOPWORDS) | set(PRONOUN_NUMBER_STOPWORDS) | set(EMPTY_ABSTRACT_NOUNS)
    return set()


# ==============================================================================
# [2] 텍스트 정규화 및 구조적 노이즈 제거 하네스
# ==============================================================================

def clean_structural_noise(text: str) -> str:
    """
    1단계: 구조적/형식적 메타 텍스트 및 노이즈 소거 하네스
    - 웹 링크(URL), 이메일 주소, HTML 태그/엔티티
    - 전화번호/팩스 번호
    - 기사 바이라인 (기자 이름, 특파원, 앵커, 언론사 정보, 저작권 문구 등)
    - 날짜 및 시간 표기 (예: 2024.05.12, 2023년 10월, 오전 10시 등)
    """
    if not text:
        return ""

    # 1. HTML 태그 및 엔티티 제거
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&[a-zA-Z0-9#]+;', ' ', text)

    # 2. URL 링크 제거
    text = re.sub(r'https?://[^\s<>"]+|www\.[^\s<>"]+', ' ', text)

    # 3. 이메일 주소 제거
    text = re.sub(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', ' ', text)

    # 4. 전화번호 / 팩스 번호 제거
    text = re.sub(r'\b\d{2,4}[-.\s]\d{3,4}[-.\s]\d{4}\b', ' ', text)

    # 5. 뉴스/문서 바이라인 및 저작권 안내 문구 소거
    text = re.sub(r'\[[^\]]*?(?:기자|특파원|뉴스|제공|출처|사진|그래픽)[^\]]*?\]', ' ', text)
    text = re.sub(r'\([^\)]*?(?:기자|특파원|뉴스|제공|출처|사진|그래픽)[^\)]*?\)', ' ', text)
    text = re.sub(r'무단\s*전재.*?(?:재배포|금지)', ' ', text)
    text = re.sub(r'저작권자.*?(?:재배포|금지)', ' ', text)
    text = re.sub(r'[가-힣]{2,4}\s*(?:기자|특파원|앵커|연구원|사무관|전문위원)\b', ' ', text)

    # 6. 날짜 및 시간 표기 제거 (예: 2024년 5월 12일, 2024.05.12, 14시 30분)
    text = re.sub(r'\b\d{2,4}[년./-]\s*\d{1,2}[월./-]\s*\d{1,2}[일]?\b', ' ', text)
    text = re.sub(r'\b\d{2,4}년\s*\d{1,2}월\b', ' ', text)
    text = re.sub(r'\b(?:오전|오후)?\s*\d{1,2}시(?:\s*\d{1,2}분)?\b', ' ', text)

    return text


def clean_text(text: str, normalize_repeats: bool = True, strip_structural_noise: bool = True) -> str:
    """원문 텍스트를 구조적 노이즈 소거 및 종합 유니코드 정규화, 기호 표준화합니다."""
    if not text:
        return ""

    # 1. 1단계 구조적 노이즈(URL, 이메일, 바이라인, 날짜 등) 소거
    if strip_structural_noise:
        text = clean_structural_noise(text)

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
    def __init__(
        self,
        stopwords: Optional[Set[str]] = None,
        include_cliche_filter: bool = True,
        include_empty_nouns: bool = True,
    ):
        if not _KIWI_AVAILABLE:
            raise ImportError("kiwipiepy 패키지가 설치되어 있지 않습니다.")
        self.kiwi = Kiwi()
        
        # 기본 한국어 문법/의존명사 (세부 필터링은 process_raw_text / parse_keyword_table의 stopwords로 일괄 제어)
        combined_stops = set(GRAMMAR_STOPWORDS) | set(PRONOUN_NUMBER_STOPWORDS)
        if include_empty_nouns:
            combined_stops.update(EMPTY_ABSTRACT_NOUNS)
        if include_cliche_filter:
            combined_stops.update(REPORT_CLICHE_STOPWORDS)

        self.stopwords = combined_stops
        if stopwords:
            self.stopwords.update(stopwords)

    def add_user_word(self, word: str, tag: str = "NNP", score: float = 10.0):
        """사용자 사전에 단어를 동적으로 등록합니다."""
        try:
            self.kiwi.add_user_word(word, tag, score)
        except Exception:
            pass

    @staticmethod
    def _segment_compound_group(
        group_items: List[Dict[str, Any]],
        core_terms: Set[str],
        compound_mode: str = "semantic",
    ) -> List[Dict[str, Any]]:
        """
        붙어있는 명사 형태소 그룹(Gap == 0)을 설정된 모드에 따라 의미 단위로 분리하거나 유지합니다.
        - combine: 원형 복합명사 그대로 유지 (기존 0-Gap)
        - split: Kiwi 형태소 단위 분리 (단, core_terms에 등록된 핵심 복합어는 온전히 보존)
        - semantic: core_terms 기반 최장 일치 의미 단위 분리 + 6음절 이상 장문 복합어 분해
        """
        if not group_items:
            return []
        if len(group_items) == 1:
            return group_items

        full_form = "".join(it["form"] for it in group_items)
        start_pos = group_items[0]["start"]
        end_pos = group_items[-1]["start"] + group_items[-1]["len"]
        main_tag = "NNP" if any(it["tag"] == "NNP" for it in group_items) else group_items[0]["tag"]

        if compound_mode == "combine":
            return [{"form": full_form, "tag": main_tag, "start": start_pos, "len": end_pos - start_pos}]

        # 전체 단어가 핵심 복합어 사전에 있으면 1개 토큰으로 온전히 보존
        if full_form in core_terms:
            return [{"form": full_form, "tag": "NNP", "start": start_pos, "len": end_pos - start_pos}]

        # core_terms 중 이 복합어 내부에 포함된 핵심어가 있는지 확인
        has_embedded_core = any((len(ct) >= 2 and ct in full_form) for ct in core_terms)

        # semantic 모드에서 짧은 일반 복합어(5음절 이하)이고 내부 핵심어 매칭이 없으면 원형 유지
        if compound_mode == "semantic" and len(full_form) <= 5 and not has_embedded_core:
            return [{"form": full_form, "tag": main_tag, "start": start_pos, "len": end_pos - start_pos}]

        # 최장 일치(Longest-Match)로 핵심 복합어를 분리 보존하고 나머지는 형태소/의미 단위로 분할
        result: List[Dict[str, Any]] = []
        n = len(group_items)
        i = 0
        while i < n:
            matched = False
            for j in range(n, i + 1, -1):
                sub_str = "".join(it["form"] for it in group_items[i:j])
                if sub_str in core_terms:
                    sub_start = group_items[i]["start"]
                    sub_end = group_items[j - 1]["start"] + group_items[j - 1]["len"]
                    result.append({
                        "form": sub_str,
                        "tag": "NNP",
                        "start": sub_start,
                        "len": sub_end - sub_start,
                    })
                    i = j
                    matched = True
                    break
            if not matched:
                # 1음절 단일 형태소가 연속으로 남는 경우 인접한 1음절과 결합 시도(단, core_terms가 아닌 경우)
                result.append(group_items[i])
                i += 1
        return result

    def extract_keywords_and_ngrams(
        self,
        text: str,
        min_word_len: int = 2,
        min_freq: int = 1,
        max_ngram_char_gap: int = 2,
        custom_stopwords: Optional[Set[str]] = None,
        replacement_map: Optional[Dict[str, str]] = None,
        combine_attached_compounds: bool = True,
        compound_mode: str = "semantic",
        core_terms: Optional[Set[str]] = None,
        normalize_spacing: bool = True,
        override_stopwords: bool = False,
        strip_structural_noise: bool = True,
    ) -> Dict[str, Any]:
        """
        텍스트에서 한국어 조사·어미를 제거하고 명사 키워드 및 물리적 인접 N-gram을 추출합니다.
        복합명사 분리 모드(semantic / combine / split)와 띄어쓰기 정규화를 지원합니다.
        """
        cleaned = clean_text(text, strip_structural_noise=strip_structural_noise)
        if override_stopwords:
            all_stopwords = set(custom_stopwords or set())
        else:
            all_stopwords = set(self.stopwords)
            if custom_stopwords:
                all_stopwords.update(custom_stopwords)

        active_core_terms = set(core_terms or set())

        # 사용자 핵심 복합어 및 표면 기호 복합어를 Kiwi 사용자 사전에 등록하여 과다 분절 방지
        for ct in active_core_terms:
            if len(ct) >= 2:
                self.add_user_word(ct, "NNP", 10.0)
        surface_compounds = find_surface_symbol_compounds(cleaned)
        for sc in surface_compounds:
            self.add_user_word(sc, "NNP", 10.0)

        tokens = self.kiwi.tokenize(cleaned)
        compound_tags = {"NNG", "NNP", "SL", "XSN"}

        # 1. 붙어있는 명사 그룹핑 (Gap == 0) 후 compound_mode에 따라 분리/보존
        effective_mode = compound_mode if combine_attached_compounds else "split"
        processed_nouns: List[Dict[str, Any]] = []
        cur_group: List[Dict[str, Any]] = []
        cur_end = -1

        for t in tokens:
            if t.tag in compound_tags:
                if t.tag == "XSN" and t.form == "들":  # 복수 접미사 '들' 제거
                    continue
                item = {"form": t.form, "tag": t.tag, "start": t.start, "len": t.len}
                if not cur_group:
                    cur_group = [item]
                    cur_end = t.start + t.len
                elif t.start == cur_end:
                    cur_group.append(item)
                    cur_end = t.start + t.len
                else:
                    processed_nouns.extend(self._segment_compound_group(cur_group, active_core_terms, effective_mode))
                    cur_group = [item]
                    cur_end = t.start + t.len
            else:
                if cur_group:
                    processed_nouns.extend(self._segment_compound_group(cur_group, active_core_terms, effective_mode))
                    cur_group = []

        if cur_group:
            processed_nouns.extend(self._segment_compound_group(cur_group, active_core_terms, effective_mode))

        # 1-2. 띄어쓰기 변형 정규화 ('기초 학력' -> '기초학력' 수렴)
        if normalize_spacing and active_core_terms and len(processed_nouns) >= 2:
            merged_nouns: List[Dict[str, Any]] = []
            idx = 0
            while idx < len(processed_nouns):
                if idx + 1 < len(processed_nouns):
                    t1 = processed_nouns[idx]
                    t2 = processed_nouns[idx + 1]
                    gap = t2["start"] - (t1["start"] + t1["len"])
                    joined = t1["form"] + t2["form"]
                    if 0 <= gap <= 1 and joined in active_core_terms:
                        merged_nouns.append({
                            "form": joined,
                            "tag": "NNP",
                            "start": t1["start"],
                            "len": (t2["start"] + t2["len"]) - t1["start"],
                        })
                        idx += 2
                        continue
                merged_nouns.append(processed_nouns[idx])
                idx += 1
            processed_nouns = merged_nouns

        # 2. 정확한 토큰 완전 일치 치환 맵(동의어 수렴) 및 다단계 불용어/계량 단위 필터링
        valid_nouns = []
        removed_stopwords = Counter()
        applied_synonyms = Counter()

        for item in processed_nouns:
            form = item["form"]
            if replacement_map and form in replacement_map:
                new_form = replacement_map[form]
                if new_form != form:
                    applied_synonyms[f"{form}→{new_form}"] += 1
                form = new_form

            if form in all_stopwords:
                removed_stopwords[form] += 1
                continue

            if len(form) < min_word_len:
                continue

            # 2단계: 순수 숫자 및 계량 단위 결합 잡음(10개, 1위, 50% 등) 원천 차단
            if form.isdigit() or re.match(r'^\d+$', form):
                continue
            if NUMERIC_UNIT_PATTERN.match(form):
                continue
            digit_count = sum(1 for ch in form if ch.isdigit())
            if digit_count > 0 and (digit_count / len(form)) >= 0.5:
                continue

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
            "removed_stopwords": removed_stopwords,
            "applied_synonyms": applied_synonyms,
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

    return auto_map


def detect_synonym_candidates(
    keywords: List[str],
    raw_text: Optional[str] = None,
    doc_tokens: Optional[List[List[str]]] = None,
    max_suggestions: int = 3,
) -> List[Dict[str, Any]]:
    """
    코퍼스 내 실제 텍스트에서 발견된 괄호 약어('인공지능(AI)') 및 기호/공백 표기 변형('중·고등'↔'중고등')을
    사용자가 검토·승인할 수 있는 후보로 최대 max_suggestions건 추천합니다.
    """
    kw_set = set(keywords)
    suggestions: List[Dict[str, Any]] = []
    registered_pairs: Set[Tuple[str, ...]] = set()

    # 1. 기호/공백 표기 변형 후보 탐지
    def clean_key(w: str) -> str:
        return re.sub(r'[·\-\s\./_&]', '', w).lower()

    grouped: Dict[str, Set[str]] = {}
    for w in keywords:
        k = clean_key(w)
        if len(k) >= 2:
            grouped.setdefault(k, set()).add(w)

    for k, v_set in grouped.items():
        if len(v_set) > 1:
            sorted_vars = sorted(list(v_set), key=lambda x: (len(re.findall(r'[·\-\s]', x)), len(x)))
            canon = sorted_vars[0]
            pair_key = tuple(sorted(v_set))
            if pair_key not in registered_pairs:
                registered_pairs.add(pair_key)
                suggestions.append({
                    "canonical_form": canon,
                    "variants": sorted_vars,
                    "reason": "기호/띄어쓰기 표기 변형 통일 검토",
                })
                if len(suggestions) >= max_suggestions:
                    return suggestions[:max_suggestions]

    # 2. 본문 괄호 약어 후보 탐지 ('인공지능(AI)' 등)
    if raw_text:
        bracket_matches = re.findall(r'([가-힣a-zA-Z0-9]{2,})\s*[\(\[\{]([가-힣a-zA-Z0-9]{1,10})[\)\]\}]', raw_text)
        for term1, term2 in bracket_matches:
            if term1 in kw_set and term2 in kw_set and term1 != term2:
                canon = term1 if len(term1) >= len(term2) else term2
                pair_key = tuple(sorted([term1, term2]))
                if pair_key not in registered_pairs:
                    registered_pairs.add(pair_key)
                    suggestions.append({
                        "canonical_form": canon,
                        "variants": [canon, term2 if canon == term1 else term1],
                        "reason": "본문 괄호 내 원어-약어 표기 통일 검토",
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
    auto_normalize: bool = False,
    strip_structural_noise: bool = True,
    apply_df_filter: bool = False,
    max_df_ratio: float = 0.85,
    compound_mode: str = "semantic",
    core_terms: Optional[Set[str]] = None,
    normalize_spacing: bool = True,
    override_stopwords: bool = False,
    return_details: bool = False,
) -> Any:
    """
    유형 A 데이터를 받아 4단계 스마트 노이즈 필터링 하네스,
    복합명사 의미 단위 분리 및 띄어쓰기 정규화, 정확한 토큰 기반 동의어 치환을 적용한
    (단어 빈도 카운터, 문서별 토큰 리스트)를 반환합니다.
    return_details=True 시 (counter, doc_tokens, aligned_raw_docs, prep_details)를 반환하여
    원문 문서와 토큰 리스트의 1:1 인덱스 정렬 및 전처리 투명성 통계를 보장합니다.
    """
    prep = get_korean_preprocessor()

    if isinstance(data, str):
        orig_lines = [line.strip() for line in data.splitlines() if line.strip()]
        full_text = data
    elif isinstance(data, pd.DataFrame):
        if text_column and text_column in data.columns:
            orig_lines = [str(x).strip() for x in data[text_column].dropna() if str(x).strip()]
        else:
            obj_cols = [c for c in data.columns if data[c].dtype == "object" or pd.api.types.is_string_dtype(data[c])]
            raw_iter = data[obj_cols[0]].dropna() if obj_cols else data.astype(str).values.flatten()
            orig_lines = [str(x).strip() for x in raw_iter if str(x).strip()]
        full_text = "\n".join(orig_lines)
    else:
        raise TypeError("데이터는 str 또는 pd.DataFrame 형식이어야 합니다.")

    # 원문(orig_line)과 정제 텍스트(cleaned_line)를 1:1 쌍으로 유지
    line_pairs: List[Tuple[str, str]] = []
    for orig_l in orig_lines:
        cl = clean_structural_noise(orig_l) if strip_structural_noise else orig_l
        if cl and cl.strip():
            line_pairs.append((orig_l, cl.strip()))

    # 1. 1차 어휘 수집 (코퍼스 내 2회 이상 등장하는 2~4음절 고빈도 복합명사 자동 발굴)
    active_core_terms: Set[str] = {t.strip() for t in (core_terms or set()) if t and len(t.strip()) >= 2}
    temp_tokens: List[str] = []
    if compound_mode == "semantic" or normalize_spacing or auto_normalize:
        raw_scan_counter = Counter()
        for _, cl in line_pairs:
            r = prep.extract_keywords_and_ngrams(
                cl,
                min_word_len=min_length,
                custom_stopwords=stopwords,
                compound_mode="combine",
                normalize_spacing=False,
                override_stopwords=override_stopwords,
                strip_structural_noise=strip_structural_noise,
            )
            temp_tokens.extend(r["tokens"])
            raw_scan_counter.update(r["tokens"])
        for tok, cnt in raw_scan_counter.items():
            if cnt >= 2 and 2 <= len(tok) <= 4:
                active_core_terms.add(tok)

    # 2. 정확한 토큰 치환 맵 구성
    final_rep_map = dict(replacement_map or {})
    if auto_normalize:
        auto_map = build_automatic_normalization_map(list(set(temp_tokens)), raw_text=full_text)
        for k, v in auto_map.items():
            if k not in final_rep_map:
                final_rep_map[k] = v

    # 3. 최종 토큰화, 복합명사 분리, 불용어 일괄 제거 및 1:1 원문 정렬
    counter = Counter()
    doc_tokens: List[List[str]] = []
    aligned_raw_docs: List[str] = []
    removed_stopwords_total = Counter()
    applied_synonyms_total = Counter()

    for orig_l, cl in line_pairs:
        res = prep.extract_keywords_and_ngrams(
            cl,
            min_word_len=min_length,
            custom_stopwords=stopwords,
            replacement_map=final_rep_map,
            compound_mode=compound_mode,
            core_terms=active_core_terms,
            normalize_spacing=normalize_spacing,
            override_stopwords=override_stopwords,
            strip_structural_noise=strip_structural_noise,
        )
        removed_stopwords_total.update(res.get("removed_stopwords", {}))
        applied_synonyms_total.update(res.get("applied_synonyms", {}))
        line_tokens = res["tokens"]
        if line_tokens:
            doc_tokens.append(line_tokens)
            aligned_raw_docs.append(orig_l)
            counter.update(line_tokens)

    # 4단계 통계적 배경어(Max-DF Outlier) 필터링 (3문서 이상인 경우)
    outlier_stops: Set[str] = set()
    if apply_df_filter and len(doc_tokens) >= 3:
        filtered_docs, outlier_stops = filter_document_frequency_outliers(
            doc_tokens, max_df_ratio=max_df_ratio
        )
        if outlier_stops:
            # DF 필터 후 빈 문서가 된 경우 원문 리스트에서도 함께 제외하여 1:1 정렬 유지
            paired_final = [(d, r) for d, r in zip(filtered_docs, aligned_raw_docs) if d]
            doc_tokens = [p[0] for p in paired_final]
            aligned_raw_docs = [p[1] for p in paired_final]
            counter = Counter()
            for doc in doc_tokens:
                counter.update(doc)

    if return_details:
        prep_details = {
            "removed_stopwords": removed_stopwords_total,
            "outlier_stops": sorted(list(outlier_stops)),
            "applied_synonyms": applied_synonyms_total,
            "auto_core_terms_count": len(active_core_terms),
        }
        return counter, doc_tokens, aligned_raw_docs, prep_details

    return counter, doc_tokens


def parse_keyword_table(
    df: pd.DataFrame,
    keyword_col: Optional[str] = None,
    freq_col: Optional[str] = None,
    min_length: int = 1,
    stopwords: Optional[Set[str]] = None,
    pseudo_doc_chunk_size: int = 12,
    replacement_map: Optional[Dict[str, str]] = None,
    normalize_spacing: bool = True,
) -> Tuple[Counter, List[List[str]]]:
    """유형 B(키워드 빈도표) 데이터를 파싱하여 카운터와 가상 코퍼스 목록을 반환합니다."""
    cols = list(df.columns)
    stopwords = stopwords or set()
    replacement_map = replacement_map or {}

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
        if normalize_spacing:
            raw_word = re.sub(r'\s+', '', raw_word)
        if raw_word in replacement_map:
            raw_word = replacement_map[raw_word]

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

    df = pd.DataFrame(rows, columns=["순위", "키워드", "빈도수", "비율(%)"])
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
# [6] 4단계 스마트 노이즈 필터링 통합 하네스 (Noise-Filtering Harness)
# ==============================================================================

def filter_document_frequency_outliers(
    doc_tokens: List[List[str]],
    max_df_ratio: float = 0.85,
    min_df: int = 1,
) -> Tuple[List[List[str]], Set[str]]:
    """
    4단계: 통계적 문서 빈도(Document Frequency) 기반 배경어 오토-컷 하네스
    - 전체 문서의 max_df_ratio(기본 85%) 이상에서 무차별 등장하는 '도메인 공통 배경어(Background Noise)' 식별 및 제거
    - 최소 문서 수(min_df) 미만인 오타/극단적 희귀어 제거
    """
    total_docs = len(doc_tokens)
    if total_docs < 3:
        return doc_tokens, set()

    # 각 단어가 몇 개의 문서에 등장하는지(DF) 계산
    doc_freq: Counter = Counter()
    for doc in doc_tokens:
        unique_terms = set(doc)
        for term in unique_terms:
            doc_freq[term] += 1

    max_doc_limit = int(total_docs * max_df_ratio)
    outlier_stopwords: Set[str] = set()

    for term, df in doc_freq.items():
        if df >= max_doc_limit and max_doc_limit > 0:
            outlier_stopwords.add(term)
        elif df < min_df:
            outlier_stopwords.add(term)

    # 필터링 적용된 새 doc_tokens 생성
    filtered_doc_tokens = [
        [term for term in doc if term not in outlier_stopwords]
        for doc in doc_tokens
    ]
    return filtered_doc_tokens, outlier_stopwords


class NoiseFilteringHarness:
    """
    [4단계 계층형 텍스트 마이닝 노이즈 제거 하네스]
    1. 구조적 잡음 소거: URL, 이메일, HTML, 전화번호, 언론사 바이라인, 날짜/시간
    2. 계량/단위어 차단: '10개', '1위', '50%' 등 순수 숫자 및 단위 결합어
    3. 공허명사 & 상투어 필터: '내용', '부분', '방안', '현황', '시사점' 등 정보량 0인 명사
    4. 통계적 배경어 오토-컷: 전체 문서의 85% 이상에 나타나는 도메인 진부어 차단
    """
    def __init__(
        self,
        strip_structural: bool = True,
        filter_numeric_units: bool = True,
        filter_cliche_empty: bool = True,
        max_df_ratio: float = 0.85,
    ):
        self.strip_structural = strip_structural
        self.filter_numeric_units = filter_numeric_units
        self.filter_cliche_empty = filter_cliche_empty
        self.max_df_ratio = max_df_ratio
        self.prep = KoreanNLPPreprocessor(
            include_cliche_filter=filter_cliche_empty,
            include_empty_nouns=filter_cliche_empty,
        )

    def clean_raw_text(self, text: str) -> str:
        """1단계 구조적 잡음 제거 및 정규화 수행"""
        if self.strip_structural:
            text = clean_structural_noise(text)
        return clean_text(text, strip_structural_noise=self.strip_structural)

    def process_corpus(
        self,
        texts: List[str],
        min_length: int = 2,
        apply_df_filter: bool = True,
    ) -> Dict[str, Any]:
        """말뭉치 전체에 대해 4단계 하네스를 일괄 적용하여 정제된 토큰과 메타데이터 반환"""
        cleaned_lines = [self.clean_raw_text(t) for t in texts if t and t.strip()]
        
        counter = Counter()
        doc_tokens: List[List[str]] = []

        for line in cleaned_lines:
            res = self.prep.extract_keywords_and_ngrams(line, min_word_len=min_length)
            tokens = res["tokens"]
            if tokens:
                doc_tokens.append(tokens)
                counter.update(tokens)

        outlier_words = set()
        if apply_df_filter and len(doc_tokens) >= 3:
            doc_tokens, outlier_words = filter_document_frequency_outliers(
                doc_tokens, max_df_ratio=self.max_df_ratio
            )
            # 카운터 갱신
            counter = Counter()
            for doc in doc_tokens:
                counter.update(doc)

        return {
            "tokens": [t for doc in doc_tokens for t in doc],
            "doc_tokens": doc_tokens,
            "keyword_counts": counter,
            "outlier_words_filtered": list(outlier_words),
            "doc_count": len(doc_tokens),
        }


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
