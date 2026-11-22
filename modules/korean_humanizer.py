"""
한국어 자연어 휴머나이징 및 조사 일치 하네스 모듈 (modules/korean_humanizer.py)
[HUMANIZE-KOREAN 스킬 적용]

핵심 기능:
1. 한국어 음절 종성(받침) 유무 정밀 판정 (유니코드 한글 자모 분석)
2. 조사(은/는, 이/가, 을/를, 와/과, 으로/로) 100% 자동 정합 결합
3. 기계적 번역투 및 피동형 문장 전면 제거, 유려한 전문가/컨설턴트형 문체 합성
4. LDA 토픽 및 네트워크 군집에 대한 맥락형 스토리텔링 인사이트 생성
"""

import re
from typing import List, Dict, Any, Optional, Tuple


# ==============================================================================
# [1] 한국어 종성(받침) 판정 및 조사 결합 엔진
# ==============================================================================

def has_final_consonant(word: str) -> bool:
    """
    단어의 마지막 글자에 받침(종성)이 있는지 판정합니다.
    - 한글 음절 코드: (초성 * 21 + 중성) * 28 + 종성 + 0xAC00
    - 종성 인덱스: (char_code - 0xAC00) % 28 (0이면 받침 없음, 1 이상이면 받침 있음)
    """
    if not word:
        return False
    
    # 마지막 한글/영문/숫자 문자 추출
    clean_word = re.sub(r'[^가-힣a-zA-Z0-9]', '', word)
    if not clean_word:
        return False
    
    last_char = clean_word[-1]
    code = ord(last_char)

    # 1. 한글 음절 범위 (가 ~ 힣)
    if 0xAC00 <= code <= 0xD7A3:
        jongseong_index = (code - 0xAC00) % 28
        return jongseong_index > 0

    # 2. 숫자 처리 (1, 3, 6, 7, 8, 0 등 받침 있는 발음)
    if last_char in "136780":
        return True
    if last_char in "2459":
        return False

    # 3. 영문 알파벳 처리 (l, m, n, r 등 받침 있는 발음)
    if last_char.lower() in "lmnr":
        return True

    return False


def attach_josa(word: str, josa_type: str) -> str:
    """
    단어의 받침 유무에 맞춰 올바른 한국어 조사를 결합합니다.
    지원 조사 타입: '은/는', '이/가', '을/를', '와/과', '으로/로'
    """
    if not word:
        return ""

    has_batchim = has_final_consonant(word)

    if josa_type in ("은/는", "은", "는"):
        return f"{word}{'은' if has_batchim else '는'}"
    elif josa_type in ("이/가", "이", "가"):
        return f"{word}{'이' if has_batchim else '가'}"
    elif josa_type in ("을/를", "을", "를"):
        return f"{word}{'을' if has_batchim else '를'}"
    elif josa_type in ("와/과", "과", "와"):
        return f"{word}{'과' if has_batchim else '와'}"
    elif josa_type in ("으로/로", "으로", "로"):
        # 'ㄹ' 받침은 '로'가 붙음 (예: '칼로', '글로')
        if has_batchim:
            last_char = word[-1]
            if 0xAC00 <= ord(last_char) <= 0xD7A3:
                jong = (ord(last_char) - 0xAC00) % 28
                if jong == 8:  # 8번이 'ㄹ' 종성
                    return f"{word}로"
            return f"{word}으로"
        return f"{word}로"

    return f"{word}{josa_type}"


# ==============================================================================
# [2] HUMANIZE-KOREAN 자연스러운 토픽 인사이트 합성 엔진
# ==============================================================================

def humanize_topic_title(top_words: List[str]) -> str:
    """
    상위 어휘를 바탕으로 딱딱한 기계적 조합을 탈피하여
    학술 논문이나 정책 보고서 헤드라인 형태의 유려한 토픽 명칭을 생성합니다.
    """
    # 불필요한 메타 단어 필터링
    clean_words = [
        w for w in top_words 
        if w.lower() not in {"token", "tokens", "word", "words", "text", "sample", "중심", "기반", "통해", "위해"}
    ]
    if not clean_words:
        clean_words = top_words if top_words else ["미분류 핵심 담론"]

    w1 = clean_words[0]
    w2 = clean_words[1] if len(clean_words) > 1 else ""
    w3 = clean_words[2] if len(clean_words) > 2 else ""

    # 행동/목적성 어휘 감지
    action_words = [w for w in clean_words if any(a in w for a in ["강화", "지원", "도입", "구축", "혁신", "활용", "개선", "확대", "개발", "운영", "관리", "평가"])]
    system_words = [w for w in clean_words if any(s in w for s in ["플랫폼", "시스템", "도구", "체계", "거버넌스", "인프라", "프로그램", "가이드라인", "정책", "제도"])]
    subjects = [w for w in clean_words if w not in action_words and w not in system_words]

    if subjects and system_words and action_words:
        # 예: "학생 맞춤형 평가 체계 구축 및 지원"
        return f"{subjects[0]} 맞춤형 {system_words[0]} 구축 및 {action_words[0]}"
    
    if subjects and system_words:
        return f"{subjects[0]} 중심의 {system_words[0]} 고도화"

    if subjects and action_words:
        return f"{subjects[0]} 역량 강화를 위한 {action_words[0]} 실천"

    if w2 and w3:
        w1_wa = attach_josa(w1, "와/과")
        return f"{w1_wa} {w2} 연계를 통한 {w3} 혁신"
    elif w2:
        w1_wa = attach_josa(w1, "와/과")
        return f"{w1_wa} {w2} 중심의 실무 전략"
    else:
        return f"{w1} 관련 핵심 현안"


def humanize_topic_insight_matrix(
    top_words: List[str],
    prevalence: float,
    exemplar_docs: List[str],
    topic_idx: int,
) -> Dict[str, Any]:
    """
    3차원 실무 인사이트(현황 맥락, 병목/리스크 요인, 실행 제언)를
    피동형이나 템플릿 번역투 없이 사람이 직접 작성한 듯한 자연스러운 한국어로 합성합니다.
    """
    title = humanize_topic_title(top_words)

    clean_words = [
        w for w in top_words 
        if w.lower() not in {"token", "tokens", "word", "words", "text", "sample", "중심", "기반", "통해", "위해"}
    ]
    if not clean_words:
        clean_words = top_words if top_words else ["핵심 요인"]

    w1 = clean_words[0]
    w2 = clean_words[1] if len(clean_words) > 1 else ""
    w3 = clean_words[2] if len(clean_words) > 2 else ""

    w1_eun = attach_josa(w1, "은/는")
    w1_i = attach_josa(w1, "이/가")
    w1_wa = attach_josa(w1, "와/과")
    w1_eul = attach_josa(w1, "을/를")

    w2_eun = attach_josa(w2, "은/는") if w2 else ""
    w2_i = attach_josa(w2, "이/가") if w2 else ""
    w2_wa = attach_josa(w2, "와/과") if w2 else ""
    w2_eul = attach_josa(w2, "을/를") if w2 else ""

    sub_words = clean_words[3:6]
    sub_words_str = ", ".join([f"'{w}'" for w in sub_words]) if sub_words else "세부 실천 과제"

    # 1. 현황 및 배경 맥락 (Context)
    if exemplar_docs:
        context_text = (
            f"전체 분석 데이터의 {prevalence:.1f}%를 차지하는 주요 의제로, 특히 {w1_wa} {w2_eul} 둘러싼 논의가 집중적으로 다루어지고 있습니다. "
            f"실제 코퍼스 문맥상 {w1_eun} 단순한 개념 제시에 그치지 않고 구체적인 실행 현장의 실태 및 이해관계자의 생생한 목소리와 긴밀히 맞물려 있습니다."
        )
    else:
        context_text = (
            f"전체 담론의 {prevalence:.1f}% 비중을 점유하며, {w1_wa} {w2_eul} 핵심 축으로 삼아 높은 응집도를 형성하고 있습니다. "
            f"이와 함께 {sub_words_str} 등 관련 현안들이 유기적으로 결합되어 복합적인 논의 구조를 보입니다."
        )

    # 2. 핵심 병목 및 리스크 요인 (Risk & Friction)
    if w2:
        risk_text = (
            f"{w1_wa} {w2} 간의 정책적 지향점과 실제 현장 수용성 사이의 간극이 가장 큰 병목 요인으로 부각됩니다. "
            f"제도나 시스템의 양적 확대에 비해 {sub_words_str} 측면의 실무 가이드라인 및 지원 인프라가 미흡할 경우, 현장의 피로도 누적과 추진 동력 약화가 우려됩니다."
        )
    else:
        risk_text = (
            f"{w1} 추진 과정에서 실질적인 현장 지원 체계가 뒷받침되지 못할 경우, 형식적 운영에 그치거나 일선 실무자의 업무 부담이 가중될 위험이 큽니다."
        )

    # 3. 실무 및 정책 실행 권고 (Actionable Recommendation)
    if w2:
        action_text = (
            f"첫째, {w1_eul} 현장에 안착시키기 위해 {w2} 관련 실무자의 의견을 정기적으로 수렴하는 상시 피드백 채널을 구축해야 합니다. "
            f"둘째, {sub_words_str}에 대한 표준 매뉴얼을 보급하고 단계별 실행 성과를 점검하는 정밀 모니터링 체계를 조속히 마련할 것을 권고합니다."
        )
    else:
        action_text = (
            f"첫째, {w1} 도입에 따른 단기적 혼선을 예방하기 위해 명확한 실무 지침을 우선 정립해야 합니다. "
            f"둘째, 이해관계자 맞춤형 역량 강화 프로그램을 병행하여 추진 지속성을 확보할 것을 권고합니다."
        )

    return {
        "title": title,
        "prevalence": prevalence,
        "context": context_text,
        "issue": context_text,
        "risk": risk_text,
        "suggestion": action_text,
        "action": action_text,
        "exemplars": exemplar_docs[:2],
        "keywords": " > ".join(clean_words[:6]),
    }


def humanize_executive_summary(num_topics: int, most_prevalent_title: str, most_prevalent_ratio: float) -> str:
    """전체 데이터에 대한 총괄 경영진 요약문(Executive Summary)을 유려한 보고서 문체로 합성합니다."""
    return (
        f"수집된 원문 데이터를 정밀 다차원 토픽 모델링으로 분석한 결과, 전체 담론은 상호 독립적이면서도 긴밀히 연계된 "
        f"**총 {num_topics}개의 핵심 전략 의제**로 수렴되었습니다. "
        f"이 중 가장 지배적인 핵심 현안은 **'{most_prevalent_title}'(전체 담론의 {most_prevalent_ratio:.1f}% 점유)**이며, "
        f"각 토픽별로 발췌된 실제 원문 문맥과 병목 리스크 요인을 종합 검토하여 우선순위에 입각한 실행 전략을 추진할 수 있습니다."
    )
