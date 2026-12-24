---
title: 글맥 인사이트 (Glmaek Insight)
emoji: 🔬
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🔬 글맥 인사이트 (Text Mining Studio)

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.35%2B-FF4B4B.svg)](https://streamlit.io/)
[![Kiwi NLP](https://img.shields.io/badge/NLP-Kiwi%200.17%2B-green.svg)](https://github.com/bab2min/kiwipiepy)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Text Mining Studio**는 뉴스 기사, 학술 논문 초록, 정책 보고서, 인터뷰 녹취록, 설문 주관식 응답 등 대규모 한국어 비정형 텍스트를 손쉽게 수집·정제하고, 고도의 통계 분석 및 머신러닝 모델링을 통해 **실무 및 정책 의사결정에 직결되는 심층 인사이트를 도출하는 차세대 웹 기반 텍스트 마이닝 플랫폼**입니다.

---

## 📑 목차
1. [핵심 차별화 특장점](#-핵심-차별화-특장점)
2. [전체 분석 파이프라인 아키텍처](#-전체-분석-파이프라인-아키텍처)
3. [5대 분석 탭 상세 가이드](#-5대-분석-탭-상세-가이드)
4. [적용된 4대 핵심 NLP 하네스](#-적용된-4대-핵심-nlp-하네스)
5. [설치 및 실행 방법](#-설치-및-실행-방법)
6. [프로젝트 구조](#-프로젝트-구조)
7. [자주 묻는 질문 (FAQ)](#-자주-묻는-질문-faq)

---

## 🌟 핵심 차별화 특장점

1. **100% 도메인 독립적 범용 파이프라인 (Domain-Agnostic)**
   - 교육, 의료, 금융, 법률, 마케팅, 정책 연구 등 어떤 분야의 데이터를 입력해도 특정 도메인에 편향되지 않고 데이터 본연의 언어적 구조를 완벽하게 분석합니다.
2. **단어 나열을 극복한 '실무 인사이트 도출 하네스' (Topic-to-Insight Synthesis)**
   - 단순한 확률 단어 나열(Bag-of-Words)에 그치던 기존 LDA 분석의 한계를 넘어, **실제 대표 원문 문맥 발췌(Exemplar Grounding)**와 **3차원 실무 인사이트(현황 맥락 ➔ 병목 리스크 ➔ 실행 제언)**를 자동으로 합성합니다.
3. **완벽한 한국어 자연어 처리 (HUMANIZE-KOREAN)**
   - 한국어 음절 종성(받침) 분석을 통한 조사(`은/는`, `이/가`, `을/를`, `와/과`) 100% 자동 일치 및 기계적 번역투를 배제한 유려한 전문가 문체를 제공합니다.
4. **결점 없는 무결점 아키텍처 (IMPECCABLE)**
   - 윈도우 환경 한글 폰트(나눔바른고딕, 맑은 고딕) 자동 주입으로 차트 폰트 깨짐 및 뒤집힘을 원천 차단하고, 엑셀 및 ZIP 일괄 다운로드를 완벽 지원합니다.

---

## 🏗️ 전체 분석 파이프라인 아키텍처

```mermaid
flowchart TD
    Raw["📄 원문 텍스트 (TXT, CSV, XLSX)"] --> Harness1["🛡️ 4단계 스마트 노이즈 필터링 하네스<br/>(URL, 이메일, 바이라인, 단위어, 공허명사 차단)"]
    Harness1 --> Kiwi["🥝 0-Gap 형태소 분석기 (Kiwi NLP)<br/>(공백 없는 복합명사 결합 보존)"]
    Kiwi --> HITL["✨ AI 오토파일럿 & 정규화 맵<br/>(가운뎃점, 괄호 약어, 공용어 무클릭 수렴)"]
    
    HITL --> Tab1["📊 Tab 1: 빈도 & TF-IDF 분석"]
    HITL --> Tab2["🔗 Tab 2: 엄격 물리적 인접 N-gram"]
    HITL --> Tab3["🧠 Tab 3: 최적 LDA 토픽 & 심층 인사이트"]
    HITL --> Tab4["🕸️ Tab 4: 의미 연결망 & CNM 메타 그래프"]
    
    Tab1 & Tab2 & Tab3 & Tab4 --> Tab5["📑 Tab 5: 서식화 엑셀 & 고해상도 ZIP 익스포터"]
```

---

## 🔍 5대 분석 탭 상세 가이드

| 탭 번호 | 분석 모듈 명칭 | 주요 산출물 및 특징 |
| :--- | :--- | :--- |
| **Tab 1** | **단어 빈도 & TF-IDF** | • 빈도 및 TF-IDF 가중치 상위 30대 키워드 비교<br/>• 분석가 주도형 도메인 중요도 수동 가중치(0.5x~2.0x) 미세 조정<br/>• 고해상도 한글 워드클라우드 및 수평 바 차트 생성 |
| **Tab 2** | **N-gram 연어 분석** | • 문장부호/개행을 건너뛰는 환각적 결합을 차단한 **엄격 물리적 인접(Strict Adjacency) N-gram**<br/>• 2-gram(바이그램), 3-gram(트라이그램), 4-gram(포그램) 동시 자동 산출 |
| **Tab 3** | **최적 LDA 토픽 분석** | • Coherence(UMass) 지표 기반 **단일 최적 토픽 수($k$)** 자동 탐색<br/>• **실제 대표 원문 문맥 발췌 (Exemplar Grounding)**<br/>• 토픽별 코퍼스 점유율(Prevalence) 산출 및 프리미엄 도넛 차트<br/>• 3차원 실무 인사이트(현황 맥락 ➔ 핵심 병목 ➔ 실행 권고) 카드 |
| **Tab 4** | **의미 연결망 & 군집 분석** | • 상위 50대 키워드 동출현 행렬 및 3대 중심성(연결, 매개, 근접) 정밀 산출<br/>• Spring Layout 전체 연결망 시각화<br/>• CNM 모듈래리티 군집별 유도 서브그래프 그리드<br/>• **군집 간 상호연결 메타 그래프 (총 빈도수 비례 원 크기 차등화)** |
| **Tab 5** | **서식화 엑셀 리포트** | • 모든 분석 데이터가 탭별로 자동 분류된 연구용 통합 Excel 파일(.xlsx)<br/>• 300 DPI 고해상도 시각화 차트 이미지 일괄 ZIP 다운로드 |

---

## 🛡️ 적용된 4대 핵심 NLP 하네스

### 1. 0-Gap 복합명사 결합 보존 (Compound Noun Preservation)
원문에서 공백 없이 붙여 쓴 복합 명사(예: `학교생활기록부`, `고교학점제`, `인공지능`)를 형태소 분석기가 `학교 + 생활 + 기록부`로 과다 분절하지 않고, 원형 그대로 온전한 단일 토큰으로 결합하여 분석합니다.

### 2. 4단계 계층형 노이즈 필터링 (Noise-Filtering Harness)
- **1단계 (구조적 잡음 소거)**: URL 링크, 이메일, HTML 태그, 전화번호, 기자 바이라인, 날짜/시간 포맷 정규식 소거
- **2단계 (계량 단위 결합어 차단)**: `10개`, `1위`, `2단계`, `50%`, `100억원` 등 수치 복합어 필터링
- **3단계 (공허 명사 & 상투어 필터)**: `내용`, `부분`, `사항`, `측면`, `방안`, `현황` 등 정보량이 없는 껍데기 명사 차단
- **4단계 (초고빈도 배경어 오토-컷)**: 전체 문서의 85% 이상에서 공통 등장하는 진부어 자동 컷

### 3. 토픽-인사이트 합성 하네스 (Topic-to-Insight Synthesis)
확률 단어 나열의 한계를 넘어, 해당 토픽 확률이 가장 높은 실제 원문 문장을 발췌하고 정책 보고서 수준의 3차원 실행 시사점을 자동 구성합니다.

### 4. 자연스러운 한국어화 엔진 (HUMANIZE-KOREAN)
유니코드 한글 음절 종성(받침) 분석을 통해 조사를 100% 정확하게 맞추며, 수동태 피동형("~되어집니다")을 배제한 유려한 전문가 문체를 제공합니다.

---

## 🚀 설치 및 실행 방법

### 요구 사항
- Windows 10 / 11 (또는 macOS, Linux)
- Python 3.9 이상

### 로컬 실행 (가장 추천)
프로젝트 폴더 내의 실행 배치 파일을 더블클릭합니다:
```bash
run_app.bat 더블클릭
```
실행 후 브라우저가 열리며 **[http://localhost:8501](http://localhost:8501)** 로 자동 연결됩니다.

### 수동 실행 (터미널)
```bash
# 1. 의존 패키지 설치
pip install -r requirements.txt

# 2. 웹앱 실행
streamlit run app.py
```

---

## 📁 프로젝트 구조

```
text-mining-studio/
├── app.py                      # Streamlit 웹 플랫폼 메인 대시보드
├── run_app.bat                 # 원클릭 서버 실행기 (UTF-8 인코딩 보정)
├── requirements.txt            # 파이썬 의존 패키지 명세
├── packages.txt                # 클라우드 배포용 리눅스 폰트 패키지
├── README.md                   # 표준 기술 문서 (KORDOC 표준)
├── modules/                    # 핵심 분석 엔진
│   ├── preprocessor.py         # 0-Gap 복합명사 & 4단계 노이즈 필터링
│   ├── korean_humanizer.py     # HUMANIZE-KOREAN 조사 일치 및 문체 합성기
│   ├── freq_tfidf.py           # 단어 빈도 및 TF-IDF 가중치 산출
│   ├── ngram_analyzer.py       # 엄격 물리적 인접 2·3·4-gram 추출
│   ├── lda_analyzer.py         # 최적 LDA 토픽 & 대표 원문 발췌 하네스
│   ├── network_analyzer.py     # 동출현 네트워크, 중심성 및 메타 그래프
│   ├── excel_exporter.py       # 서식화 엑셀 리포트 및 ZIP 압축기
│   └── font_manager.py         # 한글 폰트 자동 주입 및 마이너스 부호 보정
├── sample_data/                # 테스트용 예제 데이터
│   ├── sample_raw_text.txt     # 유형 A: 비정형 원문 텍스트 샘플
│   └── sample_keyword_table.csv# 유형 B: 집계된 키워드 빈도표 샘플
└── tests/                      # 단위 및 통합 테스트 스위트
    ├── test_preprocessor.py    # 형태소 및 복합명사 보존 검증
    ├── test_noise_harness.py   # 4단계 노이즈 필터링 검증
    └── test_lda_insight_harness.py # 토픽 인사이트 및 대표 문맥 발췌 검증
```

---

## ❓ 자주 묻는 질문 (FAQ)

**Q. 차트에서 한글이 네모(`[?]`)로 깨지거나 마이너스 부호가 깨져 보입니다.**  
A. `modules/font_manager.py`가 시스템에 설치된 나눔바른고딕 또는 맑은 고딕 폰트를 자동으로 탐색하여 `matplotlib`의 최우선 폰트로 주입하므로 한글 깨짐이 발생하지 않습니다.

**Q. 내 컴퓨터가 꺼져도 언제 어디서나 접속할 수 있나요?**  
A. 깃허브 저장소와 연동하여 [Streamlit Community Cloud](https://share.streamlit.io/)에 무료로 배포하시면 24시간 접속 가능한 고유 웹 주소(`https://...streamlit.app`)가 부여됩니다.

---

## 📄 라이선스
본 프로젝트는 [MIT License](LICENSE)에 따라 자유롭게 사용, 수정, 배포할 수 있습니다.
