# 글맥 인사이트 (Text Mining Studio) 프로덕션 Docker 이미지 (Hugging Face Spaces / Render / Cloud Run 호환)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

# 리눅스 한글 폰트(나눔고딕) 및 기본 빌드 도구 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-nanum \
    fonts-nanum-coding \
    build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && fc-cache -fv

# Hugging Face Spaces 보안을 위한 일반 사용자(UID 1000) 생성
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# 의존성 우선 설치 (Docker 레이어 캐싱 최적화)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 애플리케이션 전체 소스 복사
COPY --chown=user . .

# Hugging Face Spaces 기본 포트(7860) 및 클라우드 동적 PORT 환경변수 대응
EXPOSE 7860
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
