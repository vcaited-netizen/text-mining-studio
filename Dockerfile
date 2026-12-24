# 글맥 인사이트 (Text Mining Studio) 프로덕션 Docker 이미지
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# 리눅스 한글 폰트(나눔고딕) 및 기본 빌드 도구 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-nanum \
    fonts-nanum-coding \
    build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && fc-cache -fv

# 의존성 우선 설치 (Docker 레이어 캐싱 최적화)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 애플리케이션 전체 소스 복사
COPY . .

# 클라우드 PaaS(Render, Railway, Cloud Run, HF Spaces 등) 동적 PORT 환경변수 대응
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
