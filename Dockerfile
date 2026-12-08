FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    CHROMA_TELEMETRY_IMPL=none \
    AQARVISION_API_URL=http://127.0.0.1:8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-frontend.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt -r requirements-frontend.txt

COPY . .
RUN chmod -R 777 /app

EXPOSE 7860

CMD ["bash", "-c", "uvicorn api.main:app --host 127.0.0.1 --port 8000 & exec streamlit run app/main.py --server.port 7860 --server.address 0.0.0.0 --server.headless true"]