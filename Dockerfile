FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 HF_HOME=/app/hf_cache
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model during the build, so containers start quickly and work without Hugging Face access
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY . .
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
# Shell form so ${PORT} is read at start-up (Cloud Run sets PORT=8080; Hugging Face Spaces uses app_port)
CMD uvicorn api:app --host 0.0.0.0 --port ${PORT}
