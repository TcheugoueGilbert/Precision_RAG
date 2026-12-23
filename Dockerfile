FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY promptly ./promptly
COPY app ./app
COPY data ./data
RUN useradd -m appuser && mkdir -p /app/outputs && chown -R appuser /app
USER appuser
EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "promptly.api:app", "--host", "0.0.0.0", "--port", "8000"]
