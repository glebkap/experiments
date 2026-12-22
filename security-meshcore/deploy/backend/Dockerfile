FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir cryptography==44.0.1

WORKDIR /app
COPY app.py /app/app.py

RUN mkdir -p /data /firmware && \
    useradd --system --uid 10001 --no-create-home appuser && \
    chown -R appuser:appuser /app /data

USER appuser
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)" || exit 1

CMD ["python3", "/app/app.py"]
