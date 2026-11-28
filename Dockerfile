FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu     && pip install --no-cache-dir -r requirements-app.txt     && useradd --create-home --uid 10001 appuser     && mkdir -p models results data && chown -R appuser:appuser /app
COPY --chown=appuser:appuser app.py train.py ./
COPY --chown=appuser:appuser .streamlit/ .streamlit/
COPY --chown=appuser:appuser static/ static/
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
