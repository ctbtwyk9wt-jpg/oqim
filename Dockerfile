FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY artifacts ./artifacts
COPY reports ./reports
RUN useradd --uid 1000 app
USER app
ENV OQIM_HOME=/app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "oqim.service.app:app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
