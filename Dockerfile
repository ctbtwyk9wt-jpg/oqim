FROM python:3.13 AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# LightGBM needs the OpenMP runtime, which the slim image does not have.
RUN pip install --no-cache-dir --prefix=/install . && cp -L /usr/lib/*-linux-gnu/libgomp.so.1 /install/lib/

FROM python:3.13-slim
COPY --from=build /install /usr/local
RUN ldconfig && useradd --uid 1000 app
WORKDIR /app
COPY artifacts ./artifacts
COPY reports ./reports
USER app
ENV OQIM_HOME=/app MPLCONFIGDIR=/tmp
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "oqim.service.app:app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
