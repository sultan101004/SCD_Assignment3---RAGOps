FROM python:3.12.15-slim-trixie
RUN pip install --no-cache-dir httpx==0.28.1 pyyaml chromadb-client==1.0.12 numpy
WORKDIR /app
COPY eval/ /app/eval/
RUN useradd -u 10001 app && chown -R app /app
USER 10001
