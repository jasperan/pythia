# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 VIRTUAL_ENV=/opt/venv
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# The embedding models run on the CPU, so the CUDA build of torch would add 4 GB for nothing.
RUN uv venv /opt/venv \
 && uv pip install --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match .
# Baked in so that a running container needs no access to Hugging Face.
ENV HF_HOME=/opt/models
RUN /opt/venv/bin/python -c "from pythia import embeddings; from pythia.server import question_match; \
embeddings.warm_up(); assert question_match._get_verifier()"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 pythia
COPY --from=build /opt/venv /opt/venv
COPY --from=build --chown=pythia /opt/models /opt/models
ENV PATH=/opt/venv/bin:$PATH HF_HOME=/opt/models HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
USER pythia
WORKDIR /home/pythia
COPY pythia.yaml ./
VOLUME /home/pythia/.pythia
EXPOSE 8900
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8900/health', timeout=4)"]
CMD ["pythia", "serve", "--host", "0.0.0.0"]
