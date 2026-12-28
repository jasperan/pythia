# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON=/usr/local/bin/python UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# The exact versions the tests ran with. Dependencies first, so that a code change reuses them.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable
# Baked in so that a running container needs no access to Hugging Face.
ENV HF_HOME=/opt/models
RUN /opt/venv/bin/python -c "from pythia import embeddings; embeddings.warm_up()"

FROM python:3.12-slim
# The folder has to exist with the right owner, or Docker creates the volume for root.
RUN useradd --create-home --uid 10001 pythia && install -d -o pythia -g pythia /home/pythia/.pythia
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
