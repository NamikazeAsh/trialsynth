FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev git \
 && rm -rf /var/lib/apt/lists/* && useradd --create-home trialkg
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --group trialkg --no-install-project
COPY src src
RUN uv sync --locked --no-default-groups --group trialkg
USER trialkg
ENV PATH=/app/.venv/bin:$PATH
RUN python -c "from trialsynth.trialkg.embed import model; model()" \
 && python -c "import gilda; gilda.ground('aspirin')"
ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
