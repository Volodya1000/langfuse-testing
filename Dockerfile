FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim@sha256:e5b65587bce7de595f299855d7385fe7fca39b8a74baa261ba1b7147afa78e58

ARG RUNNER_UID=1000
ARG RUNNER_GID=1000
ARG EVAL_GIT_REVISION
ENV EVAL_GIT_REVISION=${EVAL_GIT_REVISION} \
    HF_HOME=/home/evaluator/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    RAGAS_DO_NOT_TRACK=true \
    UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project --no-python-downloads --no-cache
RUN groupadd -g "$RUNNER_GID" evaluator \
    && useradd --create-home -u "$RUNNER_UID" -g evaluator evaluator \
    && mkdir -p /app/results "$HF_HOME" \
    && chown -R evaluator:evaluator /app/results /home/evaluator

COPY main.py import_dataset.py ./
COPY clients/ clients/
COPY experiment/ experiment/
COPY metrics/ metrics/
COPY settings/ settings/
COPY utils/ utils/

USER evaluator
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
