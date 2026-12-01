# evalgate runner image. Code + pinned deps are baked in; golden/, prompts/, config/ and
# baselines/ are mounted at run time (-v "$PWD:/work") so one image can gate any repo.
# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES \
    DEEPEVAL_UPDATE_WARNING_OPT_IN=NO

WORKDIR /app
COPY requirements.lock ./
# Optional: behind a TLS-inspecting proxy, pass its CA with
#   docker build --secret id=pip_ca,src=/path/to/ca.crt .
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install -r requirements.lock
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps . && useradd --create-home --uid 1001 evalgate

USER evalgate
WORKDIR /work
ENTRYPOINT ["evalgate"]
CMD ["--help"]
