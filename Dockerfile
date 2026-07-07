FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

ARG USER_ID=1000
ARG GROUP_ID=1000

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    git \
    make \
    unzip \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid "${GROUP_ID}" appuser \
    && useradd --uid "${USER_ID}" --gid "${GROUP_ID}" --create-home --shell /bin/bash appuser

WORKDIR /workspace/AutoRole

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install -e .

COPY . .

RUN chown -R appuser:appuser /workspace/AutoRole
USER appuser

CMD ["/bin/bash"]
