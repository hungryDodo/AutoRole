FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-devel

# Prevent interactive prompts during apt install.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

ARG USER_ID=1000
ARG GROUP_ID=1000
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PATH=/home/appuser/.local/bin:${PATH}

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    ninja-build \
    gperf \
    ccache \
    device-tree-compiler \
    git \
    iputils-ping \
    net-tools \
    dnsutils \
    wget \
    rsync \
    curl \
    unzip \
    vim \
    htop \
    tmux \
    screen \
    make \
    file \
    xz-utils \
    usbutils \
    dfu-util \
    openocd \
    minicom \
    python3-venv \
    libusb-1.0-0 \
    libudev-dev \
    ca-certificates \
    udev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip && \
    pip config set global.index-url "${PIP_INDEX_URL}"

# PyTorch is already installed in the base image. Keep common experiment tools
# from the previous project image, plus the current AutoRole-Tiny dependencies.
RUN pip3 install --default-timeout=100 \
    transformers \
    datasets \
    accelerate \
    bitsandbytes \
    sentencepiece \
    scipy \
    wandb \
    tensorboard \
    west

# Keep Node.js available for dashboards, docs tooling, and agent/dev utilities.
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
    apt-get update && apt-get install -y nodejs && \
    rm -rf /var/lib/apt/lists/*

# Setup non-root user with host UID/GID.
RUN if ! getent group "${GROUP_ID}" > /dev/null 2>&1; then groupadd -g "${GROUP_ID}" appuser; else groupmod -n appuser "$(getent group "${GROUP_ID}" | cut -d: -f1)"; fi && \
    if ! getent passwd "${USER_ID}" > /dev/null 2>&1; then useradd -l -u "${USER_ID}" -g "${GROUP_ID}" -m -s /bin/bash appuser; else usermod -l appuser "$(getent passwd "${USER_ID}" | cut -d: -f1)"; fi && \
    mkdir -p /home/appuser/projects/AutoRole && \
    chown -R appuser:appuser /home/appuser/projects

USER appuser

WORKDIR /home/appuser/projects/AutoRole

COPY --chown=appuser:appuser . /home/appuser/projects/AutoRole

RUN pip3 install --user --default-timeout=100 -r requirements.txt && \
    pip3 install --user --default-timeout=100 -e .

CMD ["/bin/bash"]
