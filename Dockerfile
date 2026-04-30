FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-devel

# Prevent interactive prompts during apt install
ENV DEBIAN_FRONTEND=noninteractive

ARG USER_ID=1009
ARG GROUP_ID=1009

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    iputils-ping \
    wget \
    rsync \
    curl \
    vim \
    htop \
    tmux \
    screen \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip && \
    pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# PyTorch is already installed in this base image!
# We just need to install common LLM dependencies
RUN pip3 install --default-timeout=100 transformers datasets accelerate bitsandbytes sentencepiece scipy wandb tensorboard

# Install Node.js & NPM environment
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
    apt-get install -y nodejs && \
    rm -rf /var/lib/apt/lists/*

# Setup non-root user with host UID/GID
RUN if ! getent group ${GROUP_ID} > /dev/null 2>&1; then groupadd -g ${GROUP_ID} appuser; else groupmod -n appuser $(getent group ${GROUP_ID} | cut -d: -f1); fi && \
    if ! getent passwd ${USER_ID} > /dev/null 2>&1; then useradd -l -u ${USER_ID} -g ${GROUP_ID} -m -s /bin/bash appuser; else usermod -l appuser $(getent passwd ${USER_ID} | cut -d: -f1); fi && \
    mkdir -p /home/appuser/projects/swarm_research && \
    chown -R appuser:appuser /home/appuser/projects/swarm_research

# Switch to the new user for subsequent commands
USER appuser

WORKDIR /home/appuser/projects/swarm_research

CMD ["/bin/bash"]
