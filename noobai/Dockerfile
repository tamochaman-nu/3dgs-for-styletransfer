FROM nvidia/cuda:12.6.3-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
# ホスト側ユーザーとUID/GIDを合わせ、マウント先にroot所有のファイルができないようにする
ARG USERNAME=dev
ARG UID=1000
ARG GID=1000

ENV TZ=Asia/Tokyo \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

# ---- システムパッケージ ----
# libgl1 / libglib2.0-0 は opencv（controlnet_aux の依存）に必要
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv python-is-python3 \
        git git-lfs wget curl ca-certificates tzdata \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel

# ---- PyTorch（CUDA 12.6ビルド）----
# 最新の diffusers / transformers は torch>=2.6 が必須（cu121 は 2.5.x 止まりなので不可）
RUN pip install torch==2.14.1 torchvision==0.29.1 \
        --index-url https://download.pytorch.org/whl/cu126

# 以降の pip install で torch が勝手に上書きされないよう制約ファイルで固定
RUN printf "torch==2.14.1\ntorchvision==0.29.1\n" > /etc/pip-constraints.txt
ENV PIP_CONSTRAINT=/etc/pip-constraints.txt

# ---- diffusers 周り ----
RUN pip install \
        diffusers transformers accelerate safetensors \
        "huggingface_hub[cli]" \
        controlnet_aux \
        pillow numpy scipy matplotlib tqdm

# ---- 非rootユーザー ----
RUN groupadd -g ${GID} ${USERNAME} \
    && useradd -m -u ${UID} -g ${GID} -s /bin/bash ${USERNAME} \
    && mkdir -p /workspace /cache/huggingface \
    && chown -R ${UID}:${GID} /workspace /cache

USER ${USERNAME}
WORKDIR /workspace
CMD ["bash"]