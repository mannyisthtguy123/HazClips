#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  HAZCLIPS STUDIO // RUNPOD 160GB VRAM BOOTSTRAP (PORT 5000)"
echo "============================================================"

# 1. Persistent Paths & ModelScope Cache (Keeps ~115GB+ off RunPod's small / disk)
export WORK_ROOT="${WORK_ROOT:-/workspace/hazclips}"
export HAZCLIPS_WORKSPACE="${WORK_ROOT}/workspace"
export HAZCLIPS_MODELS_DIR="/workspace/models"
export MODELSCOPE_CACHE="/workspace/ms_cache"
export TMPDIR="/workspace/tmp"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# HazClips Runtime Config (100% Local Disk via ModelScope — Zero Tokens/Logins)
export HAZCLIPS_PORT="5000"
export LLM_BACKEND="local"
export LLM_MS_REPO="huihui-ai/Huihui-MoE-23B-A4B-abliterated"
export IMAGE_MS_REPO="Qwen/Qwen-Image"
export VIDEO_MS_REPO="hf-diffusers/LTX-2.3-Distilled-Diffusers"
export VOICE_DESIGN_MS_REPO="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
export VOICE_CLONE_MS_REPO="Qwen/Qwen3-TTS-12Hz-1.7B-Base"

mkdir -p "$WORK_ROOT" "$HAZCLIPS_WORKSPACE" "$HAZCLIPS_MODELS_DIR" "$MODELSCOPE_CACHE" "$TMPDIR"

# Pre-flight check before downloading ~115GB of weights
if [[ ! -f "$WORK_ROOT/server.py" || ! -f "$WORK_ROOT/index.html" ]]; then
  echo "[ERROR] Missing server.py or index.html inside $WORK_ROOT"
  echo "        Place both files in $WORK_ROOT and re-run: bash boot.sh"
  exit 1
fi

# 2. System Dependencies (FFmpeg muxing, SoX/libsndfile for Qwen3-TTS, build tools for FlashAttn)
echo "[1/5] Installing system dependencies..."
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  build-essential \
  python3-dev \
  ffmpeg \
  libsndfile1 \
  sox \
  libsox-fmt-all \
  git \
  git-lfs \
  curl \
  wget \
  tmux \
  libgl1 \
  libglib2.0-0
git lfs install --skip-repo >/dev/null 2>&1 || true

# 3. Python Dependencies (Preserves RunPod's prebuilt CUDA PyTorch/Torchaudio wheels)
echo "[2/5] Installing all Python dependencies..."
pip install -q --upgrade pip wheel setuptools packaging ninja

# Web server, video/image processing, audio DSP (librosa/soundfile), and ModelScope
pip install -q --upgrade \
  fastapi \
  "uvicorn[standard]" \
  pydantic \
  requests \
  pillow \
  numpy \
  scipy \
  soundfile \
  librosa \
  av \
  imageio \
  imageio-ffmpeg \
  einops \
  sentencepiece \
  protobuf \
  safetensors \
  modelscope \
  accelerate \
  transformers

# Latest Diffusers from main (required for LTX2ImageToVideoPipeline & Qwen-Image)
pip install -q --upgrade git+https://github.com/huggingface/diffusers.git

# Qwen3-TTS Voice Design & Voice Clone Engine
pip install -q --upgrade qwen-tts

# FlashAttention 2 for H100/A100/B200 acceleration (falls back cleanly to PyTorch SDPA if skipped)
echo "[3/5] Installing FlashAttention 2..."
pip install -q --upgrade flash-attn --no-build-isolation || \
  echo "[WARN] flash-attn build skipped — PyTorch SDPA will be used automatically."

# 4. Pre-Download All 5 Models to /workspace/models via ModelScope (No Login Required)
echo "[4/5] Pre-caching all HazClips models into $HAZCLIPS_MODELS_DIR ..."
python3 - <<'PY'
import os
from modelscope.hub.snapshot_download import snapshot_download

models = {
    "llm": os.environ["LLM_MS_REPO"],
    "image": os.environ["IMAGE_MS_REPO"],
    "video": os.environ["VIDEO_MS_REPO"],
    "voice_design": os.environ["VOICE_DESIGN_MS_REPO"],
    "voice_clone": os.environ["VOICE_CLONE_MS_REPO"],
}

for slot, repo_id in models.items():
    target = f"/workspace/models/{slot}"
    print(f"  -> Syncing {repo_id} -> {target} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=target,
        ignore_patterns=["*.msgpack", "*.h5", "original/*"],
    )
print("  -> All 5 HazClips models cached locally and verified.")
PY

# 5. Launch HazClips Server on Port 5000
echo "[5/5] Launching HazClips on 0.0.0.0:${HAZCLIPS_PORT} ..."
echo "      RunPod Proxy URL: https://${RUNPOD_POD_ID:-your-pod-id}-${HAZCLIPS_PORT}.proxy.runpod.net"
cd "$WORK_ROOT"
exec python3 server.py