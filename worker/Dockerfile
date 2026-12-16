# NVIDIA CUDA Worker 容器（保留官方镜像自带的 CUDA PyTorch，不重复覆盖 torch）
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ARG PIP_INDEX_URL=
ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    HF_HUB_DISABLE_XET=1 \
    ULTRALYTICS_AUTOINSTALL=0 \
    ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS=1
WORKDIR /app/worker

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY worker/requirements.txt ./requirements.txt
# 过滤掉 torch 行，保留基础镜像自带的 CUDA PyTorch
RUN grep -viE '^\s*torch(vision|audio)?(\s|[=<>!~]|$)' requirements.txt > /tmp/req_notorch.txt \
    && if [ -n "$PIP_INDEX_URL" ]; then \
         pip install --no-cache-dir -i "$PIP_INDEX_URL" -r /tmp/req_notorch.txt; \
       else \
         pip install --no-cache-dir -r /tmp/req_notorch.txt; \
       fi

COPY worker/ ./
ENV CV_AUTO_TRAINER_WORKER_HOST=0.0.0.0 \
    CV_AUTO_TRAINER_WORKER_PORT=7860 \
    CV_AUTO_TRAINER_MODELS_DIR=/app/models \
    CV_AUTO_TRAINER_UPLOAD_ROOT=/app/backend/uploads

EXPOSE 7860

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:7860/gpu-info >/dev/null || exit 1

CMD ["python", "-X", "utf8", "main.py"]
