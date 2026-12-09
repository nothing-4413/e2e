# E2E-VGuard 复现服务镜像
# 权重不进镜像（agent.md §4.5）：启动时用挂载卷 /app/checkpoints 提供。
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3.10-dev python3-pip \
        ffmpeg libsndfile1 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python

WORKDIR /app
COPY requirements/ requirements/
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements/torch_cu121.txt --index-url https://download.pytorch.org/whl/cu121 \
    && python -m pip install -r requirements/core.txt

COPY . .

# third_party 不在仓库里：构建前先在宿主机执行 python tasks.py upstream
RUN test -d third_party/E2E-VGuard || (echo "缺少 third_party/E2E-VGuard，先跑 python tasks.py upstream" && exit 1)

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
