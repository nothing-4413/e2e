# 部署（华为云 ECS + Docker）

> 状态：**未在华为云实测**（本节只有可执行脚本与命令，没有云端截图/公网 URL）。
> 课程"华为云部署 10 分"需要公网可访问 + `/health` 200 + 助教可独立操作，因此这里给出完整步骤与自检脚本，
> 但**必须由有账号的人执行一次并留下证据**（`curl` 输出、控制台截图、计费记录）。

## 0. 前置

| 项 | 要求 |
| --- | --- |
| 实例 | GPU 推理：`Pi2`（T4 16 GB）或 `g6`；纯演示可先用 `2C8G` CPU（慢 10×） |
| 镜像 | Ubuntu 22.04（自带 Docker 需另装，见下） |
| 磁盘 | 系统盘 50 GB 起（权重 ~2 GB + 镜像 ~8 GB + 结果） |
| 公网 | 弹性公网 IP（**按流量计费**，见交接文档 §6.3） |
| 安全组 | 入方向放通 `8000/tcp`（或 80 反代） |

## 1. 装 Docker 与 NVIDIA Container Toolkit

```bash
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-plugin
sudo systemctl enable --now docker
# GPU 直通（CPU 机型跳过）
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
```

## 2. 拉代码与权重

```bash
git clone https://github.com/nothing-4413/e2e.git && cd e2e
python3.10 -m pip install -r requirements/core.txt          # 或者走 Docker
python tools/download_weights.py                            # ~1.7 GB
# VITS 那份（Google Drive）需要代理或先在本地上传：
#   scp checkpoints/VITS/pretrained_ljs.pth root@<EIP>:/opt/e2e/checkpoints/VITS/
python tools/patch_styletts2_config.py
python tools/check_weights.py
```

## 3. 起服务

```bash
# 方式 A：Docker（推荐，权重挂载不进镜像）
docker compose -f docker/docker-compose.yml up -d --build

# 方式 B：裸机
python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
```

## 4. 自检（验收前每天跑一次）

```bash
curl -s http://<EIP>:8000/health | python -m json.tool
# 期望: {"status":"ok","device":"cuda","models":[{"slug":"a001","fingerprint":"..."}], ...}

# 端到端一次（用仓库自带样例）
curl -s -F "file=@third_party/E2E-VGuard/data/examples/libritts_5339_1.wav" \
     -F "timbre_mode=untargeted" -F "epochs=100" http://<EIP>:8000/api/protect | python -m json.tool
```

## 5. 成本控制

- 弹性公网 IP 选**按流量计费**，不要按带宽计费（关机仍计费）。
- GPU 机器**用完立即关机**；权重与结果放云硬盘或 OBS。
- 控制台设费用预警（300 / 500 元两档）。
- 演示周常驻 CPU 小机型即可（保护一次 5 s 音频约 1–3 分钟，答辩够用）。

## 6. 已知未做

- [ ] 公网 URL 与 `/health` 截图（需账号与 EIP）
- [ ] 模型权重上传网盘并在 README 声明直链 + sha256
- [ ] 云端 9 分钟演示录屏
