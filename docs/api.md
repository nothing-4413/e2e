# 接口文档（`app/backend/main.py` · v2.0）

> 统一覆盖三篇语音隐私保护论文（`a001` E2E-VGuard、`a009` Enkidu、`a090` CS Voice Anonymization）与两项 L4 加分改进（`a009_plus` Enkidu-Plus、`CS-Guard-Anon`），同时内置 **课程官方前端平台（`lym-lab/algorithm_research_frontend`）兼容协议接口** `/api/process`。
>
> 启动命令：
> ```bash
> python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
> ```

## 一、全量路由总表

| 方法 | 路径 | 用途 | 核心入参 | 核心出参 |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | 服务与四模型健康探针 | — | `{status, device, ecapa_ready, ecapa_threshold, models:[{slug,fingerprint,ready,state,error}], git_sha, uptime_s}` |
| `GET` | `/api/models` | 获取可用算法清单与元信息 | — | `[{slug, name, paper, paradigm, latency_hint, sample_rate, ready, state, device, ...}]` |
| `GET` | `/api/attacks` | 获取 19 种信道失真与降噪算子 | — | `[{kind, desc}]`（含 `mp3/aac/opus_{8,16,24,32,64}/resample_8k/lpf_6k4/sg_denoise` 等） |
| `GET` | `/api/presets` | 获取内置一键试听样音 | — | `[{id, title, lang, desc, rel, url}]` |
| `GET` | `/api/results/summary` | 获取冻结基线与加分项汇总 JSON | — | `{a001, a009, a090, efficiency, bonus_matrix, bonus_enkidu_plus, bonus_cs_guard, ...}` |
| `POST` | **`/api/process`**<br>（别名 `/process`） | **官方前端平台统一兼容协议接口** | `multipart/form-data`：`method_id`、`parameters`（JSON 字符串）、`file`（或 `audio`） | `{status, id, method_id, slug, message, metrics, artifacts:[{kind, label, filename, url, mime_type}]}` |
| `POST` | `/api/protect` | 自建工作台单模型保护接口 | `form`: `file`, `slug`, `timbre_mode`, `epochs`, `chunk`, `noise_level`, `cs_enhance`, `run_asr` | `{id, slug, align, original_url, protected_url, metrics, elapsed_ms, rtf, rtc, transcript?}` |
| `POST` | `/api/compare_enkidu` | Enkidu M0 vs Enkidu-Plus M3 同音五信道实时对照 | `form`: `file`, `noise_level` | `{id, original_url, m0, m3, channels:[{channel, m0_secs, m0_rejected, m3_secs, m3_rejected}]}` |
| `POST` | `/api/attack` | 单信道失真 / 降噪压测 | `form`: `file`, `kind`, `orig_id?` | `{url, kind, duration_s, sample_rate, secs_before?, secs_after?, delta_secs?, asv_rejected?}` |
| `POST` | `/api/attack/batch` | 一键多信道批量压测 | `form`: `orig_id`, `protected_file`, `kinds` | `{rows:[{kind, url, secs, asv_rejected}], ecapa_threshold}` |
| `POST` | `/api/transcribe` | 单文件 ASR 转写 | `form`: `file`, `engine`, `slug` | `{engine, slug, text}` |
| `POST` | `/api/metrics` | 对比两段音频客观指标 | `form`: `clean`, `watermarked`, `slug` | `{snr_db, pesq, stoi, secs_before_after, asv_rejected, wer?}` |

---

## 二、官方前端平台兼容协议（`POST /api/process`）

为无缝对接 `lym-lab/algorithm_research_frontend`（含跨域调用华为云 ECS 后端），`/api/process`（及别名 `/process`）支持：

1. **`method_id` 映射**：
   - `a001` / `e2e-vguard` → `a001`（E2E-VGuard，24 kHz）
   - `a009` / `enkidu` → `a009`（Enkidu 原版，16 kHz）
   - `a009_plus` / `enkidu-plus` → `a009_plus`（Enkidu-Plus L4 主线，16 kHz）
   - `a090` / `ganmulti` → `a090`（GANmulti 混说匿名化，16 kHz）
   - `cs-guard-anon` / `a090_cs_guard` → `a090` 并默认开启 `cs_enhance=true`（CS-Guard-Anon L4 辅线）
2. **`parameters` JSON 字符串**（可选，默认 `{}`）：
   - `a001`：`{"timbre_mode": "untargeted", "epochs": 50, "chunk": -1, "run_asr": false}`
   - `a009` / `a009_plus`：`{"noise_level": 0.4, "attack": "opus_16"}`（传入非 `none` 的 `attack` 时自动附加信道压测后音频产物与 ECAPA 存活判定）
   - `a090`：`{"cs_enhance": true, "run_asr": false}`
3. **返回体与跨域 URL**：
   - 响应严格包含 `message` 与 `artifacts: [{kind, label, filename, url, mime_type}]`，其中 `url` 自动依据请求 `Host` 与 `X-Forwarded-Proto` 生成可直接播放/下载的绝对链接。

### 调用示例

```bash
# 1. 健康检查
curl -s http://127.0.0.1:8000/health | python -m json.tool

# 2. 官方前端协议调用 Enkidu-Plus 并附带微信 Opus 16kbps 压测
curl -s -X POST http://127.0.0.1:8000/api/process \
  -F "method_id=enkidu-plus" \
  -F 'parameters={"noise_level": 0.4, "attack": "opus_16"}' \
  -F "file=@results/demo_samples/a009/sample1_en_spk4446/01_original.wav" \
  | python -m json.tool

# 3. 官方前端协议调用 CS-Guard-Anon 中英混说匿名化
curl -s -X POST http://127.0.0.1:8000/api/process \
  -F "method_id=cs-guard-anon" \
  -F 'parameters={"cs_enhance": true}' \
  -F "file=@results/demo_samples/a090/csdialogue_cs_ZH-CN_U0017_S0_109_orig.wav" \
  | python -m json.tool
```

---

## 三、静态挂载目录

- `/static/*` → `app/frontend/`（VoiceShield Studio 前端静态资源）
- `/files/*` → `results/web/`（上传原始件、受保护件、攻击测试件与 `_report.json`）
- `/results-bonus/*` → `results/bonus/`（加分项图表与 L1 失效案例音频）
- `/demo-samples/*` → `results/demo_samples/`（三篇标准化试听样例包）
