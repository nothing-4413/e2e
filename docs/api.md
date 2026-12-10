# 接口文档（app/backend/main.py）

> 与 `agent.md §4.3` 的对齐：本项目只有**一篇**保护类论文（a001），没有"检测/嵌入"两套语义，
> 所以 `/api/embed`→`/api/protect`、`/api/detect`→`/api/transcribe`（用转写变化体现"保护是否生效"）。
> 所有响应都带耗时；模型在 `lifespan` 里单例加载，禁止每请求重载。

| 方法 | 路径 | 入参 | 出参 |
| --- | --- | --- | --- |
| GET | `/health` | — | `{status, device, models:[{slug,fingerprint,ready}], git_sha, error, uptime_s}` |
| GET | `/api/models` | — | `[{slug,title,supports,sample_rate,fingerprint,device,ready,...}]`（a001 多 `epochs/epsilon`，a009 多 `noise_level/ufp_ready`） |
| GET | `/api/attacks` | — | `[{kind,desc}]`（14 种信道/攻击） |
| POST | `/api/protect` | form: **`slug`**, `file`, `timbre_mode`(a001), `epochs`(a001), `chunk`(a001), `noise_level`(a009) | `{id, slug, original_url, protected_url, metrics{snr_db,pesq,stoi,elapsed_s,rtf}, rtc, duration_s, sample_rate, target_text, transcript{before,after}}` |
| POST | `/api/attack` | form: `file`, `kind` | `{url, kind, duration_s, sample_rate}` |
| POST | `/api/transcribe` | form: `file`, `engine`, `slug` | `{engine, slug, text}` |
| POST | `/api/metrics` | form: `clean`, `watermarked`, `slug` | `{snr_db,pesq,stoi}` |

**采样率**：每个插件自己决定——a001 = 24 kHz、a009 = 16 kHz；后端在入口处按 `adapter.sample_rate` 重采样，指标也在同一采样率上算。

## 示例

```bash
curl -s http://127.0.0.1:8000/health | python -m json.tool

curl -s -F "file=@sample.wav" -F "timbre_mode=untargeted" -F "epochs=100" \
     -F "chunk=-1" http://127.0.0.1:8000/api/protect | python -m json.tool

curl -s -F "file=@<protected_url 指向的文件>" -F "kind=mp3_64" \
     http://127.0.0.1:8000/api/attack | python -m json.tool
```

## 约定

- `chunk`：`-1` = 不切片（整段优化）；`8~12` = 长音频按秒切片（8 GB 显存必须）。
- `epochs`：`0` = 用 `src/core/config.py` 的默认 500；前端可降到 100 做快速演示。
- `pesq` 可能为 `null`：本机无 MSVC 时官方 `pesq` 包不可用（见 `papers/a001/repro.md` D015）。
- 静态文件：`/files/*` 指向 `results/web/`（上传件与受保护件），`/static/*` 指向前端。
