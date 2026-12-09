# 接口文档（app/backend/main.py）

> 与 `agent.md §4.3` 的对齐：本项目只有**一篇**保护类论文（a001），没有"检测/嵌入"两套语义，
> 所以 `/api/embed`→`/api/protect`、`/api/detect`→`/api/transcribe`（用转写变化体现"保护是否生效"）。
> 所有响应都带耗时；模型在 `lifespan` 里单例加载，禁止每请求重载。

| 方法 | 路径 | 入参 | 出参 |
| --- | --- | --- | --- |
| GET | `/health` | — | `{status, device, models:[{slug,fingerprint}], git_sha, error, uptime_s}` |
| GET | `/api/models` | — | `[{slug,title,supports,sample_rate,fingerprint,device,epochs,epsilon}]` |
| GET | `/api/attacks` | — | `[{kind,desc}]`（14 种信道/攻击） |
| POST | `/api/protect` | form: `file`, `timbre_mode`, `epochs`, `chunk` | `{id, original_url, protected_url, metrics{snr_db,pesq,stoi,elapsed_s,rtf}, duration_s, sample_rate, target_text, transcript{before,after}}` |
| POST | `/api/attack` | form: `file`, `kind` | `{url, kind, duration_s, sample_rate}` |
| POST | `/api/transcribe` | form: `file`, `engine=target\|whisper` | `{engine, text}` |
| POST | `/api/metrics` | form: `clean`, `watermarked` | `{snr_db,pesq,stoi}` |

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
