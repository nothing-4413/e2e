"""FastAPI 后端：把 a001 / a009 适配器暴露成前端可用的接口（agent.md §4.3 的裁剪版）。

启动：python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.core import attacks as atk  # noqa: E402
from src.core.config import CONFIG  # noqa: E402
from src.core.io import Audio, load_audio, read_manifest, resample, save_audio  # noqa: E402
from src.core.metrics import pesq_score, snr_db, stoi_score  # noqa: E402
from src.core.metrics import wer as wer_score  # noqa: E402
from src.core.runner import env_fingerprint  # noqa: E402
from src.plugins.a001.adapter import A001Adapter  # noqa: E402
from src.plugins.a009.adapter import A009Adapter  # noqa: E402
from src.plugins.a090.adapter import A090Adapter  # noqa: E402

WORK = os.path.join(ROOT, "results", "web")
os.makedirs(WORK, exist_ok=True)

# 模型注册表：新增一篇只要在这里加一行（前端下拉框自动出现）
ADAPTERS = {"a001": A001Adapter, "a009": A009Adapter, "a090": A090Adapter}

STATE: dict = {"adapters": {}, "ready": {}, "errors": {}, "fingerprints": {}, "t0": time.time()}
MODEL_LOCK = threading.Lock()  # 适配器有全局状态（os.chdir / lr / device），进程内串行
MAX_UPLOAD_MB = 25


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """单例加载（agent.md 硬规则：禁止每请求重载）。a009 额外加载已缓存的 UFP。"""
    for slug, cls in ADAPTERS.items():
        try:
            ad = cls(CONFIG)
            ad.load()
            if slug == "a009":
                ad.load_ufp()  # 有缓存就直接可用，没有则等第一次请求时 fit
                if ad.noise is not None:
                    ad.warmup()  # 排除首次 CUDA 调用 143 ms 的开销
            STATE["adapters"][slug] = ad
            STATE["ready"][slug] = True
        except Exception as e:  # noqa: BLE001
            STATE["ready"][slug] = False
            STATE["errors"][slug] = f"{type(e).__name__}: {e}"
            print(f"[warn] {slug} load failed: {STATE['errors'][slug]}")
    yield


app = FastAPI(title="E2E-VGuard 复现 Demo", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "app", "frontend")), name="static")
app.mount("/files", StaticFiles(directory=WORK), name="files")


def _save_upload(f: UploadFile) -> tuple[str, Audio]:
    """原样保存上传文件，返回**原始采样率**的音频（各插件自己决定重采样到多少）。"""
    uid = uuid.uuid4().hex[:10]
    ext = os.path.splitext(f.filename or "in.wav")[1].lower() or ".wav"
    if ext not in {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".amr"}:
        raise HTTPException(400, f"不支持的扩展名: {ext}")
    path = os.path.join(WORK, f"{uid}{ext}")
    data = f.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"文件超过 {MAX_UPLOAD_MB} MB")
    with open(path, "wb") as out:
        out.write(data)
    try:
        audio = load_audio(path, sr=None)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"无法解码音频: {type(e).__name__}: {e}") from e
    return uid, audio


def _metrics(clean: Audio, other: Audio, slug: str = "a001", adapter=None,
             ref_text: str | None = None, hyp_text: str | None = None) -> dict:
    """SNR 在原生采样率；PESQ/STOI 统一 16 kHz（P.862 只支持 8/16 k）。

    a090 是**整段重合成**（波形与原音不对齐），SNR/PESQ/STOI 这些"波形相似度"
    指标没有意义 ⇒ 按 slug 分支，只报 ECAPA 余弦（隐私代理）与 WER（效用）。
    """
    def _f(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return None if not np.isfinite(f) else round(f, 4)

    if slug == "a090":
        sim = None
        if adapter is not None:
            try:
                sim = adapter.similarity(clean, other)
            except Exception as e:  # noqa: BLE001
                print(f"[metrics] a090 similarity failed: {type(e).__name__}: {e}")
        w = wer_score(ref_text, hyp_text) if (ref_text and hyp_text) else None
        return {
            "snr_db": None,
            "pesq": None,
            "stoi": None,
            "secs_before_after": _f(sim),
            "wer": _f(w),
            "note": "a090 重合成：波形不对齐，SNR/PESQ/STOI 无定义；只报 ECAPA 余弦与 WER",
        }

    c16, o16 = resample(clean, 16000), resample(other, 16000)
    return {
        "snr_db": _f(snr_db(clean.wav, other.wav)),
        "pesq": _f(pesq_score(c16.wav, o16.wav, sr=16000, mode=CONFIG.pesq_mode)),
        "stoi": _f(stoi_score(c16.wav, o16.wav, sr=16000)),
    }


@app.get("/health")
def health():
    models, device = [], None
    for slug, ad in STATE["adapters"].items():
        models.append({"slug": slug, "fingerprint": _fingerprint(slug, ad),
                       "ready": STATE["ready"].get(slug, False)})
        device = device or getattr(ad, "device", None)
    env = env_fingerprint(ROOT)
    ok = any(STATE["ready"].values())
    return {
        "status": "ok" if ok else "degraded",
        "device": device,
        "models": models,
        "git_sha": env.get("git_sha"),
        "error": STATE["errors"] or None,
        "uptime_s": round(time.time() - STATE["t0"], 1),
    }


def _adapter(slug: str = "a001"):
    ad = STATE["adapters"].get(slug)
    if ad is None:
        raise HTTPException(404, f"unknown model: {slug}; 可选 {list(STATE['adapters'])}")
    return ad


def _fingerprint(slug: str, ad) -> str | None:
    """指纹要 hash 1.3 GB 权重（a001 实测 1.54 s/次），进程内缓存一次即可。"""
    if slug not in STATE["fingerprints"]:
        try:
            STATE["fingerprints"][slug] = ad.fingerprint()
        except Exception as e:  # noqa: BLE001
            STATE["errors"][f"{slug}:fingerprint"] = str(e)
            STATE["fingerprints"][slug] = None
    return STATE["fingerprints"][slug]


def _a009_ready(ad) -> bool:
    """a009 需要先有 UFP：优先读缓存，否则用 manifest 前 N 条现训一次（约 3-4 min）。"""
    if getattr(ad, "noise", None) is not None:
        return True
    if ad.load_ufp():
        return True
    try:
        rows = read_manifest(os.path.join(ROOT, "data", "manifests", "libritts_subset.jsonl"))
        audios = [load_audio(os.path.join(ROOT, r["path"]), sr=16000)
                  for r in rows[: CONFIG.enkidu_train_samples]]
        ad.fit(audios, tag="web_first_fit")
        return True
    except Exception as e:  # noqa: BLE001
        STATE["errors"]["a009"] = f"fit failed: {e}"
        return False


@app.get("/api/models")
def models():
    out = []
    for slug, ad in STATE["adapters"].items():
        item = {
            "slug": slug,
            "title": ad.title,
            "supports": sorted(ad.supports),
            "sample_rate": ad.sample_rate,
            "fingerprint": _fingerprint(slug, ad),
            "device": getattr(ad, "device", None),
            "ready": STATE["ready"].get(slug, False),
        }
        if slug == "a001":
            item.update({"epochs": CONFIG.epochs, "epsilon": CONFIG.epsilon()})
        if slug == "a009":
            item.update({"noise_level": CONFIG.enkidu_noise_level,
                         "ufp_ready": getattr(ad, "noise", None) is not None})
        if slug == "a090":
            item.update({"num_sampled": getattr(ad, "num_sampled", None),
                         "sim_threshold": getattr(ad, "sim_threshold", None),
                         "whisper": getattr(ad, "whisper_model", None),
                         "note": "重合成型：波形不对齐，只报 ECAPA 余弦与 WER"})
        out.append(item)
    return out


@app.get("/api/attacks")
def attacks():
    return atk.list_attacks()


@app.post("/api/protect")
async def protect(
    file: UploadFile = File(...),
    slug: str = Form("a001"),
    timbre_mode: str = Form("untargeted"),
    epochs: int = Form(0),
    chunk: float = Form(-1.0),
    noise_level: float = Form(-1.0),
):
    a = _adapter(slug)
    if not STATE["ready"].get(slug):
        raise HTTPException(503, f"{slug} not ready: {STATE['errors'].get(slug)}")
    t0 = time.perf_counter()
    uid, native = _save_upload(file)
    audio = resample(native, a.sample_rate)  # 每个插件用自己的采样率（a001=24k, a009=16k）

    def _work():
        # 上游用相对路径读权重（os.chdir），且适配器有全局状态 → 进程内串行
        with MODEL_LOCK:
            if slug == "a009":
                if not _a009_ready(a):
                    raise HTTPException(503, "a009 的通用扰动还没训练好（首次需要 3-4 分钟）")
                kw = {} if noise_level < 0 else {"noise_level": noise_level}
                adv, meta = a.protect(audio, tag=f"web_{uid}", **kw)
            elif slug == "a090":
                # 重合成：Whisper 转写（在 protect 内部）→ GAN 伪声纹 → ToucanTTS
                adv, meta = a.protect(audio, tag=f"web_{uid}")
            else:
                if epochs and epochs > 0 and epochs != CONFIG.epochs:
                    CONFIG.epochs = epochs  # 仅供本次演示；正式评测走 tools/evaluate.py
                adv, meta = a.protect_long(
                    audio,
                    chunk_s=(None if chunk < 0 else chunk),
                    timbre_mode=timbre_mode,
                    tag=f"web_{uid}",
                )
            save_audio(os.path.join(WORK, f"{uid}_protected.wav"), adv)
            if slug == "a090":
                # 参考文本 = 输入音频的转写（protect 里已经算过，别重复跑 Whisper）；
                # 输出转写一次用于 WER。两次 Whisper 是 a090 的主要耗时。
                ref = (meta.get("text") or "").strip()
                hyp = a.transcribe(adv).strip()
                m = _metrics(audio, adv, slug=slug, adapter=a, ref_text=ref, hyp_text=hyp)
                m["elapsed_s"] = meta.get("elapsed_s")
                tr = {"before": ref, "after": hyp}
            else:
                m = _metrics(audio, adv)
                m["elapsed_s"] = meta.get("elapsed_s")
                tr = None
                try:
                    engine = "target" if slug == "a001" else "whisper"
                    tr = {"before": a.transcribe(audio, engine=engine).strip(),
                          "after": a.transcribe(adv, engine=engine).strip()}
                except Exception as e:  # noqa: BLE001
                    tr = {"error": f"{type(e).__name__}: {e}"}
            return adv, meta, m, tr

    # 同步重活丢线程池：否则 uvicorn 单 event loop 会被一个 7 分钟的 a001 请求钉死
    adv, meta, m, tr = await run_in_threadpool(_work)
    elapsed = time.perf_counter() - t0

    res = {
        "id": uid,
        "slug": slug,
        "fingerprint": _fingerprint(slug, a),
        "original_url": f"/files/{os.path.basename(_orig_path(uid))}",
        "protected_url": f"/files/{uid}_protected.wav",
        "metrics": m,
        "elapsed_ms": round(elapsed * 1000, 1),
        "rtf": round(meta.get("elapsed_s", 0) / max(audio.duration, 1e-6), 4),
        "duration_s": round(audio.duration, 2),
        "sample_rate": audio.sr,
        "timbre_mode": timbre_mode,
        "target_text": meta.get("target_text"),
        "rtc": meta.get("rtc"),
        "full_coverage": meta.get("full_coverage"),
    }
    if tr is not None:
        res["transcript"] = tr
    if slug == "a090":
        res["target_text"] = meta.get("text")  # 重合成用的就是输入转写
        res["metric_notes"] = {"a090": m.get("note")}
    elif m.get("pesq") is None:
        res["metric_notes"] = {"pesq": "本机缺 pesq C 扩展（PyPI 仅 sdist），PESQ 置空；见 repro D015"}
    return JSONResponse(res)


def _orig_path(uid: str) -> str:
    for ext in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
        p = os.path.join(WORK, f"{uid}{ext}")
        if os.path.exists(p):
            return p
    return os.path.join(WORK, f"{uid}.wav")


@app.post("/api/attack")
async def attack(file: UploadFile = File(...), kind: str = Form("mp3_128")):
    uid, audio = _save_upload(file)
    try:
        out = atk.apply_attack(audio, kind)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"{type(e).__name__}: {e}") from e
    path = os.path.join(WORK, f"{uid}_{kind}.wav")
    save_audio(path, out)
    return {"url": f"/files/{os.path.basename(path)}", "kind": kind,
            "duration_s": round(out.duration, 2), "sample_rate": out.sr}


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), engine: str = Form("target"), slug: str = Form("a001")):
    a = _adapter(slug)
    _, native = _save_upload(file)
    audio = resample(native, a.sample_rate)
    text = await run_in_threadpool(lambda: a.transcribe(audio, engine=engine))
    return {"engine": engine, "slug": slug, "text": text.strip()}


@app.post("/api/metrics")
async def metrics(clean: UploadFile = File(...), watermarked: UploadFile = File(...), slug: str = Form("a001")):
    a = _adapter(slug)
    _, a1 = _save_upload(clean)
    _, a2 = _save_upload(watermarked)
    a1, a2 = resample(a1, a.sample_rate), resample(a2, a.sample_rate)
    if slug == "a090":
        # 重合成型：只算 ECAPA 余弦 + WER（参考 = 原始音频转写）
        def _m090():
            ref = a.transcribe(a1).strip()
            hyp = a.transcribe(a2).strip()
            return _metrics(a1, a2, slug=slug, adapter=a, ref_text=ref, hyp_text=hyp)

        return await run_in_threadpool(_m090)
    return await run_in_threadpool(lambda: _metrics(a1, a2))


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "app", "frontend", "index.html"))
