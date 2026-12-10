"""FastAPI 后端：把 a001 / a009 适配器暴露成前端可用的接口（agent.md §4.3 的裁剪版）。

启动：python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.core import attacks as atk  # noqa: E402
from src.core.config import CONFIG  # noqa: E402
from src.core.io import Audio, load_audio, read_manifest, resample, save_audio  # noqa: E402
from src.core.metrics import pesq_score, snr_db, stoi_score  # noqa: E402
from src.core.runner import env_fingerprint  # noqa: E402
from src.plugins.a001.adapter import A001Adapter  # noqa: E402
from src.plugins.a009.adapter import A009Adapter  # noqa: E402

WORK = os.path.join(ROOT, "results", "web")
os.makedirs(WORK, exist_ok=True)

# 模型注册表：新增一篇只要在这里加一行（前端下拉框自动出现）
ADAPTERS = {"a001": A001Adapter, "a009": A009Adapter}

STATE: dict = {"adapters": {}, "ready": {}, "errors": {}, "t0": time.time()}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """单例加载（agent.md 硬规则：禁止每请求重载）。a009 额外加载已缓存的 UFP。"""
    for slug, cls in ADAPTERS.items():
        try:
            ad = cls(CONFIG)
            ad.load()
            if slug == "a009":
                ad.load_ufp()  # 有缓存就直接可用，没有则等第一次请求时 fit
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


def _adapter() -> A001Adapter:
    a = STATE["adapter"]
    if a is None:
        raise HTTPException(503, "adapter not initialized")
    return a


def _save_upload(f: UploadFile) -> tuple[str, Audio]:
    """原样保存上传文件，返回**原始采样率**的音频（各插件自己决定重采样到多少）。"""
    uid = uuid.uuid4().hex[:10]
    ext = os.path.splitext(f.filename or "in.wav")[1] or ".wav"
    path = os.path.join(WORK, f"{uid}{ext}")
    with open(path, "wb") as out:
        out.write(f.file.read())
    audio = load_audio(path, sr=None)
    return uid, audio


def _metrics(clean: Audio, other: Audio) -> dict:
    def _f(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return None if not np.isfinite(f) else round(f, 4)

    return {
        "snr_db": _f(snr_db(clean.wav, other.wav)),
        "pesq": _f(pesq_score(clean.wav, other.wav, sr=clean.sr, mode=CONFIG.pesq_mode)),
        "stoi": _f(stoi_score(clean.wav, other.wav, sr=clean.sr)),
    }


@app.get("/health")
def health():
    models, device = [], None
    for slug, ad in STATE["adapters"].items():
        try:
            fp = ad.fingerprint()
        except Exception:  # noqa: BLE001
            fp = None
        models.append({"slug": slug, "fingerprint": fp, "ready": STATE["ready"].get(slug, False)})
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
            "fingerprint": ad.fingerprint(),
            "device": getattr(ad, "device", None),
            "ready": STATE["ready"].get(slug, False),
        }
        if slug == "a001":
            item.update({"epochs": CONFIG.epochs, "epsilon": CONFIG.epsilon()})
        if slug == "a009":
            item.update({"noise_level": CONFIG.enkidu_noise_level,
                         "ufp_ready": getattr(ad, "noise", None) is not None})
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
    t0 = time.time()
    uid, native = _save_upload(file)
    audio = resample(native, a.sample_rate)  # 每个插件用自己的采样率（a001=24k, a009=16k）
    if slug == "a009":
        if not _a009_ready(a):
            raise HTTPException(503, "a009 的通用扰动还没训练好（首次需要 3-4 分钟）")
        kw = {} if noise_level < 0 else {"noise_level": noise_level}
        adv, meta = a.protect(audio, tag=f"web_{uid}", **kw)
    else:
        if epochs and epochs > 0:
            CONFIG.epochs = epochs
        adv, meta = a.protect_long(
            audio,
            chunk_s=(None if chunk < 0 else chunk),
            timbre_mode=timbre_mode,
            tag=f"web_{uid}",
        )
    out_path = os.path.join(WORK, f"{uid}_protected.wav")
    save_audio(out_path, adv)

    res = {
        "id": uid,
        "slug": slug,
        "original_url": f"/files/{os.path.basename(_orig_path(uid))}",
        "protected_url": f"/files/{uid}_protected.wav",
        "metrics": {**_metrics(audio, adv), "elapsed_s": round(time.time() - t0, 2),
                    "rtf": round(meta.get("elapsed_s", 0) / max(audio.duration, 1e-6), 4)},
        "duration_s": round(audio.duration, 2),
        "sample_rate": audio.sr,
        "timbre_mode": timbre_mode,
        "target_text": meta.get("target_text"),
        "rtc": meta.get("rtc"),
    }
    try:
        engine = "target" if slug == "a001" else "whisper"
        res["transcript"] = {
            "before": a.transcribe(audio, engine=engine).strip(),
            "after": a.transcribe(adv, engine=engine).strip(),
        }
    except Exception as e:  # noqa: BLE001
        res["transcript_error"] = str(e)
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
    return {"engine": engine, "slug": slug, "text": a.transcribe(audio, engine=engine).strip()}


@app.post("/api/metrics")
async def metrics(clean: UploadFile = File(...), watermarked: UploadFile = File(...), slug: str = Form("a001")):
    a = _adapter(slug)
    _, a1 = _save_upload(clean)
    _, a2 = _save_upload(watermarked)
    a1, a2 = resample(a1, a.sample_rate), resample(a2, a.sample_rate)
    return _metrics(a1, a2)


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "app", "frontend", "index.html"))
