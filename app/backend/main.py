"""FastAPI 后端：把 a001 适配器暴露成前端可用的 6 个接口（agent.md §4.3 的裁剪版）。

启动：python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import io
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
from src.core.io import Audio, load_audio, save_audio  # noqa: E402
from src.core.metrics import pesq_score, snr_db, stoi_score  # noqa: E402
from src.core.runner import env_fingerprint  # noqa: E402
from src.plugins.a001.adapter import A001Adapter  # noqa: E402

WORK = os.path.join(ROOT, "results", "web")
os.makedirs(WORK, exist_ok=True)

STATE: dict = {"adapter": None, "ready": False, "error": None, "t0": time.time()}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    adapter = A001Adapter(CONFIG)
    STATE["adapter"] = adapter
    try:
        adapter.load()  # 单例加载，禁止每请求重载（agent.md 硬规则）
        STATE["ready"] = True
    except Exception as e:  # noqa: BLE001
        STATE["error"] = f"{type(e).__name__}: {e}"
        print(f"[warn] model load failed: {STATE['error']}")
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
    uid = uuid.uuid4().hex[:10]
    ext = os.path.splitext(f.filename or "in.wav")[1] or ".wav"
    path = os.path.join(WORK, f"{uid}{ext}")
    with open(path, "wb") as out:
        out.write(f.file.read())
    audio = load_audio(path, sr=CONFIG.out_sr)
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
    a = STATE["adapter"]
    fp = None
    try:
        fp = a.fingerprint() if a else None
    except Exception:  # noqa: BLE001
        pass
    env = env_fingerprint(ROOT)
    return {
        "status": "ok" if STATE["ready"] else "degraded",
        "device": getattr(a, "device", None),
        "models": [{"slug": "a001", "fingerprint": fp}],
        "git_sha": env.get("git_sha"),
        "error": STATE["error"],
        "uptime_s": round(time.time() - STATE["t0"], 1),
    }


@app.get("/api/models")
def models():
    a = _adapter()
    return [{
        "slug": a.slug,
        "title": a.title,
        "supports": sorted(a.supports),
        "sample_rate": a.sample_rate,
        "fingerprint": a.fingerprint(),
        "device": a.device,
        "epochs": CONFIG.epochs,
        "epsilon": CONFIG.epsilon(),
    }]


@app.get("/api/attacks")
def attacks():
    return atk.list_attacks()


@app.post("/api/protect")
async def protect(
    file: UploadFile = File(...),
    timbre_mode: str = Form("untargeted"),
    epochs: int = Form(0),
    chunk: float = Form(-1.0),
):
    a = _adapter()
    if not STATE["ready"]:
        raise HTTPException(503, f"model not ready: {STATE['error']}")
    t0 = time.time()
    uid, audio = _save_upload(file)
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
        "original_url": f"/files/{os.path.basename(_orig_path(uid))}",
        "protected_url": f"/files/{uid}_protected.wav",
        "metrics": {**_metrics(audio, adv), "elapsed_s": round(time.time() - t0, 1),
                    "rtf": round(meta.get("elapsed_s", 0) / max(audio.duration, 1e-6), 2)},
        "duration_s": round(audio.duration, 2),
        "sample_rate": audio.sr,
        "timbre_mode": timbre_mode,
        "target_text": meta.get("target_text"),
    }
    try:
        res["transcript"] = {
            "before": a.transcribe(audio, engine="target").strip(),
            "after": a.transcribe(adv, engine="target").strip(),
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
async def transcribe(file: UploadFile = File(...), engine: str = Form("target")):
    a = _adapter()
    _, audio = _save_upload(file)
    return {"engine": engine, "text": a.transcribe(audio, engine=engine).strip()}


@app.post("/api/metrics")
async def metrics(clean: UploadFile = File(...), watermarked: UploadFile = File(...)):
    _, a1 = _save_upload(clean)
    _, a2 = _save_upload(watermarked)
    if a1.sr != a2.sr:
        raise HTTPException(400, f"采样率不一致: {a1.sr} vs {a2.sr}")
    return _metrics(a1, a2)


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "app", "frontend", "index.html"))
