"""FastAPI 后端接口测试（重点校验官方前端兼容协议 /api/process 与核心静态/查询路由）。"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException
from starlette.datastructures import FormData, Headers, URL, UploadFile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.backend import main as web_main  # noqa: E402
from src.core.io import Audio  # noqa: E402


def _run_coro(coro):
    """无 socket 轻量协程执行器（兼容受限沙箱环境，不依赖 Proactor/Selector socketpair）。"""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def _make_wav_bytes(sr: int = 16000, dur: float = 0.6) -> bytes:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = 0.15 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _DummyA009Adapter:
    sample_rate = 16000
    device = "cpu"
    noise = (None, None)
    fit_meta = {}

    class _Cfg:
        enkidu_align = "paper_plus"

    cfg = _Cfg()

    def fingerprint(self) -> str:
        return "dummy-a009-fp"

    def protect(self, audio: Audio, tag: str = "", **kw):
        pert = np.clip(audio.wav + 0.01 * np.sin(np.arange(len(audio.wav), dtype=np.float32)), -1.0, 1.0)
        return Audio(pert.astype(np.float32), audio.sr), {
            "align": self.cfg.enkidu_align,
            "noise_level": kw.get("noise_level", 0.4),
            "elapsed_s": 0.002,
            "rtc": 0.0033,
        }


class _FakeRequest:
    def __init__(self, form_items: list[tuple[str, object]], base_url: str = "http://testserver/", headers: dict | None = None):
        self._form = FormData(form_items)
        self.base_url = URL(base_url)
        self.headers = Headers(headers or {})

    async def form(self):
        return self._form


@pytest.fixture()
def patched_backend(monkeypatch, tmp_path):
    dummy = _DummyA009Adapter()
    monkeypatch.setattr(web_main, "WORK", str(tmp_path))
    monkeypatch.setattr(web_main, "_ensure_adapter_loaded", lambda slug: dummy)
    monkeypatch.setattr(web_main, "_a009_ready", lambda ad, align="paper": True)
    monkeypatch.setattr(web_main, "_ecapa_sim", lambda a, b: 0.1825)

    async def _direct_pool(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(web_main, "run_in_threadpool", _direct_pool)
    monkeypatch.setitem(web_main.STATE["ready"], "a009", True)
    monkeypatch.setitem(web_main.STATE["adapters"], "a009", dummy)
    monkeypatch.setitem(web_main.STATE, "env", {"git_sha": "testsha"})
    return tmp_path


def test_routes_registered_and_metadata(patched_backend):
    paths = {getattr(r, "path", None) for r in web_main.app.routes}
    assert "/api/process" in paths
    assert "/process" in paths
    assert "/api/protect" in paths
    assert "/health" in paths

    h = web_main.health()
    assert h["status"] == "ok"
    assert len(h["models"]) == 4

    slugs = {m["slug"] for m in web_main.models()}
    assert {"a009_plus", "a009", "a001", "a090"} <= slugs

    assert any(x["kind"] == "sg_denoise" for x in web_main.attacks())

    summary = web_main.results_summary()
    assert summary["a001"]["slug"] == "a001"
    assert summary["a009"]["slug"] == "a009"
    assert summary["a090"]["slug"] == "a090"


def test_official_process_protocol_enkidu_plus_with_attack(patched_backend):
    wav_bytes = _make_wav_bytes()
    upload = UploadFile(file=io.BytesIO(wav_bytes), filename="demo.wav")
    req = _FakeRequest(
        [
            ("method_id", "enkidu-plus"),
            ("parameters", json.dumps({"noise_level": 0.4, "attack": "sg_denoise"})),
            ("file", upload),
        ],
        base_url="http://127.0.0.1:8000/",
        headers={"x-forwarded-proto": "https", "x-forwarded-host": "demo.example.com"},
    )
    resp = _run_coro(web_main.official_process(req))
    assert resp.status_code == 200
    j = json.loads(resp.body.decode("utf-8"))

    assert j["status"] == "ok"
    assert j["method_id"] == "enkidu-plus"
    assert j["slug"] == "a009_plus"
    assert "ECAPA" in j["message"]
    assert j["metrics"]["asv_rejected"] is True
    assert j["attack"]["kind"] == "sg_denoise"

    kinds = [a["kind"] for a in j["artifacts"]]
    assert kinds == ["audio", "audio", "audio", "json"]
    for art in j["artifacts"]:
        assert art["label"]
        assert art["filename"]
        assert art["url"].startswith("https://demo.example.com/files/")
        # 验证落盘文件真实存在且非空
        disk_file = patched_backend / art["filename"]
        assert disk_file.exists() and disk_file.stat().st_size > 0


def test_official_process_aliases_and_error_handling(patched_backend):
    wav_bytes = _make_wav_bytes()

    # 1) 兼容 audio 字段名 + cs-guard-anon 别名映射
    slug, defaults = web_main._resolve_method_id("cs-guard-anon")
    assert slug == "a090" and defaults["cs_enhance"] is True

    req_ok = _FakeRequest(
        [
            ("method_id", "a009"),
            ("parameters", "{}"),
            ("audio", UploadFile(file=io.BytesIO(wav_bytes), filename="sample.wav")),
        ]
    )
    resp = _run_coro(web_main.official_process(req_ok))
    assert resp.status_code == 200
    assert json.loads(resp.body.decode("utf-8"))["slug"] == "a009"

    # 2) 非法 JSON parameters -> 400
    with pytest.raises(HTTPException) as ei:
        _run_coro(
            web_main.official_process(
                _FakeRequest(
                    [
                        ("method_id", "a009"),
                        ("parameters", "{not-json"),
                        ("file", UploadFile(file=io.BytesIO(wav_bytes), filename="sample.wav")),
                    ]
                )
            )
        )
    assert ei.value.status_code == 400

    # 3) 缺少文件 -> 400
    with pytest.raises(HTTPException) as ei:
        _run_coro(web_main.official_process(_FakeRequest([("method_id", "a009"), ("parameters", "{}")])))
    assert ei.value.status_code == 400

    # 4) 未知 method_id -> 400
    with pytest.raises(HTTPException) as ei:
        _run_coro(
            web_main.official_process(
                _FakeRequest(
                    [
                        ("method_id", "nonexistent_algo"),
                        ("file", UploadFile(file=io.BytesIO(wav_bytes), filename="sample.wav")),
                    ]
                )
            )
        )
    assert ei.value.status_code == 400
