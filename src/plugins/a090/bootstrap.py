"""a090 运行时引导：让 IMS-Toucan 与 espeak-ng 在"没有系统级 espeak"的 Windows 上可用。

三个坑（2026-12-11 实测）：
1. 子模块 `IMSToucan` 是空的（`tasks.py` 用 `--no-recurse-submodules` clone），
   这里只做**可用性检查**，取代码见 `tools/fetch_toucan.py` 或 codeload zip。
2. `phonemizer` 需要 espeak-ng 的共享库；`pip install espeakng-loader` 自带
   `espeak-ng.dll` + `espeak-ng-data`，通过 `EspeakWrapper.set_library()` 指过去即可，
   不需要管理员安装。
3. Toucan 的 `ArticulatoryCombinedTextFrontend` 只认 ISO-3 语言码（`eng` 不是 `en`）；
   传 `en` 会落到 Transphone 分支并尝试联网下载模型，然后 SSL 失败。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Toucan 前端只认这些语言码；论文的混说正是靠逐词切语言再逐 phone 选 embedding
ISO3 = {"en": "eng", "zh": "cmn", "es": "spa", "de": "deu", "fr": "fra"}


def toucan_dir() -> Path:
    root = Path(__file__).resolve().parents[3]
    return root / "third_party" / "speaker-anonymization" / "anonymization" / "modules" / "tts" / "IMSToucan"


def setup() -> Path:
    """把 Toucan 加进 sys.path 并绑定 espeak-ng；返回 Toucan 根目录。"""
    tdir = toucan_dir()
    if not (tdir / "Preprocessing" / "TextFrontend.py").exists():
        raise RuntimeError(
            f"IMS-Toucan 代码缺失：{tdir}\n"
            "先跑 `python tools/fetch_toucan.py`（或按 .gitmodules 的 commit 拉 zip）"
        )
    if str(tdir) not in sys.path:
        sys.path.insert(0, str(tdir))

    try:
        import espeakng_loader

        os.environ.setdefault("ESPEAK_DATA_PATH", str(espeakng_loader.get_data_path()))
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(str(espeakng_loader.get_library_path()))
    except ImportError:
        # 系统里已经装了 espeak-ng 时走它自己的查找逻辑
        pass
    return tdir


def iso3(lang: str) -> str:
    """en -> eng。Toucan 用 ISO-3 查 phonemizer 表，传 ISO-2 会静默走 Transphone。"""
    return ISO3.get(lang.lower(), lang.lower())
