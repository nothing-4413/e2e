"""校验权重齐全且 sha256 与 weights/manifest.json 一致。"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = [
    "checkpoints/VITS/pretrained_ljs.pth",
    "checkpoints/GSV/base_models/gsv-v2final-pretrained/s2G2333k.pth",
    "checkpoints/StyleTTS2/base_models/epochs_2nd_00020.pth",
    "checkpoints/StyleTTS2/base_models/config.yml",
    "checkpoints/CosyVoice/base_models/CosyVoice-300M/campplus.onnx",
    "checkpoints/wavlm/pytorch_model.bin",
    "checkpoints/wav2vec2-base-960h/pytorch_model.bin",
    "third_party/E2E-VGuard/tts_models/styletts2/Utils/ASR/epoch_00080.pth",
    "third_party/E2E-VGuard/tts_models/styletts2/Utils/JDC/bst.t7",
    "third_party/E2E-VGuard/tts_models/styletts2/Utils/PLBERT/step_1000000.t7",
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    manifest_path = os.path.join(ROOT, "weights", "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))

    bad = 0
    for rel in REQUIRED:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print(f"MISSING  {rel}")
            bad += 1
            continue
        size = os.path.getsize(p)
        rec = manifest.get(rel.replace("\\", "/"))
        if rec:
            digest = sha256(p)
            ok = digest == rec["sha256"]
            print(f"{'OK      ' if ok else 'SHA-BAD '} {rel} ({size/1e6:.1f} MB)")
            bad += 0 if ok else 1
        else:
            print(f"OK(?)   {rel} ({size/1e6:.1f} MB, 未登记 sha256)")
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} problem(s)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
