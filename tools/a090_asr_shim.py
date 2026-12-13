"""a090 的 ASR 替代实现：用**本地 openai-whisper** 的 `large-v3.pt` 顶替 HF transformers 版。

为什么需要：
    仓库的 `WhisperASR` 通过 `AutoModelForSpeechSeq2Seq.from_pretrained('openai/whisper-large-v3')`
    在线/缓存加载，需要额外 3 GB 的 HF 权重；而服务器上已经有 openai 格式的
    `checkpoints/whisper/large-v3.pt`（3.09 GB，a009 在用）。

做法：
    不改上游代码，提供同名同 API 的类，并用 `install()` 把
    `anonymization.modules.text.recognition.whisper.WhisperASR` 与
    `...text.speech_recognition.WhisperASR` 一起替换。

用法：
    import tools.a090_asr_shim as shim
    shim.install()          # 之后 pipeline 里的 whisper 就是本地 .pt
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PT = ROOT / "checkpoints" / "whisper" / "large-v3.pt"

# 仓库内部用 "english"/"mandarin" 这类全名，whisper 用 ISO-639-1
_NAME_TO_ISO = {
    "english": "en", "mandarin": "zh", "chinese": "zh", "spanish": "es",
    "french": "fr", "german": "de", "portuguese": "pt",
}


def _iso(x):
    if x is None:
        return None
    return _NAME_TO_ISO.get(str(x).lower(), str(x).lower()[:2])


class OpenAIWhisperASR:
    """与仓库 WhisperASR 同签名的本地实现（只依赖 openai-whisper）。"""

    def __init__(self, model_path=None, device="cpu", utt_start_token="", utt_end_token="",
                 lang=None, batch_size=16, languages=None, fallback_lang=None, **kwargs):
        import whisper

        pt = Path(model_path) if model_path else DEFAULT_PT
        if pt.is_dir():
            cand = sorted(pt.glob("*.pt"))
            pt = cand[0] if cand else DEFAULT_PT
        if not pt.exists():
            raise FileNotFoundError(f"whisper 权重不存在：{pt}")
        self.model = whisper.load_model(str(pt), device="cpu" if "cpu" in str(device) else str(device))
        self.model_path = pt
        self.device = device
        self.utt_start_token = utt_start_token
        self.utt_end_token = utt_end_token
        self.lang = _iso(lang)
        self.cs_languages = [_iso(x) for x in languages] if languages else None
        self.fallback_lang = _iso(fallback_lang) or "en"
        self.output = "text"
        self.suppress_tokens = []

    # ---- 单条
    def _one(self, audio):
        import numpy as np

        if isinstance(audio, (str, Path)):
            r = self.model.transcribe(str(audio), language=self.lang, task="transcribe")
        elif isinstance(audio, dict) and "array" in audio:
            r = self.model.transcribe(np.asarray(audio["array"], dtype=np.float32),
                                      language=self.lang, task="transcribe")
        else:
            import soundfile as sf

            wav, _sr = sf.read(audio, dtype="float32")
            r = self.model.transcribe(np.asarray(wav, dtype=np.float32), language=self.lang, task="transcribe")
        return r["text"].strip(), r.get("language", self.lang or "en")

    def recognize_speech_of_audio(self, audio_file):
        text, _lang = self._one(audio_file)
        return f"{self.utt_start_token}{text}{self.utt_end_token}"

    # ---- 数据集（尽量 duck-typing：支持 list / Dataset 迭代出 (utt, spk, audio)）
    def recognize_speech_of_dataset(self, audio_dataset, out_dir, save_intermediate=True, job_id=None):
        from anonymization.modules.text.text import Text

        texts = Text(is_phones=False)
        items = audio_dataset.items() if hasattr(audio_dataset, "items") else audio_dataset
        for it in items:
            if isinstance(it, dict):
                utt = it.get("utt") or it.get("utterance")
                spk = it.get("spk") or it.get("speaker")
                audio = it.get("audio") or it.get("wav") or it.get("path")
            else:
                utt, audio, spk = (list(it) + [None, None, None])[:3]
            text, _ = self._one(audio)
            texts.add_instance(sentence=f"{self.utt_start_token}{text}{self.utt_end_token}",
                               utterance=str(utt), speaker=str(spk))
        if save_intermediate and out_dir is not None:
            texts.save_text(out_dir=out_dir, add_suffix=f"_{job_id}" if job_id is not None else None)
        return texts


def install() -> None:
    """把仓库里的 WhisperASR 换成上面的本地实现（幂等）。"""
    import anonymization.modules.text.recognition.whisper as wmod
    import anonymization.modules.text.speech_recognition as smod

    wmod.WhisperASR = OpenAIWhisperASR
    smod.WhisperASR = OpenAIWhisperASR
    print("[a090] WhisperASR -> local openai-whisper (.pt)")
