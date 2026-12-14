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
        pt = Path(model_path) if model_path else DEFAULT_PT
        if not pt.is_absolute():
            # 配置里的路径是相对 CWD 的（repo 根或它的父目录），按几种可能依次找
            cands = [pt, ROOT / pt, ROOT.parent / pt, DEFAULT_PT.parent]
            pt = next((c for c in cands if c.exists()), pt)
        if pt.is_dir():
            preferred = pt / "large-v3.pt"
            if preferred.exists():
                pt = preferred
            else:
                cand = sorted(pt.glob("*.pt"))
                pt = cand[0] if cand else DEFAULT_PT
        if not pt.exists():
            raise FileNotFoundError(f"whisper 权重不存在：{pt}")
        # 15 GB 内存下，whisper-large-v3 + Toucan 同时常驻会 OOM：
        # 延迟加载，并在每次数据集转写结束后释放（A090_KEEP_ASR=1 可关闭）
        self._pt = pt
        self.model = None
        self.keep_asr = os.environ.get("A090_KEEP_ASR", "0") == "1"
        self.model_path = pt
        self.device = device
        self.utt_start_token = utt_start_token
        self.utt_end_token = utt_end_token
        self.lang = _iso(lang)
        self.cs_languages = [_iso(x) for x in languages] if languages else None
        self.fallback_lang = _iso(fallback_lang) or "en"
        self.output = "text"
        self.suppress_tokens = []

    def _ensure_model(self):
        if self.model is None:
            import whisper

            self.model = whisper.load_model(str(self._pt),
                                            device="cpu" if "cpu" in str(self.device) else str(self.device))
        return self.model

    def _release_model(self):
        if self.keep_asr:
            return
        import gc

        self.model = None
        gc.collect()

    # ---- 单条
    def _one(self, audio):
        import numpy as np

        model = self._ensure_model()
        if isinstance(audio, (str, Path)):
            r = model.transcribe(str(audio), language=self.lang, task="transcribe")
        elif isinstance(audio, dict) and "array" in audio:
            r = model.transcribe(np.asarray(audio["array"], dtype=np.float32),
                                 language=self.lang, task="transcribe")
        else:
            import soundfile as sf

            wav, _sr = sf.read(audio, dtype="float32")
            r = model.transcribe(np.asarray(wav, dtype=np.float32), language=self.lang, task="transcribe")
        return r["text"].strip(), r.get("language", self.lang or "en")

    def recognize_speech_of_audio(self, audio_file):
        text, _lang = self._one(audio_file)
        return f"{self.utt_start_token}{text}{self.utt_end_token}"

    # ---- 数据集（尽量 duck-typing：支持 list / Dataset 迭代出 (utt, spk, audio)）
    def recognize_speech_of_dataset(self, audio_dataset, out_dir, save_intermediate=True, job_id=None):
        from anonymization.modules.text.text import Text

        texts = Text(is_phones=False)
        # 仓库的 ASRDataset 暴露 .utterances = [(utt, spk, wav_path), ...]
        if hasattr(audio_dataset, "utterances"):
            items = [(u, s, p) for (u, s, p) in audio_dataset.utterances]
        else:
            items = []
            for it in audio_dataset:
                if isinstance(it, dict):
                    items.append((it.get("utt"), it.get("spk"), it.get("raw")))
                else:
                    items.append(tuple(it))
        rows = []
        for utt, spk, payload in items:
            text, _ = self._one(payload)
            rows.append((str(utt), str(spk), f"{self.utt_start_token}{text.strip()}{self.utt_end_token}"))

        # 直接写 kaldi 格式，避免依赖 Text 类的内部顺序（之前出现过 text/utt2spk 键错位）
        from pathlib import Path as _P

        out = _P(out_dir) if out_dir is not None else None
        if save_intermediate and out is not None:
            out.mkdir(parents=True, exist_ok=True)
            suffix = f"_{job_id}" if job_id is not None else ""
            with open(out / f"text{suffix}", "w", encoding="utf-8") as f:
                for utt, _spk, sent in rows:
                    f.write(f"{utt} {sent}\n")
            with open(out / f"utt2spk{suffix}", "w", encoding="utf-8") as f:
                for utt, spk, _sent in rows:
                    f.write(f"{utt} {spk}\n")

        # 返回一个最小的 Text 兼容对象（pipeline 只用到 len/遍历/合并）
        from anonymization.modules.text.text import Text

        texts = Text(is_phones=False)
        texts.add_instances(sentences=[r[2] for r in rows], utterances=[r[0] for r in rows],
                            speakers=[r[1] for r in rows])
        self._release_model()
        return texts


def install() -> None:
    """把仓库里的 WhisperASR 换成上面的本地实现（幂等）。"""
    import anonymization.modules.text.recognition.whisper as wmod
    import anonymization.modules.text.speech_recognition as smod

    wmod.WhisperASR = OpenAIWhisperASR
    smod.WhisperASR = OpenAIWhisperASR
    print("[a090] WhisperASR -> local openai-whisper (.pt)")
