"""阶段 1：只用 Whisper 把所有数据集的转写算完（独立进程，避免与 Toucan 同时占内存）。

输出到 config 的 `modules.asr.results_path/<dataset_name>/{text,utt2spk}`，
之后阶段 2 的 pipeline 会直接读这些文本（`force_compute_recognition: false`）。

用法：
    /opt/e2e-a090-venv/bin/python tools/a090_precompute_asr.py --config anon/anon_ims_sttts_vpc.yaml
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = "/opt/e2e-repro"
REPO = os.path.join(ROOT, "third_party", "speaker-anonymization")
sys.path.insert(0, ROOT)
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import tools.a090_asr_shim as shim  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="anon/anon_ims_sttts_vpc.yaml")
    args = ap.parse_args()

    from anonymization.modules.text.speech_recognition import ASRDataset
    from utils import get_datasets, parse_yaml
    from utils.data_io import read_kaldi_format

    config = parse_yaml(Path("configs", args.config))
    datasets = get_datasets(config)
    asr_cfg = config["modules"]["asr"]
    out_root = asr_cfg["results_path"]

    asr = shim.OpenAIWhisperASR(model_path=asr_cfg["model_path"], device="cpu",
                                lang=config.get("lang"), utt_start_token=asr_cfg.get("utt_start_token", ""),
                                utt_end_token=asr_cfg.get("utt_end_token", ""))
    for name, path in datasets.items():
        utt2spk = read_kaldi_format(path / "utt2spk")
        wav_scp = read_kaldi_format(path / "wav.scp")
        ds = ASRDataset(utt2spk=utt2spk, wav_scp=wav_scp, already_recognized_utts=[],
                        utterance_list=None, n=None)
        out = Path(out_root) / name
        asr.recognize_speech_of_dataset(ds, out_dir=out, save_intermediate=True)
        print(f"[asr] {name}: {len(ds)} utts -> {out}", flush=True)
    print("ASR precompute done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
