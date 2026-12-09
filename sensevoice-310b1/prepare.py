"""Prepare shared SenseVoice features and a production CPU reference."""

import json
import sys
import time
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import sherpa_onnx
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from segments import segments

OUT = BASE / "results/sensevoice_npu"
META = json.loads(Path("/root/models/sensevoice-ascend310b1/frontend.json").read_text())


def features(audio, rate):
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.samp_freq = rate
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = 0
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(rate, (audio * 32768).tolist())
    fbank.input_finished()
    frames = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
    indices = np.arange(0, len(frames), 6)[:, None] + np.arange(7)[None, :] - 3
    lfr = frames[np.clip(indices, 0, len(frames) - 1)].reshape(-1, 560)
    mean = np.fromstring(META["neg_mean"], sep=",", dtype=np.float32)
    scale = np.fromstring(META["inv_stddev"], sep=",", dtype=np.float32)
    return (lfr + mean) * scale


def main():
    start = time.perf_counter()
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model="/root/models/sensevoice/model.int8.onnx",
        tokens="/root/models/sensevoice/tokens.txt",
        num_threads=4,
        use_itn=True,
        language="auto",
        provider="cpu",
    )
    result = {"cpu_load_s": time.perf_counter() - start, "samples": []}
    for filename in ["results/smoke_04_5s.wav", "recording_04.wav", "recording_03.wav"]:
        audio, rate = sf.read(BASE / filename, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        assert rate == 16000, rate
        sample = {"audio": filename, "duration_s": len(audio) / rate, "segments": []}
        for i, (left, right, chunk) in enumerate(segments(audio, rate)):
            start = time.perf_counter()
            x = features(chunk, rate)
            frontend_s = time.perf_counter() - start
            assert len(x) <= 256
            padded = np.zeros((1, 256, 560), dtype=np.float32)
            padded[0, : len(x)] = x
            name = f"{Path(filename).stem}_{i}.npz"
            np.savez(
                OUT / name,
                x=padded,
                x_length=np.array([len(x)], np.int32),
                language=np.array([0], np.int32),
                text_norm=np.array([14], np.int32),
            )
            times = []
            texts = []
            for _ in range(2):
                start = time.perf_counter()
                stream = recognizer.create_stream()
                stream.accept_waveform(rate, chunk)
                recognizer.decode_stream(stream)
                times.append(time.perf_counter() - start)
                texts.append(stream.result.text)
            entry = {
                "features": name,
                "start_s": left / rate,
                "end_s": right / rate,
                "frames": len(x),
                "frontend_s": frontend_s,
                "cpu_s": times,
                "cpu_text": texts,
            }
            sample["segments"].append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
        result["samples"].append(sample)
        (OUT / "reference.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    main()
