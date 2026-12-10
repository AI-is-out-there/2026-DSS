"""Measure song identification on the same queries with and without denoising."""
from __future__ import annotations


import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import pywt
import soundfile as sf

from audio_methods import (
    SAMPLE_RATE, FingerprintSearch, SpectrogramSearch, add_noise, si_sdr,
    spectral_subtraction, wavelet_denoise,
)

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = (3, 5, 10)
LEVELS = (20, 10, 0, -5, -10)
NOISES = ("white", "hum", "speech", "music")
PROCESSORS = {"spectral": spectral_subtraction, "wavelet": wavelet_denoise}
CANDIDATES = {"spectral": (0.50, 1.00, 1.50), "wavelet": (0.20, 0.50, 0.80)}
SEED = 2026


@dataclass(frozen=True)
class Query:
    track: str
    seconds: int
    start_sample: int
    noise: str
    snr_db: int | None
    repeat: int
    noise_id: str
    noise_start: int
    actual_snr_db: float | None
    clean: np.ndarray
    wave: np.ndarray


def read_data():
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    audio = defaultdict(dict)
    for row in manifest:
        path = ROOT / "data" / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Audio did not match the manifest: {path.name}")
        wave, sr = sf.read(path, dtype="float32")
        if wave.ndim != 1 or sr != SAMPLE_RATE or len(wave) < SAMPLE_RATE * 20:
            raise ValueError(f"Expected at least 20 s of mono audio at {SAMPLE_RATE} Hz: {path.name}")
        audio[row["role"]][row["id"]] = wave
    return audio


def noise_clip(rng, name, split, audio, size, repeat):
    if name == "white":
        return rng.standard_normal(size, dtype=np.float32), "gaussian", -1
    if name == "hum":
        frequencies = (113, 127) if split == "dev" else (119, 133)
        f = frequencies[repeat]
        t = np.arange(size, dtype=np.float32) / SAMPLE_RATE
        phase = rng.uniform(0, 2 * np.pi, size=3)
        waves = sum(a * np.sin(2 * np.pi * f * h * t + p)
                    for a, h, p in zip((1, .32, .16), (1, 2, 3), phase))
        return waves * (1 + 0.12 * np.sin(2 * np.pi * 0.37 * t)), f"hum_{f}Hz", -1
    candidates = audio[f"{name}_{split}"]
    key = sorted(candidates)[repeat % len(candidates)]
    full = candidates[key]
    start = int(rng.integers(len(full) - size + 1))
    return full[start:start+size], key, start


def queries(split, audio, quick=False):
    rng = np.random.default_rng(SEED + (split == "test"))
    max_samples = SAMPLE_RATE * max(DURATIONS)
    for ident, wave in sorted(audio[split].items()):
        # The same position and source noise are reused across duration and SNR.
        # Positions lie on the shared hop grid so both methods see the same alignment.
        max_frame = (len(wave) - max_samples) // 512
        n_starts = 1 if quick else (2 if split == "dev" else 4)
        for frame in sorted(rng.choice(max_frame + 1, n_starts, replace=False)):
            start = int(frame) * 512
            clean = wave[start:start+max_samples]
            durations = (5,) if quick or split == "dev" else DURATIONS
            levels = (0,) if quick else (10, 0, -10) if split == "dev" else LEVELS
            for seconds in durations:
                part = clean[:SAMPLE_RATE*seconds]
                yield Query(ident, seconds, start, "clean", None, 0, "", -1, None, part, part)
            for name in NOISES:
                for repeat in range(1 if quick or split == "dev" else 2):
                    noise, noise_id, offset = noise_clip(rng, name, split, audio, max_samples, repeat)
                    for seconds in durations:
                        part = clean[:SAMPLE_RATE*seconds]
                        for level in levels:
                            mixed, actual = add_noise(part, noise[:len(part)], level)
                            if abs(actual - level) > 1e-4:
                                raise AssertionError(f"Requested SNR {level}, measured {actual}")
                            yield Query(ident, seconds, start, name, level, repeat,
                                        noise_id, offset, actual, part, mixed)


def recognizers(catalog):
    return {"correlation": SpectrogramSearch.from_catalog(catalog),
            "fingerprint": FingerprintSearch(catalog)}


def tune(audio, quick):
    models = recognizers(audio["dev"])
    counts = {name: dict.fromkeys(values, 0) for name, values in CANDIDATES.items()}
    n = 0
    for q in queries("dev", audio, quick):
        n += 1
        for name, values in counts.items():
            for strength in values:
                filtered = PROCESSORS[name](q.wave, strength)
                values[strength] += sum(model.predict(filtered) == q.track for model in models.values())
    selected = {name: max(values, key=values.get) for name, values in counts.items()}
    return selected, {"queries":n,"correct_of":2*n,"scores":counts,"selected":selected}


FIELDS = ("track", "seconds", "start_sample", "noise", "snr_db", "repeat", "noise_id", "noise_start",
          "actual_snr_db", "recognizer", "processing", "predicted", "correct", "si_sdr_db")


def evaluate(audio, strengths, output, quick):
    models = recognizers(audio["test"])
    summary = defaultdict(Counter)
    query_count = 0
    with (output / "predictions.csv.gz").open("wb") as file, gzip.GzipFile(
        fileobj=file, mode="wb", mtime=0
    ) as compressed, io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for q in queries("test", audio, quick):
            query_count += 1
            base = {field:getattr(q, field) for field in FIELDS[:9]}
            versions = {"none":q.wave}
            versions.update({name:PROCESSORS[name](q.wave, strength) for name,strength in strengths.items()})
            for processing, candidate in versions.items():
                score = si_sdr(candidate, q.clean) if q.noise != "clean" else None
                for name, search in models.items():
                    predicted = search.predict(candidate)
                    correct = int(predicted == q.track)
                    writer.writerow(base | {"recognizer":name,"processing":processing,
                                            "predicted":predicted,"correct":correct,
                                            "si_sdr_db":f"{score:.5f}" if score is not None else ""})
                    counts = summary[q.noise,q.snr_db,q.seconds,name,processing]
                    counts["queries"] += 1
                    counts["correct"] += correct
                    counts["no_match"] += int(not predicted)
            if query_count % 1000 == 0:
                print(f"{query_count} queries", flush=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["noise", "snr_db", "seconds", "recognizer", "processing",
                         "queries", "correct", "no_match", "accuracy"])
        for condition, count in sorted(summary.items(), key=lambda item: repr(item[0])):
            writer.writerow([*condition, count["queries"], count["correct"], count["no_match"],
                             f'{count["correct"]/count["queries"]:.8f}'])
    return query_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--quick", action="store_true", help="Run a smaller check on 5-second queries")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audio = read_data()
    strengths, calibration = tune(audio, args.quick)
    print("Selected strengths:", strengths, flush=True)
    n_queries = evaluate(audio, strengths, args.output, args.quick)
    config = {"seed":SEED,"quick":args.quick,"sample_rate":SAMPLE_RATE,
              "tracks":{phase:len(audio[phase]) for phase in ("dev","test")},
              "n_queries":n_queries,"calibration":calibration,
              "versions":{"python":platform.python_version(),"numpy":np.__version__,
                          "scipy":scipy.__version__,"pywavelets":pywt.__version__,
                          "soundfile":sf.__version__}}
    (args.output/"run.json").write_text(json.dumps(config,indent=2)+"\n")
    print(f"{n_queries} queries, {6 * n_queries} model answers", flush=True)


if __name__ == "__main__":
    main()
