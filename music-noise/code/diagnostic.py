"""Reproduce a query where denoising helped the waveform but changed a correct answer."""

import csv
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from experiment import PROCESSORS, ROOT, SAMPLE_RATE, queries, read_data


def main():
    output = ROOT / "results"
    case_key = ("track", "seconds", "start_sample", "noise", "snr_db", "repeat")
    groups = {}
    with gzip.open(output/"predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            if record["seconds"] != "5" or record["recognizer"] != "fingerprint" or not record["si_sdr_db"]:
                continue
            key = tuple(record[column] for column in case_key)
            groups.setdefault(key, {})[record["processing"]] = record
    candidates = []
    for key, records in groups.items():
        raw = records["none"]
        for proc in PROCESSORS:
            filtered = records[proc]
            delta = float(filtered["si_sdr_db"]) - float(raw["si_sdr_db"])
            if raw["correct"] == "1" and filtered["correct"] == "0" and delta > 0:
                candidates.append((delta, key, proc))
    if not candidates:
        print("No discordant 5-second case found.")
        return
    _, key, proc = max(candidates)
    strengths = json.loads((output/"run.json").read_text())["calibration"]["selected"]
    for q in queries("test", read_data()):
        if tuple(str(getattr(q, field)) for field in case_key) == key:
            processed = PROCESSORS[proc](q.wave, strengths[proc])
            break
    else:
        raise ValueError(f"Could not reconstruct the selected query: {key}")
    fig, axes = plt.subplots(3, 1, figsize=(7.8, 5.2), sharex=True, sharey=True,
                             layout="constrained")
    variants = [("Чистая запись", q.clean), ("С добавленной помехой", q.wave),
                ("После очистки", processed)]
    spectra = [signal.stft(wave, fs=SAMPLE_RATE, window="hann", nperseg=512, noverlap=384)
               for _, wave in variants]
    maximum = max(float(np.max(np.abs(z))) for _, _, z in spectra)
    for axis, (label, _), (freq, time, z) in zip(axes, variants, spectra):
        db = 20 * np.log10(np.maximum(np.abs(z) / maximum, 1e-10))
        panel = axis.pcolormesh(time, freq/1000, db, vmin=-58, vmax=0, shading="auto", cmap="magma")
        axis.set_ylim(0,4)
        axis.set_title(label, loc="left")
        axis.set_ylabel("кГц")
    axes[-1].set_xlabel("Время, с")
    fig.colorbar(panel, ax=axes, label="Уровень, дБ относительно общего максимума")
    fig.savefig(output/"diagnostic.png",dpi=180)
    plt.close(fig)
    raw, filtered = groups[key]["none"], groups[key][proc]
    result = dict(zip(case_key,key)) | {"processing":proc, "raw_predicted":raw["predicted"],
                                      "filtered_predicted":filtered["predicted"],
                                      "si_sdr_input_db":float(raw["si_sdr_db"]),
                                      "si_sdr_filtered_db":float(filtered["si_sdr_db"])}
    (output/"case.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
