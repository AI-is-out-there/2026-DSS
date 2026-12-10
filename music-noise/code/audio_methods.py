"""Signal preparation, noise reduction, and two catalog search methods."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, signal
import pywt

SAMPLE_RATE = 11025


def add_noise(clean, noise, snr_db):
    signal_power = np.mean(np.square(clean, dtype=np.float64))
    noise_power = np.mean(np.square(noise, dtype=np.float64))
    if min(signal_power, noise_power) <= 0:
        raise ValueError("SNR requires nonzero music and noise")
    scale = np.sqrt(signal_power / noise_power) * 10 ** (-snr_db / 20)
    added = noise * scale
    mixture = clean + added
    gain = min(1.0, 0.99 / np.max(np.abs(mixture)))
    actual = 10 * np.log10(np.sum((clean * gain) ** 2) / np.sum((added * gain) ** 2))
    return (mixture * gain).astype(np.float32), float(actual)


def spectral_subtraction(wave, strength):
    _, _, z = signal.stft(wave, fs=SAMPLE_RATE, window="hann", nperseg=512, noverlap=384)
    power = np.abs(z) ** 2
    noise = np.quantile(power, 0.20, axis=1, keepdims=True)
    retained = np.maximum(power - strength * noise, 0.03 * power)
    z *= np.sqrt(retained / np.maximum(power, 1e-14)).astype(np.float32)
    _, restored = signal.istft(z, fs=SAMPLE_RATE, window="hann", nperseg=512, noverlap=384)
    return restored[:len(wave)].astype(np.float32)


def wavelet_denoise(wave, strength):
    coefficients = pywt.wavedec(wave, "db4", mode="symmetric", level=4)
    finest = coefficients[-1]
    sigma = np.median(np.abs(finest - np.median(finest))) / 0.67449
    threshold = strength * sigma * np.sqrt(2 * np.log(len(wave)))
    if threshold <= 0:
        return wave.copy()
    detail = [pywt.threshold(band, threshold, mode="soft") for band in coefficients[1:]]
    return pywt.waverec([coefficients[0], *detail], "db4", mode="symmetric")[:len(wave)]


def si_sdr(estimate, clean):
    ref = clean.astype(np.float64) - np.mean(clean)
    est = estimate.astype(np.float64) - np.mean(estimate)
    beta = np.dot(est, ref) / np.dot(ref, ref)
    target = beta * ref
    error = est - target
    return float(10 * np.log10(max(np.dot(target, target), 1e-15) / max(np.dot(error, error), 1e-15)))


def magnitude(wave, size, hop):
    frames = np.lib.stride_tricks.sliding_window_view(wave, size)[::hop]
    window = signal.windows.hann(size, sym=False).astype(np.float32)
    return np.abs(fft.rfft(frames * window, axis=1))


def log_bands(wave):
    spectrum = magnitude(wave, 512, 512)[:, 1:]
    power = (spectrum**2).reshape(len(spectrum), 32, 8).mean(axis=-1)
    floor = max(float(power.max()) * 1e-6, 1e-12)
    bands = np.log(np.maximum(power, floor))
    return bands - bands.mean(axis=1, keepdims=True)


@dataclass
class SpectrogramSearch:
    ids: list
    n_fft: int
    frames: int
    transformed: np.ndarray
    energy: np.ndarray

    @classmethod
    def from_catalog(cls, catalog):
        matrix = np.stack([log_bands(wave) for wave in catalog.values()])
        frames = matrix.shape[1]
        n_fft = fft.next_fast_len(frames * 2 - 1)
        transformed = fft.rfft(matrix, n=n_fft, axis=1)
        energy = np.pad(np.cumsum(np.sum(matrix**2, axis=2), axis=1), ((0, 0), (1, 0)))
        return cls(list(catalog), n_fft, frames, transformed, energy)

    def predict(self, wave):
        query = log_bands(wave)
        n = len(query)
        q_fft = fft.rfft(query, n=self.n_fft, axis=0)
        products = np.einsum("ntb,tb->nt", self.transformed, q_fft.conj())
        scores = fft.irfft(products, n=self.n_fft, axis=1)[:, : self.frames - n + 1]
        candidate_energy = self.energy[:, n:] - self.energy[:, :-n]
        scores /= np.sqrt(np.maximum(candidate_energy * np.sum(query**2), 1e-10))
        index, _ = np.unravel_index(scores.argmax(), scores.shape)
        return self.ids[index]


def fingerprints(wave):
    db = 20 * np.log10(np.maximum(magnitude(wave, 1024, 256), 1e-7))
    db = db[:, 5:480]
    threshold = float(db.max()) - 31
    peaks = (ndimage.maximum_filter(db, size=(7, 9), mode="nearest") == db) & (db >= threshold)
    points = []
    for frame in np.flatnonzero(peaks.any(axis=1)):
        bins = np.flatnonzero(peaks[frame])
        strongest = sorted(bins, key=lambda band: (-db[frame, band], band))[:3]
        points.extend((int(frame), int(band) + 5) for band in sorted(strongest))
    for position, (frame, first_bin) in enumerate(points):
        pairs = 0
        for next_frame, second_bin in points[position + 1:position + 27]:
            offset = next_frame - frame
            if offset < 2:
                continue
            if offset > 29 or pairs == 6:
                break
            yield (first_bin // 2, second_bin // 2, offset), frame
            pairs += 1


class FingerprintSearch:
    def __init__(self, catalog):
        self.index = defaultdict(list)
        for track, wave in catalog.items():
            for key, frame in fingerprints(wave):
                self.index[key].append((track, frame))

    def predict(self, wave):
        votes = Counter()
        for key, query_frame in fingerprints(wave):
            for track, ref_frame in self.index.get(key, ()):
                votes[track, ref_frame - query_frame] += 1
        best_scores = {}
        for (track, _), n in votes.items():
            best_scores[track] = max(n, best_scores.get(track, 0))
        ranked = sorted(best_scores.items(), key=lambda pair: -pair[1])
        if not ranked or ranked[0][1] < 4:
            return ""
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return ""
        return ranked[0][0]
