"""Спектральный анализ (БПФ, окна, октавные полосы)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


THIRD_OCTAVE_CENTERS_HZ = [
    31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
    630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300,
]


def compute_fft_spectrum(
    signal: np.ndarray,
    fs: int,
    nfft: int = 8192,
) -> Tuple[np.ndarray, np.ndarray]:
    hop = nfft // 2
    window = np.hanning(nfft)
    win_norm = np.sum(window) / 2.0

    if len(signal) < nfft:
        padded = np.pad(signal, (0, nfft - len(signal)))
        spec = np.abs(np.fft.rfft(padded * window)) / win_norm
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        return freqs, 20.0 * np.log10(np.maximum(spec, 1e-12))

    acc_power = np.zeros(nfft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, len(signal) - nfft + 1, hop):
        seg = signal[start : start + nfft] * window
        mag = np.abs(np.fft.rfft(seg)) / win_norm
        acc_power += mag ** 2
        count += 1

    mean_mag = np.sqrt(acc_power / max(count, 1))
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    mag_db = 20.0 * np.log10(np.maximum(mean_mag, 1e-12))
    return freqs, mag_db


def compute_third_octave_bands(
    signal: np.ndarray,
    fs: int,
    calibration_offset_db: float = 94.0,
) -> Dict[str, float]:
    nfft = 16384
    window = np.hanning(len(signal)) if len(signal) < nfft else np.hanning(nfft)
    if len(signal) < nfft:
        seg = np.pad(signal * window, (0, nfft - len(signal)))
        power = (np.abs(np.fft.rfft(seg)) ** 2) / (np.sum(window ** 2) * fs)
    else:
        hop = nfft // 2
        acc = np.zeros(nfft // 2 + 1, dtype=np.float64)
        cnt = 0
        for s in range(0, len(signal) - nfft + 1, hop):
            seg = signal[s : s + nfft] * window
            acc += np.abs(np.fft.rfft(seg)) ** 2
            cnt += 1
        power = acc / (max(cnt, 1) * np.sum(window ** 2) * fs)

    if nfft % 2 == 0:
        power[1:-1] *= 2.0
    else:
        power[1:] *= 2.0

    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    df = freqs[1] - freqs[0]
    bands: Dict[str, float] = {}
    factor = 2.0 ** (1.0 / 6.0)

    for fc in THIRD_OCTAVE_CENTERS_HZ:
        f_low = fc / factor
        f_high = fc * factor
        mask = (freqs >= f_low) & (freqs < f_high)
        band_energy = float(np.sum(power[mask]) * df) if np.any(mask) else 1e-15
        band_db = 10.0 * np.log10(max(band_energy, 1e-15)) + calibration_offset_db
        bands[str(fc)] = round(float(band_db), 2)

    return bands


def compute_spectral_summary(signal: np.ndarray, fs: int, calibration_offset_db: float = 94.0) -> Dict:
    freqs, mag_db = compute_fft_spectrum(signal, fs)
    linear_amp = 10.0 ** (mag_db / 20.0)
    power = linear_amp ** 2
    total_power = float(np.sum(power)) + 1e-15

    centroid_hz = float(np.sum(freqs * power) / total_power)
    dominant_idx = int(np.argmax(power[1:]) + 1)
    dominant_hz = float(freqs[dominant_idx])
    low_freq_ratio = float(np.sum(power[freqs <= 250.0]) / total_power)
    wind_ratio = float(np.sum(power[freqs <= 40.0]) / total_power)

    return {
        "spectral_centroid_hz": round(centroid_hz, 1),
        "dominant_freq_hz": round(dominant_hz, 1),
        "low_freq_energy_ratio": round(low_freq_ratio, 3),
        "wind_sub40hz_ratio": round(wind_ratio, 3),
        "third_octave_db": compute_third_octave_bands(signal, fs, calibration_offset_db),
    }
