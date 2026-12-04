"""Синтез фильтров и очистка сигнала.

фильтры:
1. ФВЧ Баттерворта (срез 40 Гц) — подавление порывов ветра (нуль-фазовая фильтрация sosfiltfilt).
2. Режекторный IIR-фильтр (50 Гц, Q=30) — подавление сетевой наводки без переходного всплеска.
3. A-взвешивающий фильтр по стандарту IEC 61672-1 с передискретизацией (>=48 кГц)
   для устранения высокочастотного искажения билинейного преобразования при fs=16 кГц.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.signal import bilinear_zpk, butter, iirnotch, resample_poly, sosfilt, sosfiltfilt, tf2sos, zpk2sos


def design_wind_highpass_sos(fs: int, cutoff_hz: float = 40.0, order: int = 4) -> np.ndarray:
    return butter(order, cutoff_hz / (0.5 * fs), btype="high", output="sos")


def design_mains_notch_sos(fs: int, notch_hz: float = 50.0, q: float = 30.0) -> np.ndarray:
    b, a = iirnotch(notch_hz, q, fs=fs)
    return tf2sos(b, a)


def design_a_weighting_sos(fs: int) -> np.ndarray:
    f1 = 20.598997
    f2 = 107.65265
    f3 = 737.86223
    f4 = 12194.217

    zeros = np.array([0.0, 0.0, 0.0, 0.0])
    poles = np.array([
        -2 * np.pi * f1,
        -2 * np.pi * f1,
        -2 * np.pi * f2,
        -2 * np.pi * f3,
        -2 * np.pi * f4,
        -2 * np.pi * f4,
    ])
    w_1k = 2 * np.pi * 1000.0
    s_1k = 1j * w_1k
    resp_1k = np.prod(s_1k - zeros) / np.prod(s_1k - poles)
    k = 1.0 / abs(resp_1k)

    z_d, p_d, k_d = bilinear_zpk(zeros, poles, k, fs=fs)
    return zpk2sos(z_d, p_d, k_d)


def apply_a_weighting_filter(signal: np.ndarray, fs: int) -> np.ndarray:
    if fs < 44100:
        up = int(np.ceil(48000 / fs))
        sig_up = resample_poly(signal, up, 1)
        sos_a = design_a_weighting_sos(fs * up)
        sig_a_up = sosfilt(sos_a, sig_up)
        sig_a = resample_poly(sig_a_up, 1, up)
        return sig_a[: len(signal)]
    sos_a = design_a_weighting_sos(fs)
    return sosfilt(sos_a, signal)


def apply_denoising_and_a_weighting(
    signal: np.ndarray,
    fs: int,
    wind_cutoff_hz: float = 40.0,
    mains_hz: float = 50.0,
    mains_q: float = 30.0,
    calibration_offset_db: float = 94.0,
    apply_a_weight: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    sos_hp = design_wind_highpass_sos(fs, wind_cutoff_hz)
    sos_notch = design_mains_notch_sos(fs, mains_hz, mains_q)

    if len(signal) > 64:
        sig_hp = sosfiltfilt(sos_hp, signal)
        cleaned_sig = sosfiltfilt(sos_notch, sig_hp)
    else:
        sig_hp = sosfilt(sos_hp, signal)
        cleaned_sig = sosfilt(sos_notch, sig_hp)

    a_weighted_sig = apply_a_weighting_filter(cleaned_sig, fs) if apply_a_weight else cleaned_sig.copy()

    rms_raw = float(np.sqrt(np.mean(signal ** 2)))
    rms_clean = float(np.sqrt(np.mean(cleaned_sig ** 2)))
    rms_a = float(np.sqrt(np.mean(a_weighted_sig ** 2)))

    db_raw = 20.0 * np.log10(max(rms_raw, 1e-9)) + calibration_offset_db
    db_clean = 20.0 * np.log10(max(rms_clean, 1e-9)) + calibration_offset_db
    laeq_dba = 20.0 * np.log10(max(rms_a, 1e-9)) + calibration_offset_db

    stats = {
        "db_raw": round(float(db_raw), 2),
        "db_cleaned": round(float(db_clean), 2),
        "laeq_dba": round(float(laeq_dba), 2),
        "interference_attenuation_db": round(float(db_raw - db_clean), 2),
    }
    return cleaned_sig, a_weighted_sig, stats
