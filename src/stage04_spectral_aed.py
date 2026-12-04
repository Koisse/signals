"""Спектральное оценивание (Уэлч, STFT) и детектор акустических событий (AED)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import stft, welch


@dataclass
class AcousticEvent:
    t_start: float
    t_end: float
    duration_sec: float
    peak_dba: float
    mean_dba: float
    dominant_freq_hz: float
    event_type: str 


def compute_welch_psd(signal: np.ndarray, fs: int, nperseg: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    freqs, psd = welch(signal, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-16))
    return freqs, psd_db


def compute_stft_dba_envelope(
    a_weighted_sig: np.ndarray,
    fs: int,
    win_sec: float = 0.25,
    hop_sec: float = 0.125,
    calibration_offset_db: float = 94.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    nperseg = int(fs * win_sec)
    noverlap = int(fs * (win_sec - hop_sec))
    f, t, zxx = stft(a_weighted_sig, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
    mag_sq = np.abs(zxx) ** 2
    spec_db = 10.0 * np.log10(np.maximum(mag_sq, 1e-16))

    step = int(fs * hop_sec)
    env_t = []
    env_dba = []
    for s in range(0, len(a_weighted_sig) - nperseg + 1, step):
        seg = a_weighted_sig[s : s + nperseg]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        env_t.append((s + nperseg / 2) / fs)
        env_dba.append(20.0 * np.log10(max(rms, 1e-9)) + calibration_offset_db)

    return f, t, spec_db, (np.array(env_t), np.array(env_dba))


def _energy_mean_db(vals_db: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(10.0 ** (vals_db / 10.0))))


def detect_acoustic_events(
    a_weighted_sig: np.ndarray,
    fs: int,
    calibration_offset_db: float = 94.0,
    threshold_above_bg_db: float = 5.5,
    min_event_sec: float = 0.6,
) -> Dict:
    stft_f, stft_t, spec_db, (times, env_dba) = compute_stft_dba_envelope(
        a_weighted_sig, fs, calibration_offset_db=calibration_offset_db
    )
    if len(env_dba) == 0:
        return {"background_l90_dba": 0.0, "threshold_dba": 0.0, "events": [], "n_events": 0, "times": times, "env_dba": env_dba}

    bg_l90 = float(np.percentile(env_dba, 10))
    thresh = bg_l90 + threshold_above_bg_db
    active = env_dba >= thresh

    hangover_frames = 3
    smoothed_active = active.copy()
    for i in range(len(active)):
        if active[i]:
            smoothed_active[i : min(len(active), i + hangover_frames + 1)] = True

    def _build_event(start_i: int, end_i: int) -> AcousticEvent | None:
        t0 = float(times[start_i])
        t1 = float(times[end_i - 1])
        dur = t1 - t0
        if dur < min_event_sec:
            return None
        seg_vals = env_dba[start_i:end_i]
        peak = float(np.max(seg_vals))
        mean_eq = _energy_mean_db(seg_vals)

        stft_mask = (stft_t >= t0) & (stft_t <= t1)
        if np.any(stft_mask):
            ev_spec = np.mean(10.0 ** (spec_db[:, stft_mask] / 10.0), axis=1)
            dom_idx = int(np.argmax(ev_spec[1:]) + 1)
            dom_freq = float(stft_f[dom_idx])
            hf_ratio = float(np.sum(ev_spec[stft_f >= 600.0]) / (np.sum(ev_spec) + 1e-15))
        else:
            dom_freq = 0.0
            hf_ratio = 0.0

        etype = "impulse_or_siren" if ((peak - bg_l90) > 12.0 or (hf_ratio > 0.55 and (peak - bg_l90) > 8.0)) else "elevated"
        return AcousticEvent(
            t_start=round(t0, 2),
            t_end=round(t1, 2),
            duration_sec=round(dur, 2),
            peak_dba=round(peak, 2),
            mean_dba=round(mean_eq, 2),
            dominant_freq_hz=round(dom_freq, 1),
            event_type=etype,
        )

    events: List[AcousticEvent] = []
    in_evt = False
    start_idx = 0
    for idx, flag in enumerate(smoothed_active):
        if flag and not in_evt:
            in_evt = True
            start_idx = idx
        elif not flag and in_evt:
            in_evt = False
            ev = _build_event(start_idx, idx)
            if ev is not None:
                events.append(ev)

    if in_evt:
        ev = _build_event(start_idx, len(env_dba))
        if ev is not None:
            events.append(ev)

    return {
        "background_l90_dba": round(bg_l90, 2),
        "threshold_dba": round(thresh, 2),
        "n_events": len(events),
        "events": [asdict(e) for e in events],
        "times": times,
        "env_dba": env_dba,
    }
