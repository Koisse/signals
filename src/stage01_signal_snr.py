"""Анализ аудиосигнала, ОСШ (SNR), разметка превышений/тишины и JSON."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.io import wavfile


@dataclass
class FrameLevel:
    t_start: float
    t_end: float
    rms: float
    spl_db: float
    snr_db: float
    state: str  


def load_wav_normalized(wav_path: Path) -> Tuple[int, np.ndarray]:
    fs, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        sig = data.astype(np.float64) / max_val
    else:
        sig = data.astype(np.float64)
    return int(fs), sig


def compute_spl_db(rms: float, calibration_offset_db: float = 94.0) -> float:
    return float(20.0 * np.log10(max(rms, 1e-9)) + calibration_offset_db)


def analyze_signal_levels(
    signal: np.ndarray,
    fs: int,
    frame_sec: float = 0.5,
    calibration_offset_db: float = 94.0,
    limit_db: float = 55.0,
) -> Dict:
    frame_len = int(fs * frame_sec)
    n_frames = len(signal) // frame_len

    frame_rms = []
    frame_spl = []
    for i in range(n_frames):
        seg = signal[i * frame_len : (i + 1) * frame_len]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        spl = compute_spl_db(rms, calibration_offset_db)
        frame_rms.append(rms)
        frame_spl.append(spl)

    spl_arr = np.array(frame_spl)
    noise_floor_db = float(np.percentile(spl_arr, 10)) if len(spl_arr) else 30.0

    frames: List[FrameLevel] = []
    for i in range(n_frames):
        spl = frame_spl[i]
        snr = float(spl - noise_floor_db)
        if spl >= limit_db:
            state = "exceedance"
        elif snr < 3.0:
            state = "quiet"
        else:
            state = "normal"

        frames.append(
            FrameLevel(
                t_start=round(i * frame_sec, 2),
                t_end=round((i + 1) * frame_sec, 2),
                rms=round(frame_rms[i], 6),
                spl_db=round(spl, 2),
                snr_db=round(snr, 2),
                state=state,
            )
        )

    total_rms = float(np.sqrt(np.mean(signal ** 2)))
    leq_db = compute_spl_db(total_rms, calibration_offset_db)
    exceed_ratio = sum(1 for f in frames if f.state == "exceedance") / max(len(frames), 1)

    return {
        "leq_raw_db": round(leq_db, 2),
        "noise_floor_db": round(noise_floor_db, 2),
        "mean_snr_db": round(float(np.mean([f.snr_db for f in frames])) if frames else 0.0, 2),
        "exceedance_ratio": round(exceed_ratio, 3),
        "frames": [asdict(f) for f in frames],
    }
