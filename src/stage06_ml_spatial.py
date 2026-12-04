"""Признаки, ML-классификация источников шума и пространственная карта для ЛПР."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.data_generator import generate_labeled_training_frames


def extract_acoustic_features(signal: np.ndarray, fs: int, calibration_offset_db: float = 94.0) -> np.ndarray:
    x_raw = signal.astype(np.float64)
    rms = float(np.sqrt(np.mean(x_raw ** 2))) + 1e-12
    spl_db = float(20.0 * np.log10(max(rms, 1e-9)) + calibration_offset_db)

    x = x_raw / rms
    peak = float(np.max(np.abs(x)))
    crest_factor = peak
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win)) + 1e-12
    power = spec ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    total_p = float(np.sum(power)) + 1e-15

    centroid = float(np.sum(freqs * power) / total_p)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * power) / total_p))
    geo_mean = float(np.exp(np.mean(np.log(power + 1e-15))))
    arith_mean = float(np.mean(power)) + 1e-15
    flatness = geo_mean / arith_mean

    e_low = float(np.sum(power[(freqs >= 40) & (freqs < 300)]) / total_p)
    e_mid = float(np.sum(power[(freqs >= 300) & (freqs < 1500)]) / total_p)
    e_high = float(np.sum(power[(freqs >= 1500) & (freqs < 6000)]) / total_p)

    sub_len = max(1, len(x) // 20)
    sub_rms = np.array([np.sqrt(np.mean(x[i * sub_len : (i + 1) * sub_len] ** 2)) for i in range(20)])
    env_cv = float(np.std(sub_rms) / (np.mean(sub_rms) + 1e-12))

    return np.array(
        [
            spl_db,
            crest_factor,
            zcr,
            centroid,
            bandwidth,
            flatness,
            e_low,
            e_mid,
            e_high,
            env_cv,
        ],
        dtype=np.float64,
    )


def train_noise_source_classifier(
    fs: int = 16000,
    calibration_offset_db: float = 94.0,
    wind_cutoff_hz: float = 40.0,
    mains_hz: float = 50.0,
    mains_q: float = 30.0,
) -> Tuple[RandomForestClassifier, float]:
    frames, labels = generate_labeled_training_frames(
        fs=fs,
        frame_sec=2.0,
        samples_per_class=50,
        wind_cutoff_hz=wind_cutoff_hz,
        mains_hz=mains_hz,
        mains_q=mains_q,
    )
    X = np.vstack([extract_acoustic_features(fr, fs, calibration_offset_db) for fr in frames])
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=120, random_state=42)
    clf.fit(X_train, y_train)
    acc = float(accuracy_score(y_test, clf.predict(X_test)))
    return clf, round(acc, 4)


def classify_node_frames(
    clf: RandomForestClassifier,
    cleaned_signal: np.ndarray,
    fs: int,
    frame_sec: float = 2.0,
    calibration_offset_db: float = 94.0,
) -> Dict:
    step = int(fs * frame_sec)
    preds: List[str] = []
    for s in range(0, len(cleaned_signal) - step + 1, step):
        feat = extract_acoustic_features(cleaned_signal[s : s + step], fs, calibration_offset_db).reshape(1, -1)
        preds.append(str(clf.predict(feat)[0]))

    if not preds:
        return {"dominant_source": "unknown", "distribution": {}}

    counts = pd.Series(preds).value_counts(normalize=True).to_dict()
    dist = {k: round(float(v), 3) for k, v in counts.items()}
    dominant = max(dist, key=dist.get)
    return {"dominant_source": dominant, "distribution": dist}


def compute_statistical_metrics(env_dba: np.ndarray) -> Dict[str, float]:
    if len(env_dba) == 0:
        return {"L10": 0.0, "L50": 0.0, "L90": 0.0}
    return {
        "L10": round(float(np.percentile(env_dba, 90)), 2),
        "L50": round(float(np.percentile(env_dba, 50)), 2),
        "L90": round(float(np.percentile(env_dba, 10)), 2),
    }


def idw_spatial_grid(
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    values: np.ndarray,
    bounds: Tuple[float, float, float, float] = (0.0, 2400.0, 0.0, 1800.0),
    resolution: int = 80,
    power: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xmin, xmax, ymin, ymax = bounds
    gx = np.linspace(xmin, xmax, resolution)
    gy = np.linspace(ymin, ymax, resolution)
    grid_x, grid_y = np.meshgrid(gx, gy)

    dx = grid_x[..., None] - x_pts[None, None, :]
    dy = grid_y[..., None] - y_pts[None, None, :]
    dist = np.sqrt(dx ** 2 + dy ** 2)

    zero_mask = dist < 1e-6
    weights = 1.0 / np.maximum(dist, 1.0) ** power
    weights_sum = np.sum(weights, axis=2)
    grid_val = np.sum(weights * values[None, None, :], axis=2) / weights_sum

    if np.any(zero_mask):
        for i in range(len(values)):
            grid_val[zero_mask[..., i]] = values[i]

    return grid_x, grid_y, grid_val
