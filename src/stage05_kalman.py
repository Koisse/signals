"""Фильтр Калмана для сглаживания уровня шума и трекинга тренда."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def kalman_track_noise_level(
    measurements: np.ndarray,
    dt: float = 1.0,
    process_noise_q: float = 0.35,
    measurement_noise_r: float = 9.0,
    outlier_sigma: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(measurements)
    if n == 0:
        return np.array([]), np.array([]), np.array([], dtype=bool)

    F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    Q_base = np.array([[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]], dtype=np.float64)
    Q = process_noise_q * Q_base
    R = np.array([[measurement_noise_r]], dtype=np.float64)

    x = np.array([[float(measurements[0])], [0.0]], dtype=np.float64)
    P = np.eye(2, dtype=np.float64) * 10.0

    levels = np.zeros(n, dtype=np.float64)
    rates = np.zeros(n, dtype=np.float64)
    outliers = np.zeros(n, dtype=bool)

    levels[0] = float(x[0, 0])
    rates[0] = 0.0

    for k in range(1, n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        z = float(measurements[k])
        z_pred = float((H @ x_pred)[0, 0])
        y = z - z_pred
        S = float((H @ P_pred @ H.T + R)[0, 0])

        R_eff = R
        if abs(y) > outlier_sigma * np.sqrt(S):
            is_persistent_shift = False
            if k + 1 < n:
                z_next = float(measurements[k + 1])
                same_direction = (z_next - z_pred) * y > 0
                stays_near_new_level = abs(z_next - z) < abs(y) * 0.6
                is_persistent_shift = same_direction and stays_near_new_level

            if is_persistent_shift:
                P_pred = P_pred + Q_base * (process_noise_q * 40.0)
                S = float((H @ P_pred @ H.T + R_eff)[0, 0])
            else:
                outliers[k] = True
                R_eff = R * 12.0
                S = float((H @ P_pred @ H.T + R_eff)[0, 0])

        K = (P_pred @ H.T) / S
        x = x_pred + K * y
        P = (np.eye(2) - K @ H) @ P_pred

        levels[k] = float(x[0, 0])
        rates[k] = float(x[1, 0])

    return levels, rates, outliers


def summarize_kalman_smoothing(raw: np.ndarray, smoothed: np.ndarray, outliers: np.ndarray) -> Dict:
    raw_diff_std = float(np.std(np.diff(raw))) if len(raw) > 1 else 0.0
    sm_diff_std = float(np.std(np.diff(smoothed))) if len(smoothed) > 1 else 0.0
    return {
        "raw_jitter_std": round(raw_diff_std, 3),
        "kalman_jitter_std": round(sm_diff_std, 3),
        "jitter_reduction_pct": round((1.0 - sm_diff_std / max(raw_diff_std, 1e-9)) * 100.0, 1),
        "outliers_suppressed": int(np.sum(outliers)),
    }
