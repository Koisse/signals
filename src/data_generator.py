"""Генератор синтетических данных сети акустических датчиков.

Создаёт:
1. data/nodes.json — координаты и параметры 12 узлов мониторинга.
2. data/raw_audio/<node_id>.wav — 30-секундные WAV-записи (16 кГц, 16-бит)
   с реалистичной смесью городского шума, ветровой помехи (<40 Гц) и наводки 50 Гц.
3. data/telemetry_24h.csv — суточная телеметрия (шаг 10 мин) со всех 12 узлов,
   согласованная по дневным уровням с аудиозаписями узлов.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, lfilter

from src.stage03_filters import apply_denoising_and_a_weighting


@dataclass
class SensorNode:
    node_id: str
    name: str
    zone: str  
    x_m: float
    y_m: float
    lat: float
    lon: float
    day_limit_dba: float
    night_limit_dba: float
    scenario: str


DEFAULT_SANPIN_LIMITS: Dict[str, Tuple[float, float]] = {
    "highway": (65.0, 55.0),
    "residential": (55.0, 45.0),
    "school": (55.0, 45.0),
    "park": (50.0, 40.0),
    "construction": (55.0, 45.0),
    "industrial": (65.0, 55.0),
}


def _zone_limits(zone: str, sanpin_cfg: Optional[Dict]) -> Tuple[float, float]:
    default_day, default_night = DEFAULT_SANPIN_LIMITS.get(zone, (55.0, 45.0))
    if not sanpin_cfg:
        return default_day, default_night
    day_lim = float(sanpin_cfg.get(f"{zone}_day_dba", default_day))
    night_lim = float(sanpin_cfg.get(f"{zone}_night_dba", default_night))
    return day_lim, night_lim


def build_sensor_network(sanpin_cfg: Optional[Dict] = None) -> List[SensorNode]:
    """Определяет 12 узлов мониторинга на участке города 2400 x 1800 м."""
    base_lat, base_lon = 55.7512, 37.6184
    raw_nodes = [
        ("ESP_01", "пр. Центральный (магистраль)", "highway", 300, 900, "heavy_traffic_siren"),
        ("ESP_02", "Развязка Северная", "highway", 1100, 1450, "heavy_traffic"),
        ("ESP_03", "Магистраль Восток", "highway", 2100, 1050, "heavy_traffic"),
        ("ESP_04", "ЖК Тихий Двор", "residential", 650, 1300, "moderate_traffic"),
        ("ESP_05", "ул. Садовая, д. 14", "residential", 1450, 1100, "quiet_residential"),
        ("ESP_06", "Школа № 12", "school", 900, 650, "school_near_road"),
        ("ESP_07", "Городской Парк", "park", 1700, 500, "park_birds"),
        ("ESP_08", "Набережная (сквер)", "park", 400, 350, "park_windy"),
        ("ESP_09", "Стройка ЖК Новая", "construction", 1950, 1550, "construction_jackhammer"),
        ("ESP_10", "Промзона Депо", "industrial", 2150, 350, "industrial_hum"),
        ("ESP_11", "Поликлиника № 3", "school", 1250, 350, "quiet_with_siren"),
        ("ESP_12", "Перекрёсток Мира", "residential", 750, 950, "traffic_gusts"),
    ]
    nodes: List[SensorNode] = []
    for nid, name, zone, x, y, scen in raw_nodes:
        day_lim, night_lim = _zone_limits(zone, sanpin_cfg)
        nodes.append(
            SensorNode(
                node_id=nid,
                name=name,
                zone=zone,
                x_m=float(x),
                y_m=float(y),
                lat=round(base_lat + (y - 900.0) * 9.0e-6, 6),
                lon=round(base_lon + (x - 1200.0) * 1.6e-5, 6),
                day_limit_dba=day_lim,
                night_limit_dba=night_lim,
                scenario=scen,
            )
        )
    return nodes


def _colored_noise(rng: np.random.Generator, n: int, fs: int, low_hz: float, high_hz: float) -> np.ndarray:
    white = rng.standard_normal(n)
    b, a = butter(3, [low_hz / (fs / 2), min(high_hz / (fs / 2), 0.98)], btype="band")
    sig = lfilter(b, a, white)
    std = np.std(sig) + 1e-12
    return sig / std


def _traffic_component(rng: np.random.Generator, t: np.ndarray, fs: int, intensity: float) -> np.ndarray:
    base_rumble = _colored_noise(rng, len(t), fs, 65.0, 650.0)
    mid_tire = _colored_noise(rng, len(t), fs, 500.0, 1800.0)
    duration = float(t[-1]) if len(t) > 1 else 1.0
    env = np.ones_like(t) * 0.45
    n_cars = max(1, int(round((0.15 + 0.35 * intensity) * duration)))
    for _ in range(n_cars):
        t0 = rng.uniform(0.05 * duration, 0.95 * duration)
        width = rng.uniform(0.35, min(1.2, 0.45 * duration))
        amp = rng.uniform(0.5, 1.3) * intensity
        env += amp * np.exp(-0.5 * ((t - t0) / width) ** 2)
    return (0.65 * base_rumble + 0.35 * mid_tire) * env


def _construction_component(rng: np.random.Generator, t: np.ndarray, fs: int, intensity: float) -> np.ndarray:
    sig = np.zeros_like(t)
    burst_starts = [3.0, 11.5, 20.0]
    for bs in burst_starts:
        for k in range(18):
            ti = bs + k * 0.22 + rng.uniform(-0.02, 0.02)
            if 0 < ti < t[-1] - 0.15:
                idx = int(ti * fs)
                dur = int(0.08 * fs)
                tau = np.arange(dur) / fs
                impact = (
                    np.sin(2 * np.pi * 320 * tau)
                    + 0.6 * np.sin(2 * np.pi * 890 * tau)
                    + 0.4 * rng.standard_normal(dur)
                ) * np.exp(-tau / 0.022)
                sig[idx : idx + dur] += impact * intensity
    return sig


def _siren_component(t: np.ndarray, t_start: float, t_end: float, amp: float) -> np.ndarray:
    sig = np.zeros_like(t)
    mask = (t >= t_start) & (t <= t_end)
    tm = t[mask] - t_start
    freq = 975.0 + 325.0 * np.sin(2 * np.pi * 0.8 * tm)
    phase = 2 * np.pi * np.cumsum(freq) / (len(t) / t[-1])
    sig[mask] = amp * np.sin(phase)
    return sig


def _industrial_component(rng: np.random.Generator, t: np.ndarray, fs: int, amp: float = 1.0) -> np.ndarray:
    hum_noise = _colored_noise(rng, len(t), fs, 80.0, 500.0) * 0.028
    tones = 0.018 * np.sin(2 * np.pi * 100.0 * t) + 0.012 * np.sin(2 * np.pi * 200.0 * t)
    return (hum_noise + tones) * amp


def _wind_artifact(rng: np.random.Generator, t: np.ndarray, fs: int, strength: float) -> np.ndarray:
    b, a = butter(3, 32.0 / (fs / 2), btype="low")
    gusts = lfilter(b, a, rng.standard_normal(len(t)))
    gusts /= np.std(gusts) + 1e-12
    mod = 0.3 + 0.7 * np.maximum(0.0, np.sin(2 * np.pi * 0.13 * t + rng.uniform(0, 3)))
    return gusts * mod * strength


def _mains_hum_50hz(t: np.ndarray, amp: float) -> np.ndarray:
    return amp * (np.sin(2 * np.pi * 50.0 * t) + 0.15 * np.sin(2 * np.pi * 150.0 * t))


def synthesize_node_signal(
    node: SensorNode,
    fs: int = 16000,
    duration_sec: float = 30.0,
    calibration_offset_db: float = 94.0,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict]:
    rng = np.random.default_rng(seed)
    n = int(fs * duration_sec)
    t = np.arange(n) / fs

    mic_floor = rng.standard_normal(n) * 0.0008
    signal = mic_floor.copy()
    events: List[Dict] = []

    scen = node.scenario
    if scen == "heavy_traffic_siren":
        signal += _traffic_component(rng, t, fs, intensity=1.1) * 0.095
        signal += _siren_component(t, 12.0, 19.5, amp=0.11)
        signal += _wind_artifact(rng, t, fs, strength=0.05)
        signal += _mains_hum_50hz(t, amp=0.015)
        events.append({"start": 12.0, "end": 19.5, "label": "siren"})
    elif scen == "heavy_traffic":
        signal += _traffic_component(rng, t, fs, intensity=1.2) * 0.090
        signal += _wind_artifact(rng, t, fs, strength=0.035)
        signal += _mains_hum_50hz(t, amp=0.010)
    elif scen == "moderate_traffic":
        signal += _traffic_component(rng, t, fs, intensity=0.55) * 0.025
        signal += _wind_artifact(rng, t, fs, strength=0.015)
        signal += _mains_hum_50hz(t, amp=0.004)
    elif scen == "quiet_residential":
        signal += _colored_noise(rng, n, fs, 100.0, 850.0) * 0.010
        signal += _wind_artifact(rng, t, fs, strength=0.012)
    elif scen == "school_near_road":
        signal += _traffic_component(rng, t, fs, intensity=0.65) * 0.028
        signal += _wind_artifact(rng, t, fs, strength=0.018)
    elif scen == "park_birds":
        signal += _colored_noise(rng, n, fs, 120.0, 900.0) * 0.005
        for b_t in [4.5, 9.2, 15.0, 22.3, 27.1]:
            idx = int(b_t * fs)
            dur = int(0.35 * fs)
            tau = np.arange(dur) / fs
            chirp = np.sin(2 * np.pi * (3200 + 600 * np.sin(2 * np.pi * 12 * tau)) * tau)
            signal[idx : idx + dur] += chirp * np.hanning(dur) * 0.0055
        signal += _wind_artifact(rng, t, fs, strength=0.012)
    elif scen == "park_windy":
        signal += _colored_noise(rng, n, fs, 100.0, 700.0) * 0.006
        signal += _wind_artifact(rng, t, fs, strength=0.065)
    elif scen == "construction_jackhammer":
        signal += _traffic_component(rng, t, fs, intensity=0.45) * 0.025
        signal += _construction_component(rng, t, fs, intensity=0.28)
        signal += _mains_hum_50hz(t, amp=0.015)
        events.extend([
            {"start": 3.0, "end": 7.0, "label": "construction"},
            {"start": 11.5, "end": 15.5, "label": "construction"},
            {"start": 20.0, "end": 24.0, "label": "construction"},
        ])
    elif scen == "industrial_hum":
        signal += _industrial_component(rng, t, fs, amp=2.8)
        signal += _mains_hum_50hz(t, amp=0.022)
    elif scen == "quiet_with_siren":
        signal += _colored_noise(rng, n, fs, 100.0, 800.0) * 0.009
        signal += _siren_component(t, 16.0, 22.5, amp=0.042)
        events.append({"start": 16.0, "end": 22.5, "label": "siren"})
    elif scen == "traffic_gusts":
        signal += _traffic_component(rng, t, fs, intensity=0.75) * 0.026
        signal += _wind_artifact(rng, t, fs, strength=0.045)

    peak = np.max(np.abs(signal))
    if peak > 0.95:
        signal = signal / peak * 0.95

    meta = {
        "node_id": node.node_id,
        "scenario": scen,
        "fs": fs,
        "duration_sec": duration_sec,
        "calibration_offset_db": calibration_offset_db,
        "injected_events": events,
    }
    return signal.astype(np.float32), meta


def generate_24h_telemetry(
    nodes: List[SensorNode],
    node_audio_laeq: Optional[Dict[str, float]] = None,
    seed: int = 123,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-11-26 00:00:00", periods=144, freq="10min")

    base_map = {
        "highway": 69.0,
        "industrial": 64.5,
        "construction": 61.0,
        "school": 53.5,
        "residential": 52.0,
        "park": 43.5,
    }
    rows = []
    for node in nodes:
        if node_audio_laeq and node.node_id in node_audio_laeq:
            if node.zone == "construction":
                base_dba = node_audio_laeq[node.node_id] - 11.5
            else:
                base_dba = node_audio_laeq[node.node_id] - 1.5
        else:
            base_dba = base_map.get(node.zone, 54.0)

        for ts in timestamps:
            h = ts.hour + ts.minute / 60.0
            diurnal = (
                -11.0 * np.exp(-0.5 * ((h - 3.2) / 2.4) ** 2)
                + 4.5 * np.exp(-0.5 * ((h - 8.5) / 1.8) ** 2)
                + 5.2 * np.exp(-0.5 * ((h - 18.5) / 2.0) ** 2)
            )
            if node.zone == "construction":
                if 8.0 <= h <= 19.0:
                    diurnal += 11.5
                else:
                    diurnal -= 6.0

            spike = 0.0
            wind_flag = 0
            if rng.random() < 0.07:
                spike = rng.uniform(5.0, 12.0)
                if node.zone == "park" or rng.random() < 0.5:
                    wind_flag = 1

            noise = rng.normal(0.0, 1.8)
            laeq = round(float(np.clip(base_dba + diurnal + spike + noise, 32.0, 92.0)), 2)
            lmax = round(float(laeq + rng.uniform(3.5, 11.0)), 2)
            lmin = round(float(max(30.0, laeq - rng.uniform(2.5, 6.5))), 2)
            dom_hz = float(
                rng.choice([80, 125, 250, 500])
                if node.zone in ("highway", "industrial")
                else rng.choice([250, 500, 1000, 2000])
            )
            snr_db = round(float(max(2.0, laeq - 32.0 + rng.normal(0, 1.0))), 2)

            rows.append(
                {
                    "timestamp": ts.isoformat(),
                    "hour": round(h, 2),
                    "node_id": node.node_id,
                    "zone": node.zone,
                    "x_m": node.x_m,
                    "y_m": node.y_m,
                    "laeq_raw_db": laeq,
                    "lmax_db": lmax,
                    "lmin_db": lmin,
                    "dominant_band_hz": dom_hz,
                    "wind_artifact_flag": wind_flag,
                    "snr_db": snr_db,
                }
            )
    return pd.DataFrame(rows)


def generate_labeled_training_frames(
    fs: int = 16000,
    frame_sec: float = 2.0,
    samples_per_class: int = 50,
    seed: int = 777,
    wind_cutoff_hz: float = 40.0,
    mains_hz: float = 50.0,
    mains_q: float = 30.0,
) -> Tuple[List[np.ndarray], List[str]]:
    rng = np.random.default_rng(seed)
    n = int(fs * frame_sec)
    t = np.arange(n) / fs
    frames: List[np.ndarray] = []
    labels: List[str] = []

    def _preprocess(raw: np.ndarray) -> np.ndarray:
        sig = raw + rng.standard_normal(n) * 0.0008
        if rng.random() < 0.7:
            sig = sig + _wind_artifact(rng, t, fs, strength=rng.uniform(0.008, 0.06))
        if rng.random() < 0.5:
            sig = sig + _mains_hum_50hz(t, amp=rng.uniform(0.004, 0.02))
        cleaned, _, _ = apply_denoising_and_a_weighting(
            sig,
            fs,
            wind_cutoff_hz=wind_cutoff_hz,
            mains_hz=mains_hz,
            mains_q=mains_q,
            apply_a_weight=False,
        )
        return cleaned.astype(np.float32)

    for _ in range(samples_per_class):
        bg = _colored_noise(rng, n, fs, rng.uniform(90.0, 140.0), rng.uniform(650.0, 950.0)) * rng.uniform(0.004, 0.011)
        if rng.random() < 0.4:
            idx = int(rng.uniform(0.1, frame_sec - 0.45) * fs)
            dur = int(0.35 * fs)
            tau = np.arange(dur) / fs
            chirp = np.sin(2 * np.pi * (3200 + 600 * np.sin(2 * np.pi * 12 * tau)) * tau)
            bg[idx : idx + dur] += chirp * np.hanning(dur) * rng.uniform(0.003, 0.007)
        frames.append(_preprocess(bg))
        labels.append("background")

        tr = _traffic_component(rng, t, fs, intensity=rng.uniform(0.45, 1.3)) * rng.uniform(0.020, 0.105)
        frames.append(_preprocess(tr))
        labels.append("traffic")

        cs = _traffic_component(rng, t, fs, intensity=rng.uniform(0.3, 0.6)) * rng.uniform(0.015, 0.03)
        for _ in range(int(rng.integers(4, 10))):
            idx = int(rng.uniform(0.05, frame_sec - 0.15) * fs)
            dur = int(0.08 * fs)
            tau = np.arange(dur) / fs
            imp = (
                np.sin(2 * np.pi * rng.uniform(280, 400) * tau)
                + 0.6 * np.sin(2 * np.pi * rng.uniform(800, 980) * tau)
                + 0.4 * rng.standard_normal(dur)
            ) * np.exp(-tau / 0.022)
            cs[idx : idx + dur] += imp * rng.uniform(0.12, 0.32)
        frames.append(_preprocess(cs))
        labels.append("construction")

        f0 = rng.uniform(900, 1050)
        freq = f0 + 325.0 * np.sin(2 * np.pi * rng.uniform(0.65, 1.0) * t)
        phase = 2 * np.pi * np.cumsum(freq) / fs
        sr = rng.uniform(0.035, 0.12) * np.sin(phase)
        if rng.random() < 0.5:
            sr += _traffic_component(rng, t, fs, rng.uniform(0.4, 1.1)) * rng.uniform(0.015, 0.08)
        else:
            sr += _colored_noise(rng, n, fs, 100.0, 800.0) * rng.uniform(0.005, 0.012)
        frames.append(_preprocess(sr))
        labels.append("siren")

        # 5. industrial (стабильный низкочастотный гул с гармониками 100/200 Гц)
        ind = _industrial_component(rng, t, fs, amp=rng.uniform(1.5, 3.5))
        frames.append(_preprocess(ind))
        labels.append("industrial")

    return frames, labels


def generate_all_data(
    data_dir: Path,
    fs: int = 16000,
    duration_sec: float = 30.0,
    calibration_offset_db: float = 94.0,
    sanpin_cfg: Optional[Dict] = None,
    filters_cfg: Optional[Dict] = None,
) -> None:
    data_dir = Path(data_dir)
    audio_dir = data_dir / "raw_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    nodes = build_sensor_network(sanpin_cfg=sanpin_cfg)
    nodes_path = data_dir / "nodes.json"
    with open(nodes_path, "w", encoding="utf-8") as f:
        json.dump([asdict(n) for n in nodes], f, ensure_ascii=False, indent=2)

    wind_hz = float(filters_cfg.get("wind_highpass_hz", 40.0)) if filters_cfg else 40.0
    mains_hz = float(filters_cfg.get("mains_notch_hz", 50.0)) if filters_cfg else 50.0
    mains_q = float(filters_cfg.get("mains_notch_q", 30.0)) if filters_cfg else 30.0

    audio_meta = []
    node_audio_laeq: Dict[str, float] = {}
    for idx, node in enumerate(nodes):
        sig, meta = synthesize_node_signal(
            node,
            fs=fs,
            duration_sec=duration_sec,
            calibration_offset_db=calibration_offset_db,
            seed=100 + idx,
        )
        pcm16 = np.int16(np.clip(sig, -1.0, 1.0) * 32767)
        wav_path = audio_dir / f"{node.node_id}.wav"
        wavfile.write(wav_path, fs, pcm16)
        audio_meta.append(meta)

        _, _, stats = apply_denoising_and_a_weighting(
            pcm16.astype(np.float64) / 32767.0,
            fs,
            wind_cutoff_hz=wind_hz,
            mains_hz=mains_hz,
            mains_q=mains_q,
            calibration_offset_db=calibration_offset_db,
        )
        node_audio_laeq[node.node_id] = stats["laeq_dba"]

    with open(data_dir / "audio_metadata.json", "w", encoding="utf-8") as f:
        json.dump(audio_meta, f, ensure_ascii=False, indent=2)

    df_24h = generate_24h_telemetry(nodes, node_audio_laeq=node_audio_laeq)
    df_24h.to_csv(data_dir / "telemetry_24h.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    generate_all_data(project_root / "data")
    print("Данные успешно сгенерированы в:", project_root / "data")
