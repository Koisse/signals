from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
try:
    import yaml
except ImportError:  
    yaml = None


def _load_config(cfg_path: Path) -> Dict:
    text = cfg_path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    cfg: Dict = {}
    section = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" ") and line.endswith(":"):
            section = line[:-1].strip()
            cfg[section] = {}
        elif section is not None and ":" in line:
            k, v = line.strip().split(":", 1)
            val_str = v.strip().strip('"').strip("'")
            if val_str.lower() in ("true", "false"):
                val = val_str.lower() == "true"
            else:
                try:
                    val = int(val_str) if "." not in val_str else float(val_str)
                except ValueError:
                    val = val_str
            cfg[section][k.strip()] = val
    return cfg

from src.data_generator import generate_all_data
from src.report_builder import (
    build_recommendations,
    plot_dsp_filtering_and_aed,
    plot_kalman_24h,
    plot_sanpin_and_sources,
    plot_spatial_noise_maps,
    render_lpr_html_report,
)
from src.stage01_signal_snr import analyze_signal_levels, load_wav_normalized
from src.stage02_spectrum import compute_spectral_summary
from src.stage03_filters import apply_denoising_and_a_weighting
from src.stage04_spectral_aed import detect_acoustic_events
from src.stage05_kalman import kalman_track_noise_level, summarize_kalman_smoothing
from src.stage06_ml_spatial import (
    classify_node_frames,
    compute_statistical_metrics,
    train_noise_source_classifier,
)


def compute_energy_mean_db(series_db: pd.Series | np.ndarray) -> float:
    arr = np.asarray(series_db, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    return float(10.0 * np.log10(np.mean(10.0 ** (arr / 10.0))))


def run_pipeline(project_root: Path, regenerate_data: bool = False) -> Dict:
    cfg = _load_config(project_root / "config.yaml")

    data_dir = project_root / "data"
    out_dir = project_root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    fs_cfg = int(cfg["project"]["sample_rate"])
    cal_db = float(cfg["project"]["calibration_offset_db"])
    project_name = str(cfg["project"].get("name", "Экологический мониторинг шума города"))
    wind_hz = float(cfg["filters"]["wind_highpass_hz"])
    mains_hz = float(cfg["filters"]["mains_notch_hz"])
    mains_q = float(cfg["filters"]["mains_notch_q"])
    use_a_weight = bool(cfg["filters"].get("a_weighting", True))

    if regenerate_data or not (data_dir / "nodes.json").exists():
        generate_all_data(
            data_dir,
            fs=fs_cfg,
            duration_sec=float(cfg["project"]["duration_sec"]),
            calibration_offset_db=cal_db,
            sanpin_cfg=cfg.get("sanpin"),
            filters_cfg=cfg.get("filters"),
        )

    nodes_list = json.loads((data_dir / "nodes.json").read_text(encoding="utf-8"))
    df_24h = pd.read_csv(data_dir / "telemetry_24h.csv")

    clf, ml_acc = train_noise_source_classifier(
        fs=fs_cfg,
        calibration_offset_db=cal_db,
        wind_cutoff_hz=wind_hz,
        mains_hz=mains_hz,
        mains_q=mains_q,
    )

    node_diagnostics: List[Dict] = []
    demo_payload = None

    for node in nodes_list:
        nid = node["node_id"]
        wav_path = data_dir / "raw_audio" / f"{nid}.wav"
        fs, raw_sig = load_wav_normalized(wav_path)
        cleaned_sig, a_sig, s3 = apply_denoising_and_a_weighting(
            raw_sig,
            fs,
            wind_cutoff_hz=wind_hz,
            mains_hz=mains_hz,
            mains_q=mains_q,
            calibration_offset_db=cal_db,
            apply_a_weight=use_a_weight,
        )
        s1_raw = analyze_signal_levels(
            raw_sig, fs, calibration_offset_db=cal_db, limit_db=float(node["day_limit_dba"])
        )
        s1_a = analyze_signal_levels(
            a_sig, fs, calibration_offset_db=cal_db, limit_db=float(node["day_limit_dba"])
        )
        s2 = compute_spectral_summary(raw_sig, fs, calibration_offset_db=cal_db)
        s4 = detect_acoustic_events(a_sig, fs, calibration_offset_db=cal_db)
        ml_res = classify_node_frames(clf, cleaned_sig, fs, calibration_offset_db=cal_db)
        stat_metrics = compute_statistical_metrics(s4["env_dba"])

        if nid == "ESP_01":
            demo_payload = (raw_sig, cleaned_sig, a_sig, fs, s4, f"{nid} ({node['name']})")

        node_diagnostics.append(
            {
                "node_id": nid,
                "name": node["name"],
                "zone": node["zone"],
                "x_m": node["x_m"],
                "y_m": node["y_m"],
                "lat": node["lat"],
                "lon": node["lon"],
                "day_limit_dba": node["day_limit_dba"],
                "night_limit_dba": node["night_limit_dba"],
                "leq_raw_db": s1_raw["leq_raw_db"],
                "mean_snr_db": s1_a["mean_snr_db"],
                "spectral_centroid_hz": s2["spectral_centroid_hz"],
                "wind_sub40hz_ratio": s2["wind_sub40hz_ratio"],
                "third_octave_db": s2["third_octave_db"],
                "laeq_dba": s3["laeq_dba"],
                "interference_attenuation_db": s3["interference_attenuation_db"],
                "aed_events_count": s4["n_events"],
                "dominant_source": ml_res["dominant_source"],
                "source_distribution": ml_res["distribution"],
                **stat_metrics,
            }
        )

    q_val = float(cfg["kalman"]["process_noise_q"])
    r_val = float(cfg["kalman"]["measurement_noise_r"])
    df_24h["laeq_kalman_dba"] = 0.0
    df_24h["kalman_rate"] = 0.0
    df_24h["kalman_outlier"] = False
    jitter_reductions = []

    for nid, grp in df_24h.groupby("node_id"):
        idx = grp.sort_values("hour").index
        raw_series = df_24h.loc[idx, "laeq_raw_db"].to_numpy()
        k_lvl, k_rate, k_out = kalman_track_noise_level(
            raw_series, dt=1.0, process_noise_q=q_val, measurement_noise_r=r_val
        )
        df_24h.loc[idx, "laeq_kalman_dba"] = np.round(k_lvl, 2)
        df_24h.loc[idx, "kalman_rate"] = np.round(k_rate, 3)
        df_24h.loc[idx, "kalman_outlier"] = k_out
        k_stat = summarize_kalman_smoothing(raw_series, k_lvl, k_out)
        jitter_reductions.append(k_stat["jitter_reduction_pct"])

    df_24h.to_csv(out_dir / "telemetry_24h_kalman.csv", index=False, encoding="utf-8")

    day_start = int(cfg["sanpin"]["day_start_hour"])
    night_start = int(cfg["sanpin"]["night_start_hour"])
    is_day = (df_24h["hour"] >= day_start) & (df_24h["hour"] < night_start)

    day_means = (
        df_24h[is_day].groupby("node_id")["laeq_kalman_dba"].apply(compute_energy_mean_db).round(2).to_dict()
    )
    night_means = (
        df_24h[~is_day].groupby("node_id")["laeq_kalman_dba"].apply(compute_energy_mean_db).round(2).to_dict()
    )

    for nd in node_diagnostics:
        nid = nd["node_id"]
        d_mean = float(day_means.get(nid, nd["laeq_dba"]))
        n_mean = float(night_means.get(nid, nd["laeq_dba"]))
        nd["day_mean_dba"] = d_mean
        nd["night_mean_dba"] = n_mean
        nd["day_exceed"] = d_mean > float(nd["day_limit_dba"])
        nd["night_exceed"] = n_mean > float(nd["night_limit_dba"])

    df_summary = pd.DataFrame(node_diagnostics)

    fig_paths = {
        "dsp": out_dir / "fig1_dsp_filtering_demo.png",
        "kalman": out_dir / "fig2_kalman_24h_dynamics.png",
        "map": out_dir / "fig3_noise_map_day_night.png",
        "sanpin": out_dir / "fig4_ml_sources_sanpin.png",
    }
    if demo_payload is not None:
        plot_dsp_filtering_and_aed(*demo_payload, out_path=fig_paths["dsp"])
    plot_kalman_24h(df_24h, out_path=fig_paths["kalman"])
    plot_spatial_noise_maps(
        df_summary,
        out_path=fig_paths["map"],
        grid_res=int(cfg["spatial"]["grid_resolution"]),
        idw_power=float(cfg["spatial"].get("idw_power", 2.0)),
    )
    plot_sanpin_and_sources(df_summary, out_path=fig_paths["sanpin"])

    kpi = {
        "total_nodes": len(df_summary),
        "day_exceed_count": int(df_summary["day_exceed"].sum()),
        "night_exceed_count": int(df_summary["night_exceed"].sum()),
        "ml_accuracy": ml_acc,
        "mean_jitter_reduction": round(float(np.mean(jitter_reductions)), 1),
    }

    summary_payload = {
        "kpi": kpi,
        "recommendations": build_recommendations(df_summary),
        "nodes": node_diagnostics,
    }
    (out_dir / "summary_for_lpr.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    render_lpr_html_report(
        df_summary,
        kpi,
        fig_paths,
        out_dir / "noise_report_lpr.html",
        project_name=project_name,
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвейер мониторинга городского шума")
    parser.add_argument("--regenerate", action="store_true", help="Перегенерировать синтетические данные")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    res = run_pipeline(root, regenerate_data=args.regenerate)
    print("Готово! KPI:", json.dumps(res["kpi"], ensure_ascii=False))
    print("Отчёт для ЛПР:", root / "output" / "noise_report_lpr.html")


if __name__ == "__main__":
    main()
