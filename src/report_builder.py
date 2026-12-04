"""Генератор визуализаций и итогового HTML-отчёта."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from jinja2 import Template

from src.stage02_spectrum import compute_fft_spectrum
from src.stage06_ml_spatial import idw_spatial_grid


def _img_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def plot_dsp_filtering_and_aed(
    raw_sig: np.ndarray,
    cleaned_sig: np.ndarray,
    a_sig: np.ndarray,
    fs: int,
    aed_res: Dict,
    node_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), constrained_layout=True)

    f_raw, s_raw = compute_fft_spectrum(raw_sig, fs)
    f_cln, s_cln = compute_fft_spectrum(cleaned_sig, fs)
    f_a, s_a = compute_fft_spectrum(a_sig, fs)

    ax = axes[0]
    ax.semilogx(f_raw[1:], s_raw[1:], label="Сырой сигнал (ветер + 50 Гц)", alpha=0.65, color="#94a3b8")
    ax.semilogx(f_cln[1:], s_cln[1:], label="После ФВЧ 40 Гц + Notch 50 Гц", alpha=0.85, color="#0284c7")
    ax.semilogx(f_a[1:], s_a[1:], label="После A-взвешивания (IEC 61672)", alpha=0.9, color="#dc2626")
    ax.axvline(40, color="#64748b", linestyle="--", linewidth=1, label="Срез ветра 40 Гц")
    ax.axvline(50, color="#f59e0b", linestyle=":", linewidth=1.2, label="Наводка 50 Гц")
    ax.set_xlim(15, 7500)
    ax.set_ylim(-110, -10)
    ax.set_title(f"Спектральная очистка и A-взвешивание — {node_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Частота (Гц)")
    ax.set_ylabel("Уровень (дБ)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)

    ax2 = axes[1]
    times = aed_res["times"]
    env_dba = aed_res["env_dba"]
    ax2.plot(times, env_dba, color="#0f172a", linewidth=1.3, label="Уровень L_AF(t), дБА")
    ax2.axhline(aed_res["background_l90_dba"], color="#16a34a", linestyle="--", label=f"Фон L90 = {aed_res['background_l90_dba']} дБА")
    ax2.axhline(aed_res["threshold_dba"], color="#ea580c", linestyle=":", label=f"Порог AED = {aed_res['threshold_dba']} дБА")

    for ev in aed_res["events"]:
        color = "#ef4444" if ev["event_type"] == "impulse_or_siren" else "#f59e0b"
        ax2.axvspan(ev["t_start"], ev["t_end"], color=color, alpha=0.22)

    ax2.set_title(f"Детектор акустических событий (AED): обнаружено событий = {aed_res['n_events']}", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Время (сек)")
    ax2.set_ylabel("Уровень (дБА)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_kalman_24h(df_24h: pd.DataFrame, out_path: Path) -> None:
    target_nodes = [
        ("ESP_01", "Магистраль (ESP_01)", "#dc2626", 65.0),
        ("ESP_09", "Стройка (ESP_09)", "#d97706", 55.0),
        ("ESP_04", "Жилой двор (ESP_04)", "#2563eb", 55.0),
        ("ESP_07", "Городской парк (ESP_07)", "#16a34a", 50.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True)
    for ax, (nid, title, col, day_lim) in zip(axes.flat, target_nodes):
        sub = df_24h[df_24h["node_id"] == nid].sort_values("hour")
        ax.plot(sub["hour"], sub["laeq_raw_db"], color="#94a3b8", linewidth=1.0, alpha=0.7, label="Сырой замер")
        ax.plot(sub["hour"], sub["laeq_kalman_dba"], color=col, linewidth=2.0, label="Фильтр Калмана")
        out_pts = sub[sub["kalman_outlier"]]
        if not out_pts.empty:
            ax.scatter(out_pts["hour"], out_pts["laeq_raw_db"], color="#ef4444", s=24, zorder=5, label="Подавленный выброс")
        ax.axhline(day_lim, color="#334155", linestyle="--", linewidth=1.0, label=f"СанПиН день ({day_lim} дБА)")
        ax.axvspan(0, 7, color="#e2e8f0", alpha=0.35)
        ax.axvspan(23, 24, color="#e2e8f0", alpha=0.35)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(0, 24)
        ax.set_ylim(34, 88)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7.5)

    fig.supxlabel("Время суток (часы)", fontsize=10.5)
    fig.supylabel("Уровень шума (дБА)", fontsize=10.5)
    fig.suptitle("Суточный мониторинг и сглаживание фильтром Калмана (Лекция 12)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_spatial_noise_maps(
    node_summary: pd.DataFrame,
    out_path: Path,
    grid_res: int = 80,
    idw_power: float = 2.0,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    x_pts = node_summary["x_m"].to_numpy()
    y_pts = node_summary["y_m"].to_numpy()
    shared_levels = np.linspace(35.0, 79.0, 23)

    for ax, col_name, title in [
        (axes[0], "day_mean_dba", "Дневная карта шума (07:00–23:00)"),
        (axes[1], "night_mean_dba", "Ночная карта шума (23:00–07:00)"),
    ]:
        vals = node_summary[col_name].to_numpy()
        gx, gy, gz = idw_spatial_grid(x_pts, y_pts, vals, resolution=grid_res, power=idw_power)
        im = ax.contourf(gx, gy, gz, levels=shared_levels, cmap="RdYlGn_r", extend="both")
        cs = ax.contour(gx, gy, gz, levels=[45, 55, 65], colors=["#0f172a"], linewidths=0.9, linestyles="--")
        ax.clabel(cs, fmt="%d дБА", fontsize=8)

        exceed_col = "day_exceed" if "day" in col_name else "night_exceed"
        for _, row in node_summary.iterrows():
            is_exc = bool(row[exceed_col])
            marker_col = "#dc2626" if is_exc else "#0f172a"
            ax.scatter(row["x_m"], row["y_m"], s=75, c="white", edgecolors=marker_col, linewidths=2.2, zorder=5)
            ax.annotate(
                f"{row['node_id']}\n{row[col_name]:.1f}",
                (row["x_m"], row["y_m"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.2,
                fontweight="bold" if is_exc else "normal",
                color="#7f1d1d" if is_exc else "#0f172a",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"),
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Координата X (метры)")
        ax.set_ylabel("Координата Y (метры)")
        fig.colorbar(im, ax=ax, label="Уровень шума, дБА")

    fig.suptitle("Пространственная карта шумовой нагрузки (IDW-интерполяция сети датчиков)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sanpin_and_sources(node_summary: pd.DataFrame, out_path: Path) -> None:
    df_s = node_summary.sort_values("day_mean_dba", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 5.2), constrained_layout=True)

    y_pos = np.arange(len(df_s))
    colors = ["#dc2626" if exc else "#16a34a" for exc in df_s["day_exceed"]]
    ax.barh(y_pos, df_s["day_mean_dba"], color=colors, alpha=0.85, height=0.6)
    limit_handle = ax.scatter(
        df_s["day_limit_dba"], y_pos, color="#0f172a", marker="|", s=180, linewidths=2.5, zorder=5
    )

    for i, (_, row) in enumerate(df_s.iterrows()):
        ax.text(
            row["day_mean_dba"] + 0.6,
            i,
            f"{row['day_mean_dba']:.1f} дБА [{row['dominant_source']}]",
            va="center",
            fontsize=8.5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['node_id']} — {r['name']}" for _, r in df_s.iterrows()], fontsize=8.5)
    ax.set_xlim(30, 92)
    ax.set_xlabel("Эквивалентный уровень звука L_Aeq, дБА")
    ax.set_title("Соответствие нормативам СанПиН 1.2.3685-21 и доминирующий источник (ML)", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    legend_handles = [
        Patch(facecolor="#dc2626", alpha=0.85, label="Превышение норматива (день)"),
        Patch(facecolor="#16a34a", alpha=0.85, label="В пределах нормы (день)"),
        limit_handle,
    ]
    ax.legend(
        handles=legend_handles,
        labels=["Превышение норматива (день)", "В пределах нормы (день)", "Норматив СанПиН (день)"],
        loc="lower right",
        fontsize=8.5,
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Отчёт для ЛПР: {{ project_name }}</title>
  <style>
    body { font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
    .header { background: #0f172a; color: white; padding: 24px 36px; }
    .header h1 { margin: 0 0 6px 0; font-size: 24px; }
    .header p { margin: 0; color: #cbd5e1; font-size: 14px; }
    .container { max-width: 1240px; margin: 24px auto; padding: 0 20px 40px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .kpi { background: white; border-radius: 10px; padding: 16px 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); border-left: 4px solid #0284c7; }
    .kpi.warn { border-left-color: #dc2626; }
    .kpi.ok { border-left-color: #16a34a; }
    .kpi .label { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.4px; }
    .kpi .val { font-size: 26px; font-weight: 700; margin-top: 6px; }
    .card { background: white; border-radius: 10px; padding: 20px 24px; margin-bottom: 24px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }
    .card h2 { margin-top: 0; font-size: 18px; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; }
    img { width: 100%; height: auto; border-radius: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 9px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }
    th { background: #f1f5f9; font-weight: 600; }
    .badge { padding: 3px 8px; border-radius: 12px; font-size: 11px; font-weight: 600; display: inline-block; }
    .badge-ok { background: #dcfce7; color: #166534; }
    .badge-bad { background: #fee2e2; color: #991b1b; }
    .rec-list li { margin-bottom: 8px; line-height: 1.5; }
  </style>
</head>
<body>
  <div class="header">
    <h1>{{ project_name }}</h1>
    <p>Аналитический отчёт и карта шумовой нагрузки для ЛПР • Автоматическая сборка без ручной вёрстки</p>
  </div>
  <div class="container">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Активных узлов мониторинга</div>
        <div class="val">{{ kpi.total_nodes }}</div>
      </div>
      <div class="kpi warn">
        <div class="label">Превышений СанПиН (день / ночь)</div>
        <div class="val">{{ kpi.day_exceed_count }} / {{ kpi.night_exceed_count }}</div>
      </div>
      <div class="kpi ok">
        <div class="label">Точность ML-классификатора</div>
        <div class="val">{{ (kpi.ml_accuracy * 100) | round(1) }}%</div>
      </div>
      <div class="kpi">
        <div class="label">Снижение джиттера (Калман)</div>
        <div class="val">{{ kpi.mean_jitter_reduction }}%</div>
      </div>
    </div>

    <div class="card">
      <h2>1. Карта шумовой нагрузки (День / Ночь)</h2>
      <img src="data:image/png;base64,{{ img_map }}" alt="Карта шума" />
    </div>

    <div class="card">
      <h2>2. Рекомендации для градостроительных решений (ЛПР)</h2>
      <ul class="rec-list">
        {% for rec in recommendations %}
        <li>{{ rec }}</li>
        {% endfor %}
      </ul>
    </div>

    <div class="card">
      <h2>3. Сводная таблица по узлам сети мониторинга</h2>
      <table>
        <thead>
          <tr>
            <th>Узел</th>
            <th>Локация</th>
            <th>Зона</th>
            <th>L_Aeq аудио (дБА)</th>
            <th>День L_Aeq (лимит)</th>
            <th>Ночь L_Aeq (лимит)</th>
            <th>Источник (ML)</th>
            <th>L90 / L10</th>
            <th>Статус СанПиН</th>
          </tr>
        </thead>
        <tbody>
          {% for row in nodes %}
          <tr>
            <td><strong>{{ row.node_id }}</strong></td>
            <td>{{ row.name }}</td>
            <td>{{ row.zone }}</td>
            <td>{{ row.laeq_dba }}</td>
            <td>{{ row.day_mean_dba }} ({{ row.day_limit_dba }})</td>
            <td>{{ row.night_mean_dba }} ({{ row.night_limit_dba }})</td>
            <td>{{ row.dominant_source }}</td>
            <td>{{ row.L90 }} / {{ row.L10 }}</td>
            <td>
              {% if row.day_exceed or row.night_exceed %}
                <span class="badge badge-bad">ПРЕВЫШЕНИЕ</span>
              {% else %}
                <span class="badge badge-ok">НОРМА</span>
              {% endif %}
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>4. Контроль нормативов и классификация источников</h2>
      <img src="data:image/png;base64,{{ img_sanpin }}" alt="СанПиН и ML" />
    </div>

    <div class="card">
      <h2>5. Суточная динамика и фильтрация Калмана (Лекция 12)</h2>
      <img src="data:image/png;base64,{{ img_kalman }}" alt="Калман 24ч" />
    </div>

    <div class="card">
      <h2>6. Демонстрация ЦОС: спектры, A-взвешивание и детектор событий (Лекции 3–11)</h2>
      <img src="data:image/png;base64,{{ img_dsp }}" alt="ЦОС и AED" />
    </div>
  </div>
</body>
</html>
"""


def build_recommendations(node_summary: pd.DataFrame) -> List[str]:
    recs: List[str] = []
    high_nodes = node_summary[node_summary["day_exceed"] | node_summary["night_exceed"]]
    for _, r in high_nodes.iterrows():
        excess = max(r["day_mean_dba"] - r["day_limit_dba"], r["night_mean_dba"] - r["night_limit_dba"])
        if r["zone"] == "highway":
            recs.append(
                f"<strong>{r['node_id']} ({r['name']})</strong>: превышение на +{excess:.1f} дБА (источник: {r['dominant_source']}). "
                "Рекомендуется установка акустических экранов вдоль полосы отвода и снижение ночного скоростного режима до 50 км/ч."
            )
        elif r["zone"] == "construction":
            recs.append(
                f"<strong>{r['node_id']} ({r['name']})</strong>: превышение на +{excess:.1f} дБА (источник: {r['dominant_source']}). "
                "Рекомендуется предписание застройщику: жёсткий запрет ударных работ в 23:00–07:00 и монтаж мобильных шумозащитных кожухов."
            )
        elif r["zone"] in ("school", "residential"):
            recs.append(
                f"<strong>{r['node_id']} ({r['name']})</strong>: социально значимая зона с превышением +{excess:.1f} дБА (источник: {r['dominant_source']}). "
                "Рекомендуется организация буферного озеленения и перенаправление грузового транзита."
            )
        else:
            recs.append(
                f"<strong>{r['node_id']} ({r['name']})</strong>: превышение на +{excess:.1f} дБА (источник: {r['dominant_source']}). Требуется выездная проверка источника."
            )

    if not recs:
        recs.append("На всех контролируемых узлах города уровни шума укладываются в нормативы СанПиН 1.2.3685-21.")
    return recs


def render_lpr_html_report(
    node_summary: pd.DataFrame,
    kpi: Dict,
    fig_paths: Dict[str, Path],
    out_html: Path,
    project_name: str = "Экологический мониторинг шума города",
) -> None:
    """Собирает итоговый автономный HTML-отчёт для ЛПР."""
    template = Template(HTML_TEMPLATE)
    html = template.render(
        project_name=project_name,
        kpi=kpi,
        nodes=node_summary.to_dict(orient="records"),
        recommendations=build_recommendations(node_summary),
        img_map=_img_to_base64(fig_paths["map"]),
        img_sanpin=_img_to_base64(fig_paths["sanpin"]),
        img_kalman=_img_to_base64(fig_paths["kalman"]),
        img_dsp=_img_to_base64(fig_paths["dsp"]),
    )
    out_html.write_text(html, encoding="utf-8")
