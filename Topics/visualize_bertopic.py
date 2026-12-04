"""Generación de las dos visualizaciones oficiales de BERTopic (Etapa III, Tarea B).

Configuración seleccionada: BT01 (min_cluster_size=10, min_samples=5).
Justificación: BT01 y BT02 producen la misma partición de 5 tópicos (0 outliers),
las mismas representaciones de 10 palabras y métricas idénticas (C_v=0.6785,
NPMI=0.0819, diversidad=0.9200); se visualiza BT01 como configuración base.

Salidas en Topics/figures/:
  - bt01_intertopic_distance_map.html  (Plotly interactivo oficial de BERTopic)
  - bt01_intertopic_distance_map.png   (Figura estática para reporte PDF y README)
  - bt01_topic_barchart.html           (Plotly interactivo oficial de BERTopic)
  - bt01_topic_barchart.png            (Figura estática para reporte PDF y README)

Ejecución:
  python Topics/visualize_bertopic.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bertopic import BERTopic

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "Topics" / "models"
TOPICS_TSV = ROOT / "Topics" / "TSV"
FIGURES_DIR = ROOT / "Topics" / "figures"

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def load_topic_names(model_name: str) -> dict[int, str]:
    """Lee nombres manuales desde topic_representations.tsv si existen."""
    reps = pd.read_csv(TOPICS_TSV / "topic_representations.tsv", sep="\t")
    sub = reps[reps["model"] == model_name]
    if "topic_name" in sub.columns:
        return {int(r.topic_id): str(r.topic_name) for r in sub.itertuples(index=False)}
    return {}


def save_distance_map_png(fig_plotly, topic_ids: list[int], topic_names: dict[int, str], out_path: Path) -> None:
    """Renderiza en PNG el mapa intertópico usando las coordenadas exactas de BERTopic."""
    trace = fig_plotly.data[0]
    xs = np.asarray(trace.x, dtype=float)
    ys = np.asarray(trace.y, dtype=float)
    sizes = np.asarray(trace.marker.size, dtype=float)

    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=220)
    cx, cy = float(xs.mean()), float(ys.mean())
    ax.axvline(cx, color="#cccccc", linestyle="--", linewidth=0.9, zorder=1)
    ax.axhline(cy, color="#cccccc", linestyle="--", linewidth=0.9, zorder=1)

    span_x = max(1.0, float(xs.max() - xs.min()))
    span_y = max(1.0, float(ys.max() - ys.min()))

    # Ubicar cada etiqueta hacia afuera del centroide, alternando direcciones cuando hay cercanía.
    order = np.argsort(ys)
    placed_boxes: list[tuple[float, float]] = []

    for idx, (tid, x, y, count) in enumerate(zip(topic_ids, xs, ys, sizes)):
        color = PALETTE[idx % len(PALETTE)]
        bubble_area = (count / max(sizes)) * 2200.0 + 400.0
        ax.scatter(
            x,
            y,
            s=bubble_area,
            color=color,
            alpha=0.55,
            edgecolors=color,
            linewidths=1.8,
            zorder=3,
        )

    ax.set_xlim(xs.min() - 0.28 * span_x, xs.max() + 0.28 * span_x)
    ax.set_ylim(ys.min() - 0.30 * span_y, ys.max() + 0.30 * span_y)
    ax.set_title("Mapa Intertópico — BERTopic BT01 (UMAP sobre embeddings c-TF-IDF)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Dimensión UMAP 1")
    ax.set_ylabel("Dimensión UMAP 2")
    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()

    # Colocar anotaciones verificando colisiones reales en píxeles contra burbujas y cajas previas.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bubble_pts = [ax.transData.transform((float(x), float(y))) for x, y in zip(xs, ys)]
    placed_bboxes = []

    above_offsets = [
        (0, 56), (75, 46), (-75, 46), (0, -56), (0, 88), (0, -88),
        (115, 0), (-115, 0), (105, 68), (-105, 68), (105, -68), (-105, -68),
    ]
    below_offsets = [
        (0, -56), (75, -46), (-75, -46), (0, 56), (0, -88), (0, 88),
        (115, 0), (-115, 0), (105, -68), (-105, -68), (105, 68), (-105, 68),
    ]

    axes_bbox = ax.get_window_extent(renderer=renderer)
    for idx in np.argsort(ys):
        tid = topic_ids[idx]
        x, y, count = float(xs[idx]), float(ys[idx]), float(sizes[idx])
        color = PALETTE[idx % len(PALETTE)]
        short_name = topic_names.get(tid, f"Tópico {tid}")
        label = f"T{tid} ({int(count)} pasajes)\n{short_name}"
        candidate_offsets = above_offsets if y >= cy else below_offsets

        chosen_ann = None
        for ox, oy in candidate_offsets:
            ann = ax.annotate(
                label,
                (x, y),
                xytext=(ox, oy),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=color, alpha=0.95),
                arrowprops=dict(arrowstyle="-", color=color, lw=1.0, shrinkA=2, shrinkB=16),
                zorder=4,
            )
            fig.canvas.draw()
            bb = ann.get_window_extent(renderer=renderer).padded(6)
            inside = (
                bb.x0 >= axes_bbox.x0 + 4 and bb.x1 <= axes_bbox.x1 - 4
                and bb.y0 >= axes_bbox.y0 + 4 and bb.y1 <= axes_bbox.y1 - 4
            )
            hits_prev = any(bb.overlaps(prev) for prev in placed_bboxes)
            hits_bubble = any(
                (bb.x0 - 36 <= bx <= bb.x1 + 36) and (bb.y0 - 36 <= by <= bb.y1 + 36)
                for bx, by in bubble_pts
            )
            if inside and not hits_prev and not hits_bubble:
                chosen_ann = ann
                placed_bboxes.append(bb)
                break
            ann.remove()

        if chosen_ann is None:
            ox, oy = candidate_offsets[0]
            ann = ax.annotate(
                label,
                (x, y),
                xytext=(ox, oy),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=color, alpha=0.95),
                arrowprops=dict(arrowstyle="-", color=color, lw=1.0, shrinkA=2, shrinkB=16),
                zorder=4,
            )
            fig.canvas.draw()
            placed_bboxes.append(ann.get_window_extent(renderer=renderer).padded(6))

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_barchart_png(
    topic_model: BERTopic,
    topic_ids: list[int],
    topic_names: dict[int, str],
    out_path: Path,
    n_words: int = 10,
) -> None:
    """Renderiza en PNG las barras de puntuación c-TF-IDF por tópico."""
    n_topics = len(topic_ids)
    cols = 3 if n_topics > 2 else n_topics
    rows = int(np.ceil(n_topics / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 4.3 * rows), dpi=220)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, tid in enumerate(topic_ids):
        ax = axes_flat[idx]
        word_scores = (topic_model.get_topic(tid) or [])[:n_words]
        words = [w for w, _ in word_scores][::-1]
        scores = [float(s) for _, s in word_scores][::-1]
        color = PALETTE[idx % len(PALETTE)]

        ax.barh(words, scores, color=color, alpha=0.82, edgecolor=color)
        title_name = topic_names.get(tid, f"Tópico {tid}")
        ax.set_title(f"T{tid}: {title_name}", fontsize=8.8, fontweight="bold", pad=6)
        ax.set_xlabel("Score c-TF-IDF", fontsize=8.5)
        ax.tick_params(axis="both", labelsize=8.5)
        ax.grid(axis="x", linestyle=":", alpha=0.4)

    for j in range(n_topics, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Top-10 palabras representativas por tópico (c-TF-IDF) — BERTopic BT01", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_visualizations(model_name: str = "BT01") -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / model_name
    topic_model = BERTopic.load(str(model_path))

    topic_info = topic_model.get_topic_info()
    topic_ids = sorted(int(t) for t in topic_info["Topic"].tolist() if int(t) != -1)
    num_topics = len(topic_ids)
    topic_names = load_topic_names(model_name)

    if num_topics == 0:
        print(f"[{model_name}] Resultado degenerado: 0 tópicos descubiertos (solo outliers). Se omiten gráficas.")
        return

    if num_topics >= 2:
        fig_topics = topic_model.visualize_topics()
        html_dist = FIGURES_DIR / f"{model_name.lower()}_intertopic_distance_map.html"
        png_dist = FIGURES_DIR / f"{model_name.lower()}_intertopic_distance_map.png"
        fig_topics.write_html(str(html_dist))
        save_distance_map_png(fig_topics, topic_ids, topic_names, png_dist)
        print(f"Mapa intertópico guardado: {html_dist} y {png_dist}")
    else:
        print(f"[{model_name}] Solo {num_topics} tópico descubierto; se omite el mapa intertópico.")

    fig_bar = topic_model.visualize_barchart(top_n_topics=min(8, num_topics), n_words=10)
    html_bar = FIGURES_DIR / f"{model_name.lower()}_topic_barchart.html"
    png_bar = FIGURES_DIR / f"{model_name.lower()}_topic_barchart.png"
    fig_bar.write_html(str(html_bar))
    save_barchart_png(topic_model, topic_ids, topic_names, png_bar, n_words=10)
    print(f"Gráfica de barras guardada: {html_bar} y {png_bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera visualizaciones de BERTopic")
    parser.add_argument("--model", default="BT01", choices=["BT01", "BT02"], help="Configuración a visualizar")
    args = parser.parse_args()
    generate_visualizations(args.model)


if __name__ == "__main__":
    main()
