# Este script ejecuta la Parte 1 (Tarea B, BERTopic) de la Etapa III.
# Carga el corpus crudo y los embeddings BGE-M3 ya generados (sin recalcularlos),
# valida su integridad con el mismo patrón de SemanticRetriever y entrena dos
# configuraciones BERTopic (BT01/BT02) cambiando solo min_cluster_size.
# Exporta asignaciones, representaciones y metadatos en Topics/TSV/.

from __future__ import annotations

import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from spacy.lang.es.stop_words import STOP_WORDS
from umap import UMAP

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "literature_raw_corpus.tsv"
SEMANTIC_TSV = ROOT / "Semantic" / "TSV"
PASSAGES_RESULTS = ROOT / "Passages" / "TSV" / "Results"
OUTPUT_DIR = ROOT / "Topics" / "TSV"
MODELS_DIR = ROOT / "Topics" / "models"

# Semilla fija para reproducibilidad (mismo valor usado en la generación de embeddings).
SEED = 42


def set_seeds(seed: int) -> None:
    # Fija semillas de Python y NumPy; UMAP recibe random_state explícito más abajo.
    random.seed(seed)
    np.random.seed(seed)


def load_and_validate() -> tuple[pd.DataFrame, np.ndarray, list[str], str, dict]:
    # Carga corpus y embeddings, y valida integridad/correspondencia como SemanticRetriever.
    df = pd.read_csv(CORPUS, sep="\t")

    with np.load(SEMANTIC_TSV / "document_embeddings.npz", allow_pickle=False) as data:
        embeddings = data["embeddings"]
        document_ids = data["document_ids"]
        checkpoint = str(data["checkpoint"].item())

    metadata = json.loads((SEMANTIC_TSV / "embeddings_metadata.json").read_text(encoding="utf-8"))

    corpus_hash = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    assert corpus_hash == metadata["corpus_sha256"], "El hash del corpus no coincide con embeddings_metadata.json"
    assert checkpoint == metadata["checkpoint"], "El checkpoint no coincide con la metadata"
    assert np.array_equal(document_ids, df["fragment_id"].to_numpy()), "document_ids no coincide con fragment_id del corpus"
    assert embeddings.shape == (500, 1024), f"Shape inesperado de embeddings: {embeddings.shape}"
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5), "Los embeddings no están normalizados L2"

    return df, embeddings, document_ids.astype(str).tolist(), checkpoint, metadata


def build_model(min_cluster_size: int) -> BERTopic:
    # Reducción dimensional y clustering con los hiperparámetros fijados por la consigna.
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=SEED,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=5,
        metric="euclidean",
        prediction_data=True,
    )

    # Se usan stopwords en español de spaCy (lista estática) sin cargar el modelo de spaCy,
    # para mantener el preprocesamiento ligero y determinista.
    vectorizer_model = CountVectorizer(
        stop_words=sorted(STOP_WORDS),
        ngram_range=(1, 1),
    )

    return BERTopic(
        language="multilingual",
        embedding_model=None,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=10,
        verbose=False,
    )


def representative_doc_ids(topic_model: BERTopic, docs: list[str], doc_ids: list[str], topic_id: int, n: int = 3) -> list[str]:
    # Obtiene documentos representativos del tópico y los mapea a fragment_id.
    # Se usa get_representative_docs; si faltan, se completa con documentos del tópico en orden.
    rep_docs = topic_model.get_representative_docs(topic_id) or []
    chosen: list[str] = []
    seen: set[str] = set()

    # Índice texto -> ids (por si hubiera textos repetidos, se consume en orden).
    text_to_ids: dict[str, list[str]] = {}
    for text, doc_id in zip(docs, doc_ids):
        text_to_ids.setdefault(text, []).append(doc_id)

    for text in rep_docs:
        for doc_id in text_to_ids.get(text, []):
            if doc_id not in seen:
                chosen.append(doc_id)
                seen.add(doc_id)
                break
        if len(chosen) >= n:
            return chosen[:n]

    # Respaldo: primeros documentos asignados al tópico (mantiene determinismo por orden del corpus).
    doc_info = topic_model.get_document_info(docs)
    for doc_id, tid in zip(doc_ids, doc_info["Topic"].tolist()):
        if tid == topic_id and doc_id not in seen:
            chosen.append(doc_id)
            seen.add(doc_id)
        if len(chosen) >= n:
            break
    return chosen[:n]


def run_experiment(model_name: str, min_cluster_size: int, docs: list[str], embeddings: np.ndarray, doc_ids: list[str]) -> dict:
    set_seeds(SEED)
    topic_model = build_model(min_cluster_size)

    start = time.perf_counter()
    topics, _ = topic_model.fit_transform(docs, embeddings)
    duration = time.perf_counter() - start

    topics = list(map(int, topics))
    n_docs = len(topics)
    n_outliers = sum(1 for t in topics if t == -1)
    outlier_rate = n_outliers / n_docs
    topic_ids = sorted(t for t in set(topics) if t != -1)

    # Verificación: cada tópico no outlier debe tener exactamente 10 palabras.
    representations: list[dict] = []
    for topic_id in topic_ids:
        words = topic_model.get_topic(topic_id) or []
        assert len(words) == 10, f"{model_name} tópico {topic_id} tiene {len(words)} palabras, se esperaban 10"
        keywords = " | ".join(word for word, _score in words)
        representations.append({"model": model_name, "topic_id": topic_id, "keywords": keywords})

    assignments = [
        {"document_id": doc_id, "model": model_name, "topic_id": topic_id}
        for doc_id, topic_id in zip(doc_ids, topics)
    ]

    representative_rows = [
        {
            "model": model_name,
            "topic_id": topic_id,
            "document_ids": ", ".join(representative_doc_ids(topic_model, docs, doc_ids, topic_id, n=3)),
        }
        for topic_id in topic_ids
    ]

    # Guarda el modelo para reutilizarlo (gráficas/inspección) sin reentrenar.
    model_path = MODELS_DIR / model_name
    save_error = None
    try:
        # BERTopic 0.16: safetensors es el formato recomendado cuando no hay embedding_model.
        topic_model.save(str(model_path), serialization="safetensors", save_ctfidf=True)
        saved_as = "safetensors"
    except Exception as exc:  # fallback explícito a pickle si safetensors no está disponible
        save_error = str(exc)
        topic_model.save(str(model_path), serialization="pickle", save_ctfidf=True)
        saved_as = "pickle"

    print(f"[{model_name}] min_cluster_size={min_cluster_size}")
    print(f"  tópicos (sin -1): {len(topic_ids)}")
    print(f"  outliers: {n_outliers}/{n_docs} ({outlier_rate:.2%})")
    print(f"  duración: {duration:.2f}s")
    print(f"  modelo guardado: {model_path} ({saved_as})")
    if save_error:
        print(f"  aviso: safetensors no disponible, se usó pickle ({save_error})")

    return {
        "model_name": model_name,
        "min_cluster_size": min_cluster_size,
        "n_topics": len(topic_ids),
        "n_outliers": n_outliers,
        "outlier_rate": outlier_rate,
        "duration_seconds": round(duration, 4),
        "assignments": assignments,
        "representations": representations,
        "representative_rows": representative_rows,
        "saved_as": saved_as,
    }


def load_baseline_representations() -> list[dict]:
    # Incluye LDA/NMF de la Etapa II (configuración selected=yes) sin modificar sus palabras.
    experiments = pd.read_csv(PASSAGES_RESULTS / "experiments.tsv", sep="\t")
    selected = experiments[experiments["selected"].astype(str).str.lower() == "yes"]

    rows: list[dict] = []
    for method, model_name, filename in [("LDA", "LDA", "lda/topic_words.tsv"), ("NMF", "NMF", "nmf/topic_words.tsv")]:
        method_rows = selected[selected["method"] == method]
        if method_rows.empty:
            raise ValueError(f"No se encontró configuración selected=yes para {method} en experiments.tsv")
        experiment_id = str(method_rows.iloc[0]["experiment_id"])

        topic_words = pd.read_csv(PASSAGES_RESULTS / filename, sep="\t")
        topic_words = topic_words[topic_words["experiment_id"].astype(str) == experiment_id]
        if topic_words.empty:
            raise ValueError(f"No se encontraron top_words para {method} {experiment_id} en {filename}")

        for _, row in topic_words.sort_values("topic_id").iterrows():
            words = [w.strip() for w in str(row["top_words"]).split(", ") if w.strip()]
            assert len(words) == 10, f"{model_name} tópico {row['topic_id']} tiene {len(words)} palabras"
            rows.append(
                {
                    "model": model_name,
                    "topic_id": int(row["topic_id"]),
                    "keywords": " | ".join(words),  # solo cambia el separador visual, no las palabras
                }
            )

    return rows


def main() -> None:
    set_seeds(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df, embeddings, doc_ids, checkpoint, embed_meta = load_and_validate()
    docs = df["text"].astype(str).tolist()
    assert len(docs) == 500

    configs = [
        ("BT01", 10),
        ("BT02", 20),
    ]

    results = []
    for model_name, min_cluster_size in configs:
        results.append(run_experiment(model_name, min_cluster_size, docs, embeddings, doc_ids))

    # Exporta experimentos.
    experiments_df = pd.DataFrame(
        [
            {
                "experiment_id": r["model_name"],
                "checkpoint": checkpoint,
                "seed": SEED,
                "n_neighbors": 15,
                "n_components": 5,
                "min_cluster_size": r["min_cluster_size"],
                "min_samples": 5,
            }
            for r in results
        ]
    )
    experiments_df.to_csv(OUTPUT_DIR / "bertopic_experiments.tsv", sep="\t", index=False, encoding="utf-8")

    # Exporta asignaciones (BT01 y BT02, incluyendo -1).
    assignments_df = pd.DataFrame([row for r in results for row in r["assignments"]])
    assert len(assignments_df) == 1000
    assert set(assignments_df["model"]) == {"BT01", "BT02"}
    assignments_df.to_csv(OUTPUT_DIR / "topic_assignments.tsv", sep="\t", index=False, encoding="utf-8")

    # Exporta representaciones (BT01/BT02 sin -1 + LDA/NMF seleccionados de Etapa II).
    baseline_rows = load_baseline_representations()
    representations_df = pd.DataFrame([row for r in results for row in r["representations"]] + baseline_rows)
    # Verificación final de 10 palabras por fila.
    for _, row in representations_df.iterrows():
        n_words = len([w for w in str(row["keywords"]).split(" | ") if w.strip()])
        assert n_words == 10, f"{row['model']} tópico {row['topic_id']} tiene {n_words} palabras"
    representations_df.to_csv(OUTPUT_DIR / "topic_representations.tsv", sep="\t", index=False, encoding="utf-8")

    # Exporta documentos representativos para nombrado manual posterior.
    rep_df = pd.DataFrame([row for r in results for row in r["representative_rows"]])
    rep_df.to_csv(OUTPUT_DIR / "bertopic_representative_docs.tsv", sep="\t", index=False, encoding="utf-8")

    # Metadata de ejecución.
    from importlib import metadata as importlib_metadata

    def _pkg_version(dist_name: str, module_name: str | None = None) -> str:
        try:
            return importlib_metadata.version(dist_name)
        except importlib_metadata.PackageNotFoundError:
            module = __import__(module_name or dist_name)
            return getattr(module, "__version__", "unknown")

    run_meta = {
        "seed": SEED,
        "checkpoint_embeddings": checkpoint,
        "corpus_sha256": embed_meta.get("corpus_sha256"),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "versions": {
            "bertopic": _pkg_version("bertopic"),
            "umap-learn": _pkg_version("umap-learn", "umap"),
            "hdbscan": _pkg_version("hdbscan"),
            "numpy": np.__version__,
            "scikit-learn": _pkg_version("scikit-learn", "sklearn"),
            "pandas": pd.__version__,
            "gensim": _pkg_version("gensim"),
        },
        "experiments": [
            {
                "experiment_id": r["model_name"],
                "min_cluster_size": r["min_cluster_size"],
                "n_topics": r["n_topics"],
                "n_outliers": r["n_outliers"],
                "outlier_rate": round(r["outlier_rate"], 6),
                "duration_seconds": r["duration_seconds"],
                "model_saved_as": r["saved_as"],
            }
            for r in results
        ],
    }
    (OUTPUT_DIR / "bertopic_run_metadata.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nArchivos generados en Topics/TSV/:")
    for name in [
        "bertopic_experiments.tsv",
        "topic_assignments.tsv",
        "topic_representations.tsv",
        "bertopic_representative_docs.tsv",
        "bertopic_run_metadata.json",
    ]:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
