"""Evaluación comparativa de modelado de temas (Etapa III, Tarea B — Parte 2).

Compara las dos configuraciones BERTopic (BT01 y BT02) contra los modelos
seleccionados de la Etapa II (LDA L43 y NMF N19) usando un vocabulario común
de referencia construido sobre el corpus crudo, siguiendo exactamente la regla
de elegibilidad del notebook base de la Etapa III:
  - Un tema es elegible solo si sus 10 palabras originales son únicas y existen
    en el diccionario común de referencia.
  - Las métricas (C_v, NPMI y diversidad) se calculan únicamente sobre temas
    elegibles; si ninguno califica, se reporta 'N/A'.
  - El tema -1 (outliers) se excluye de las métricas basadas en palabras; su
    proporción se reporta en outlier_rate ('N/A' para LDA/NMF).

Salidas en Topics/TSV/:
  - topic_comparison.tsv          Tabla comparativa LDA, NMF, BT01 y BT02
  - topic_representations.tsv     Enriquecida con columna topic_name (sin alterar keywords)
  - topic_passage_cases.tsv       Comparación de 6 pasajes representativos/ambiguos
  - topic_evaluation_metadata.json Metadatos y diagnóstico de elegibilidad

Ejecución:
  python Topics/topic_evaluation.py
"""

from __future__ import annotations

import json
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
from sklearn.feature_extraction.text import CountVectorizer
from spacy.lang.es.stop_words import STOP_WORDS

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "literature_raw_corpus.tsv"
PASSAGES_RESULTS = ROOT / "Passages" / "TSV" / "Results"
TOPICS_TSV = ROOT / "Topics" / "TSV"
TOP_N = 10

# Nombres manuales asignados tras inspeccionar las 10 palabras y pasajes representativos.
MANUAL_TOPIC_NAMES: dict[tuple[str, int], str] = {
    # BERTopic BT01 y BT02 (partición y representaciones equivalentes)
    ("BT01", 0): "Nacionalismo, ideología política y conflicto",
    ("BT01", 1): "Relaciones amorosas, deseo y dilemas existenciales",
    ("BT01", 2): "Épica homérica, dioses y regreso de Odiseo",
    ("BT01", 3): "Totalitarismo, vigilancia y resistencia en 1984",
    ("BT01", 4): "Historia de la filosofía y trama epistolar (Sofía)",
    ("BT02", 0): "Nacionalismo, ideología política y conflicto",
    ("BT02", 1): "Relaciones amorosas, deseo y dilemas existenciales",
    ("BT02", 2): "Épica homérica, dioses y regreso de Odiseo",
    ("BT02", 3): "Totalitarismo, vigilancia y resistencia en 1984",
    ("BT02", 4): "Historia de la filosofía y trama epistolar (Sofía)",
    # Stage II: LDA (L43)
    ("LDA", 0): "Diálogos y trama familiar de Sofía",
    ("LDA", 1): "Narrativa de personajes (Kundera y 1984)",
    ("LDA", 2): "Discurso filosófico y existencial",
    ("LDA", 3): "Estado, guerra y discurso político",
    ("LDA", 4): "Épica homérica y regreso de Odiseo",
    # Stage II: NMF (N19)
    ("NMF", 0): "Vida doméstica, cartas y entorno familiar",
    ("NMF", 1): "Épica homérica, dioses y palacio",
    ("NMF", 2): "Organización política e ideología nacionalista",
    ("NMF", 3): "Tensión emocional, mirada y sufrimiento físico",
    ("NMF", 4): "Reflexión filosófica sobre conciencia y naturaleza",
    ("NMF", 5): "Amor, cuerpo, intimidad y sueños",
    ("NMF", 6): "Prensa, policía y conflicto institucional",
    ("NMF", 7): "Guerra, ejército y política exterior",
}

# Seis pasajes representativos y casos límite para comparación cualitativa (Etapa II vs BERTopic).
PASSAGE_CASE_SPECS: list[dict] = [
    {
        "document_id": 481,
        "outcome_category": "Mejora frente a LDA",
        "analysis": (
            "LDA (L43) mezcla 1984 y La insoportable levedad del ser en un solo tema (T1, 0.996). "
            "BERTopic separa limpiamente la distopía de 1984 en T3 (Totalitarismo y vigilancia), "
            "mientras NMF (T3, 0.105) capta un subtema más específico de interrogatorio y dolor físico."
        ),
    },
    {
        "document_id": 125,
        "outcome_category": "Equivalencia entre modelos",
        "analysis": (
            "Los tres modelos coinciden con alta claridad en el tema homérico (LDA T4=0.784, "
            "NMF T1=0.133 y BERTopic T2), impulsado por nombres propios y vocabulario épico muy distintivo."
        ),
    },
    {
        "document_id": 240,
        "outcome_category": "Equivalencia positiva",
        "analysis": (
            "LDA (T0=0.772), NMF (T0=0.127) y BERTopic (T4) coinciden en ubicar el pasaje en la "
            "línea cotidiana y epistolar de Sofía, su madre y las cartas filosóficas."
        ),
    },
    {
        "document_id": 9,
        "outcome_category": "Tema minoritario (grano fino en NMF)",
        "analysis": (
            "BERTopic (T1) y LDA (T1=0.692) asignan la obra principal de Tomás y Teresa; en cambio, "
            "NMF destaca como tema dominante T6 (0.067: prensa, policía y declaración), captando el "
            "episodio concreto de la ocupación rusa y las fotografías periodísticas."
        ),
    },
    {
        "document_id": 281,
        "outcome_category": "Caso ambiguo inter-obra (conexión temática parcial)",
        "analysis": (
            "En este capítulo sobre Marx, LDA reparte el peso entre filosofía (T2=0.523) y política "
            "(T3=0.475) y NMF combina conciencia/sociedad (T4=0.092) con lucha política (T2=0.026). "
            "BERTopic lo separa de Sofía (T4) y lo agrupa en T0 por afinidad político-social, "
            "aunque la etiqueta c-TF-IDF de T0 queda sesgada por el léxico dominante de Mi Lucha."
        ),
    },
    {
        "document_id": 286,
        "outcome_category": "Reasignación semántica / peor ajuste nominal",
        "analysis": (
            "Al abordar a Freud, los impulsos inconscientes y lapsus verbales, los embeddings acercan "
            "el pasaje a los conflictos psicológicos y afectivos de Kundera (BERTopic T1) en lugar "
            "de Sofía (T4). LDA (T2=0.613) y NMF (T4=0.088) sí lo conservan en el tema filosófico."
        ),
    },
]


def build_reference_dictionary(docs: list[str]) -> tuple[list[list[str]], Dictionary]:
    """Construye tokenización y diccionario comunes con el mismo vectorizador de bertopic_run.py."""
    vectorizer = CountVectorizer(stop_words=sorted(STOP_WORDS), ngram_range=(1, 1), min_df=1)
    analyzer = vectorizer.build_analyzer()
    tokens = [analyzer(doc) for doc in docs]
    dictionary = Dictionary(tokens)
    return tokens, dictionary


def evaluate_model_topics(
    topic_words: list[list[str]],
    tokens: list[list[str]],
    dictionary: Dictionary,
) -> tuple[dict, list[dict]]:
    """Evalúa C_v, NPMI y diversidad solo sobre temas con 10 palabras únicas válidas."""
    valid_topics: list[list[str]] = []
    diagnostics: list[dict] = []

    for idx, words in enumerate(topic_words):
        trimmed = [w.strip() for w in words[:TOP_N] if w and w.strip()]
        valid = list(dict.fromkeys(w for w in trimmed if w in dictionary.token2id))
        missing = [w for w in trimmed if w not in dictionary.token2id]
        is_eligible = len(valid) == TOP_N
        if is_eligible:
            valid_topics.append(valid)
        diagnostics.append(
            {
                "topic_index": idx,
                "valid_count": len(valid),
                "eligible": is_eligible,
                "missing_or_filtered": missing,
            }
        )

    result: dict[str, object] = {
        "num_topics": len(topic_words),
        "eligible_topics": len(valid_topics),
        "coherence_cv": "N/A",
        "npmi": "N/A",
        "diversity": "N/A",
    }

    if valid_topics:
        cv = CoherenceModel(
            topics=valid_topics,
            texts=tokens,
            dictionary=dictionary,
            coherence="c_v",
            processes=1,
        ).get_coherence()
        npmi = CoherenceModel(
            topics=valid_topics,
            texts=tokens,
            dictionary=dictionary,
            coherence="c_npmi",
            processes=1,
        ).get_coherence()
        unique_words = len({w for topic in valid_topics for w in topic})
        diversity = unique_words / float(len(valid_topics) * TOP_N)

        result["coherence_cv"] = f"{cv:.4f}"
        result["npmi"] = f"{npmi:.4f}"
        result["diversity"] = f"{diversity:.4f}"

    return result, diagnostics


def compute_outlier_rates(assignments_df: pd.DataFrame) -> dict[str, str]:
    """Calcula la fracción de documentos asignados a -1 por modelo BERTopic."""
    rates: dict[str, str] = {}
    for model_name, group in assignments_df.groupby("model"):
        rates[str(model_name)] = f"{float((group['topic_id'] == -1).mean()):.4f}"
    return rates


def enrich_topic_representations(reps_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega la columna manual topic_name sin alterar model, topic_id ni keywords."""
    enriched = reps_df.copy()
    names = []
    for row in enriched.itertuples(index=False):
        key = (str(row.model), int(row.topic_id))
        if key not in MANUAL_TOPIC_NAMES:
            raise KeyError(f"Falta nombre manual para {key}")
        names.append(MANUAL_TOPIC_NAMES[key])
    enriched["topic_name"] = names
    return enriched[["model", "topic_id", "keywords", "topic_name"]]


def build_passage_cases(corpus_df: pd.DataFrame, assignments_df: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla comparativa de pasajes entre LDA (L43), NMF (N19) y BERTopic."""
    experiments = pd.read_csv(PASSAGES_RESULTS / "experiments.tsv", sep="\t")
    selected = experiments[experiments["selected"].astype(str).str.lower() == "yes"]
    lda_exp = str(selected[selected["method"] == "LDA"].iloc[0]["experiment_id"])
    nmf_exp = str(selected[selected["method"] == "NMF"].iloc[0]["experiment_id"])

    topic_results = pd.read_csv(PASSAGES_RESULTS / "topic_results.tsv", sep="\t")
    corpus_idx = corpus_df.set_index("fragment_id")

    bt01_map = assignments_df[assignments_df["model"] == "BT01"].set_index("document_id")["topic_id"].to_dict()
    bt02_map = assignments_df[assignments_df["model"] == "BT02"].set_index("document_id")["topic_id"].to_dict()

    rows = []
    for spec in PASSAGE_CASE_SPECS:
        doc_id = int(spec["document_id"])
        doc = corpus_idx.loc[doc_id]

        lda_top = (
            topic_results[(topic_results["experiment_id"] == lda_exp) & (topic_results["fragment_id"] == doc_id)]
            .sort_values("topic_weight", ascending=False)
            .iloc[0]
        )
        nmf_top = (
            topic_results[(topic_results["experiment_id"] == nmf_exp) & (topic_results["fragment_id"] == doc_id)]
            .sort_values("topic_weight", ascending=False)
            .iloc[0]
        )

        lda_tid = int(lda_top["topic_id"])
        nmf_tid = int(nmf_top["topic_id"])
        bt01_tid = int(bt01_map[doc_id])
        bt02_tid = int(bt02_map[doc_id])

        rows.append(
            {
                "document_id": doc_id,
                "title": doc["title"],
                "chapter": doc["chapter/position"],
                "lda_topic": f"{lda_tid} ({MANUAL_TOPIC_NAMES[('LDA', lda_tid)]})",
                "lda_weight": f"{float(lda_top['topic_weight']):.4f}",
                "nmf_topic": f"{nmf_tid} ({MANUAL_TOPIC_NAMES[('NMF', nmf_tid)]})",
                "nmf_weight": f"{float(nmf_top['topic_weight']):.4f}",
                "bt01_topic": bt01_tid,
                "bt02_topic": bt02_tid,
                "bt_topic_name": MANUAL_TOPIC_NAMES[("BT01", bt01_tid)],
                "outcome_category": spec["outcome_category"],
                "analysis": spec["analysis"],
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    corpus_df = pd.read_csv(CORPUS_PATH, sep="\t")
    docs = corpus_df["text"].astype(str).tolist()
    reps_df = pd.read_csv(TOPICS_TSV / "topic_representations.tsv", sep="\t")
    assignments_df = pd.read_csv(TOPICS_TSV / "topic_assignments.tsv", sep="\t")

    tokens, dictionary = build_reference_dictionary(docs)
    outlier_rates = compute_outlier_rates(assignments_df)

    # Orden oficial de reporte: Stage II (LDA, NMF) seguido de Stage III (BT01, BT02).
    model_order = ["LDA", "NMF", "BT01", "BT02"]
    comparison_rows = []
    eligibility_diagnostics = {}

    for model_name in model_order:
        group = reps_df[reps_df["model"] == model_name].sort_values("topic_id")
        if group.empty:
            raise ValueError(f"No se encontraron representaciones para el modelo {model_name}")
        topic_words = [str(s).split(" | ") for s in group["keywords"]]
        metrics, diag = evaluate_model_topics(topic_words, tokens, dictionary)
        comparison_rows.append(
            {
                "model": model_name,
                **metrics,
                "outlier_rate": outlier_rates.get(model_name, "N/A"),
            }
        )
        eligibility_diagnostics[model_name] = diag

    comparison_df = pd.DataFrame(comparison_rows)[
        ["model", "num_topics", "eligible_topics", "coherence_cv", "npmi", "diversity", "outlier_rate"]
    ]
    comparison_df.to_csv(TOPICS_TSV / "topic_comparison.tsv", sep="\t", index=False, encoding="utf-8")

    enriched_reps = enrich_topic_representations(reps_df)
    enriched_reps.to_csv(TOPICS_TSV / "topic_representations.tsv", sep="\t", index=False, encoding="utf-8")

    cases_df = build_passage_cases(corpus_df, assignments_df)
    cases_df.to_csv(TOPICS_TSV / "topic_passage_cases.tsv", sep="\t", index=False, encoding="utf-8")

    eval_meta = {
        "reference_corpus": CORPUS_PATH.name,
        "reference_documents": len(docs),
        "reference_vocabulary_size": len(dictionary.token2id),
        "reference_vectorizer": "CountVectorizer(stop_words=sorted(spacy.es.STOP_WORDS), ngram_range=(1,1), min_df=1)",
        "eligibility_rule": "10 distinct valid words present in reference dictionary",
        "versions": {
            "gensim": importlib_metadata.version("gensim"),
            "scikit-learn": importlib_metadata.version("scikit-learn"),
            "pandas": importlib_metadata.version("pandas"),
            "numpy": np.__version__,
            "spacy": importlib_metadata.version("spacy"),
        },
        "eligibility_diagnostics": eligibility_diagnostics,
    }
    (TOPICS_TSV / "topic_evaluation_metadata.json").write_text(
        json.dumps(eval_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== COMPARACION DE MODELOS DE TEMAS ===")
    print(comparison_df.to_string(index=False))
    print("\n=== CASOS COMPARATIVOS DE PASAJES ===")
    print(
        cases_df[["document_id", "title", "lda_topic", "nmf_topic", "bt01_topic", "outcome_category"]].to_string(
            index=False
        )
    )
    print(f"\nArchivos guardados en {TOPICS_TSV}/")


if __name__ == "__main__":
    main()
