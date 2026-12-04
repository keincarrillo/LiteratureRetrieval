# Este script evalúa y compara la recuperación semántica mediante
# BGE-M3 con la recuperación léxica mediante TF-IDF de la etapa 1.
# Utiliza las 15 consultas originales y sus juicios de relevancia
# para calcular las métricas P@10, R@10, F1@10, RR y nDCG@10.
# Obtiene los promedios globales y por nivel de dificultad,
# identifica diferencias de rendimiento entre ambos modelos
# y exporta los rankings y resultados de evaluación en archivos TSV.

from pathlib import Path

import numpy as np
import pandas as pd

from Semantic.retrieval import SemanticRetriever

from src.benchmark import (
    load_queries,
    load_qrels,
    evaluate_ranking
)

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "Semantic" / "TSV"

BASELINE = (
    ROOT / "results" / "benchmark"
    / "rankings_tfidf_unigram.tsv"
)

METRICS = [
    "P_at_10",
    "R_at_10",
    "F1_at_10",
    "RR",
    "nDCG_at_10"
]

LEVEL_NAMES = {
    1: "Facil",
    2: "Media",
    3: "Dificil"
}


def evaluate(query_id, model_name, ranking, qrel):

    # Solo documentos con relevancia positiva
    qrel = {
        doc_id: rel
        for doc_id, rel in qrel.items()
        if rel > 0
    }

    metrics = evaluate_ranking(ranking, qrel)

    return {
        "query_id": query_id,
        "model": model_name,
        "P_at_10": metrics["p10"],
        "R_at_10": metrics["r10"],
        "F1_at_10": metrics["f1"],
        "RR": metrics["rr"],
        "nDCG_at_10": metrics["ndcg10"]
    }


def main():

    # 1. Cargar benchmark original
    queries = load_queries(ROOT / "queries.tsv")
    qrels = load_qrels(ROOT / "qrels.tsv")

    baseline = pd.read_csv(BASELINE, sep="\t")

    assert len(queries) == 15
    assert set(queries) == set(qrels)
    assert set(baseline["query_id"]) == set(queries)
    assert len(baseline) == 150

    # 2. Cargar motor semantico
    retriever = SemanticRetriever()

    rankings = []
    results = []

    # 3. Evaluar las 15 consultas
    for query_id, query_data in queries.items():

        query = query_data["query"]

        print(f"Evaluando {query_id}: {query}")

        # Recuperacion semantica
        semantic_ranking = retriever.rank(
            query,
            top_k=10
        )

        assert len(semantic_ranking) == 10
        assert len({
            doc_id for doc_id, _ in semantic_ranking
        }) == 10

        # Guardar ranking semantico
        for rank, (doc_id, score) in enumerate(
            semantic_ranking, 1
        ):
            rankings.append({
                "query_id": query_id,
                "document_id": doc_id,
                "rank": rank,
                "score": score
            })

        # Recuperar ranking original TF-IDF
        lexical = baseline[
            baseline["query_id"] == query_id
        ].sort_values("rank")

        assert lexical["rank"].tolist() == list(range(1, 11))
        assert lexical["document_id"].is_unique

        lexical_ranking = list(zip(
            lexical["document_id"].astype(int),
            lexical["score"].astype(float)
        ))

        # Evaluacion TF-IDF
        results.append(
            evaluate(
                query_id,
                "TF-IDF",
                lexical_ranking,
                qrels[query_id]
            )
        )

        # Evaluacion BGE-M3
        results.append(
            evaluate(
                query_id,
                "BGE-M3",
                semantic_ranking,
                qrels[query_id]
            )
        )

    # 4. Crear tablas
    rankings_df = pd.DataFrame(rankings)
    comparison = pd.DataFrame(results)

    assert len(rankings_df) == 150
    assert len(comparison) == 30

    OUTPUT.mkdir(parents=True, exist_ok=True)

    rankings_df.to_csv(
        OUTPUT / "embeddings_rankings.tsv",
        sep="\t",
        index=False,
        float_format="%.6f"
    )

    comparison.to_csv(
        OUTPUT / "retrieval_comparison.tsv",
        sep="\t",
        index=False,
        float_format="%.6f"
    )

    # 5. Promedios globales
    global_metrics = (
        comparison.groupby("model")[METRICS]
        .mean()
        .reset_index()
    )

    global_metrics.insert(0, "difficulty", "Global")

    # 6. Promedios por dificultad
    levels = {
        qid: LEVEL_NAMES[data["level"]]
        for qid, data in queries.items()
    }

    comparison["difficulty"] = (
        comparison["query_id"].map(levels)
    )

    level_metrics = (
        comparison.groupby(
            ["difficulty", "model"]
        )[METRICS]
        .mean()
        .reset_index()
    )

    averages = pd.concat(
        [global_metrics, level_metrics],
        ignore_index=True
    )

    averages.to_csv(
        OUTPUT / "retrieval_averages.tsv",
        sep="\t",
        index=False,
        float_format="%.6f"
    )

    # 7. Mostrar resultados globales
    print("\n=== RESULTADOS GLOBALES ===")

    print(
        global_metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n=== RESULTADOS POR DIFICULTAD ===")

    print(
        level_metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # 8. Diferencias de nDCG por consulta
    differences = comparison.pivot(
        index="query_id",
        columns="model",
        values="nDCG_at_10"
    )

    differences["diferencia"] = (
        differences["BGE-M3"]
        - differences["TF-IDF"]
    )

    print("\n=== DIFERENCIAS DE NDCG@10 ===")
    print(differences.round(4).to_string())

    print("\nArchivos TSV generados correctamente.")


if __name__ == "__main__":
    main()