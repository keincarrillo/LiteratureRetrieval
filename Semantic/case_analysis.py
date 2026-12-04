# Este script realiza un análisis comparativo de los resultados
# de recuperación de información obtenidos mediante BGE-M3 y TF-IDF.
# Utiliza las consultas originales, los juicios de relevancia y las
# métricas previamente calculadas para inspeccionar ambos rankings.
# Compara las posiciones de los documentos relevantes e identifica
# aquellos recuperados exclusivamente por cada modelo o por ambos.
# Permite analizar casos representativos y explicar las mejoras
# o limitaciones de la recuperación semántica frente a la léxica.

import argparse
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Semantic" / "TSV"


def find_file(filename):
    for directory, folders, files in os.walk(ROOT):
        folders[:] = [
            folder for folder in folders
            if not folder.startswith(".")
            and folder != "__pycache__"
        ]

        if filename in files:
            return Path(directory) / filename

    raise FileNotFoundError(filename)


# Cargar archivos existentes
corpus = pd.read_csv(
    find_file("literature_raw_corpus.tsv"), sep="\t"
).rename(columns={"fragment_id": "document_id"})

queries = pd.read_csv(
    find_file("queries.tsv"), sep="\t"
)

qrels = pd.read_csv(
    find_file("qrels.tsv"), sep="\t"
)

semantic = pd.read_csv(
    RESULTS / "embeddings_rankings.tsv", sep="\t"
)

lexical = pd.read_csv(
    ROOT / "results/benchmark/rankings_tfidf_unigram.tsv",
    sep="\t"
)

metrics = pd.read_csv(
    RESULTS / "retrieval_comparison.tsv", sep="\t"
)


def get_ranking(ranking, query_id):

    result = ranking[
        ranking["query_id"] == query_id
    ].copy()

    result = result.merge(
        qrels[["query_id", "document_id", "relevance"]],
        on=["query_id", "document_id"],
        how="left"
    )

    result["relevance"] = (
        result["relevance"].fillna(0).astype(int)
    )

    result = result.merge(
        corpus[["document_id", "title", "text"]],
        on="document_id",
        how="left"
    )

    return result.sort_values("rank")


def show_ranking(name, ranking, full=False):

    print(f"\n=== RANKING {name} ===")

    for row in ranking.itertuples(index=False):

        text = str(row.text).replace("\n", " ")

        if not full and len(text) > 250:
            text = text[:250] + "..."

        print(
            f"\nPosicion: {row.rank}"
            f" | Documento: {row.document_id}"
            f" | Relevancia: {row.relevance}"
            f" | Score: {row.score:.6f}"
        )

        print(f"Obra: {row.title}")
        print(f"Texto: {text}")


def analyze_query(query_id, full=False):

    query = queries.loc[
        queries["query_id"] == query_id, "query"
    ].iloc[0]

    print("\n" + "=" * 80)
    print(f"CONSULTA: {query_id}")
    print(query)
    print("=" * 80)

    # Comparar metricas existentes
    print("\n=== METRICAS ===")

    print(
        metrics[metrics["query_id"] == query_id]
        .round(4)
        .to_string(index=False)
    )

    # Obtener rankings
    sem = get_ranking(semantic, query_id)
    lex = get_ranking(lexical, query_id)

    show_ranking("BGE-M3", sem, full)
    show_ranking("TF-IDF", lex, full)

    # Comparar posiciones de documentos relevantes
    sem_rel = sem[sem["relevance"] > 0][
        ["document_id", "relevance", "rank"]
    ].rename(columns={"rank": "rank_BGE_M3"})

    lex_rel = lex[lex["relevance"] > 0][
        ["document_id", "relevance", "rank"]
    ].rename(columns={"rank": "rank_TFIDF"})

    comparison = sem_rel.merge(
        lex_rel,
        on=["document_id", "relevance"],
        how="outer"
    )

    sem_ids = set(sem_rel["document_id"])
    lex_ids = set(lex_rel["document_id"])

    print("\n=== COMPARACION DE DOCUMENTOS RELEVANTES ===")

    if comparison.empty:
        print("Ningun modelo recupero documentos relevantes.")
    else:
        print(comparison.to_string(index=False, na_rep="-"))

    print("\nRelevantes recuperados por BGE-M3:", len(sem_ids))
    print("Relevantes recuperados por TF-IDF:", len(lex_ids))

    print("Exclusivos de BGE-M3:", sorted(sem_ids - lex_ids))
    print("Exclusivos de TF-IDF:", sorted(lex_ids - sem_ids))
    print("Recuperados por ambos:", sorted(sem_ids & lex_ids))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "queries",
        nargs="*",
        default=["Q02", "Q13", "Q07"]
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Mostrar el texto completo de los fragmentos"
    )

    args = parser.parse_args()

    for query_id in args.queries:
        analyze_query(query_id, args.full)