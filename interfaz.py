"""Interfaz CLI integrada de la Etapa III (Literary Passage Retrieval).

Integra en una sola herramienta de línea de comandos los componentes de:
  - Etapa I  (src/retrieval.py, results/benchmark/): recuperación léxica TF-IDF (unigramas).
  - Etapa II (Passages/TSV/Results/): clusters (K38, A23) y temas (LDA L43, NMF N19).
  - Etapa III (Semantic/, Topics/): recuperación semántica BGE-M3, tópicos BERTopic
    (BT01/BT02 con nombres manuales y detección de outliers -1) y comparaciones.

Uso:
  python interfaz.py                                            # Menú interactivo
  python interfaz.py buscar -m semantico -q "<consulta>"        # Top-10 semántico (BGE-M3)
  python interfaz.py buscar -m lexica -q "<consulta>"           # Top-10 léxico (TF-IDF unigrama)
  python interfaz.py buscar -m ambos -q "<consulta>"            # Comparación lado a lado
  python interfaz.py buscar -m ambos --query-id Q13             # Consulta del benchmark (Q01-Q15)
  python interfaz.py pasaje 281                                 # Tópico BERTopic, nombre manual y Etapa II
  python interfaz.py comparar                                   # Comparación de recuperación y temas
  python interfaz.py comparar recuperacion                      # Solo recuperación (Stage I vs III)
  python interfaz.py comparar temas                             # Solo temas (Stage II vs BERTopic)
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CORPUS_PATH = ROOT / "literature_raw_corpus.tsv"
QUERIES_PATH = ROOT / "queries.tsv"
QRELS_PATH = ROOT / "qrels.tsv"
LEXICAL_RANKINGS_PATH = ROOT / "results" / "benchmark" / "rankings_tfidf_unigram.tsv"
SEMANTIC_TSV = ROOT / "Semantic" / "TSV"
TOPICS_TSV = ROOT / "Topics" / "TSV"
PASSAGES_RESULTS = ROOT / "Passages" / "TSV" / "Results"

WIDTH = 92
_SEMANTIC_RETRIEVER = None


def _line(char: str = "─") -> None:
    print(char * WIDTH)


def _header(title: str) -> None:
    print()
    _line("═")
    print(title)
    _line("═")


def _wrap(text: str, indent: str = "  ") -> None:
    print(textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent))


def _preview(text: str, max_chars: int = 220) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rsplit(" ", 1)[0] + "..."


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo requerido: {path}")
    return path


def _load_corpus() -> pd.DataFrame:
    df = pd.read_csv(_require(CORPUS_PATH), sep="\t", dtype={"fragment_id": str})
    return df.set_index("fragment_id")


def _get_semantic_retriever():
    global _SEMANTIC_RETRIEVER
    if _SEMANTIC_RETRIEVER is None:
        from Semantic.retrieval import SemanticRetriever

        _SEMANTIC_RETRIEVER = SemanticRetriever()
    return _SEMANTIC_RETRIEVER


def _search_lexical(query: str, top_k: int = 10) -> tuple[str, list[dict]]:
    from src.retrieval import retrieve

    norm_q, rows = retrieve(query, representation="tfidf", feature="unigram")
    results = [
        {
            "rank": int(r["rank"]),
            "document_id": str(r["fragment_id"]),
            "score": float(r["score"]),
            "title": r["title"],
            "author": r["author"],
            "text": r["text"],
        }
        for r in rows[:top_k]
    ]
    return norm_q, results


def _search_semantic(query: str, top_k: int = 10, corpus: pd.DataFrame | None = None) -> list[dict]:
    retriever = _get_semantic_retriever()
    docs = corpus if corpus is not None else _load_corpus()
    ranked = retriever.rank(query, top_k=top_k)
    results = []
    for rank, (doc_id, score) in enumerate(ranked, start=1):
        fid = str(doc_id)
        row = docs.loc[fid]
        results.append(
            {
                "rank": rank,
                "document_id": fid,
                "score": float(score),
                "title": row["title"],
                "author": row["author"],
                "text": row["text"],
            }
        )
    return results


def _load_benchmark_ranking(
    path: Path, query_id: str, corpus: pd.DataFrame, qrels_map: dict[str, int], top_k: int = 10
) -> list[dict]:
    df = pd.read_csv(_require(path), sep="\t")
    sub = df[df["query_id"] == query_id].sort_values("rank").head(top_k)
    results = []
    for row in sub.itertuples(index=False):
        fid = str(int(row.document_id))
        doc = corpus.loc[fid]
        results.append(
            {
                "rank": int(row.rank),
                "document_id": fid,
                "score": float(row.score),
                "title": doc["title"],
                "author": doc["author"],
                "text": doc["text"],
                "relevance": qrels_map.get(fid, 0),
            }
        )
    return results


def _print_ranking(label: str, results: list[dict], show_relevance: bool = False) -> None:
    print(f"\n  [{label}] Top-{len(results)}")
    _line()
    if not results:
        print("  Sin coincidencias en el vocabulario del modelo.")
        return

    for item in results:
        rel_tag = f" | rel={item['relevance']}" if show_relevance else ""
        print(
            f"  #{item['rank']:>2} | ID {item['document_id']:>3} | score={item['score']:.4f}{rel_tag} | "
            f"{item['title']} ({item['author']})"
        )
        _wrap(_preview(item["text"], 180), indent="      ")


def cmd_buscar(
    mode: str,
    query: str | None = None,
    query_id: str | None = None,
    top_k: int = 10,
) -> None:
    if top_k < 1:
        print("El parámetro --top-k debe ser mayor o igual a 1.")
        return

    corpus = _load_corpus()
    mode = mode.lower()
    modes = ["lexica", "semantico"] if mode == "ambos" else [mode]

    if query_id:
        qid = query_id.strip().upper()
        queries_df = pd.read_csv(_require(QUERIES_PATH), sep="\t").set_index("query_id")
        if qid not in queries_df.index:
            print(f"Consulta {qid} no encontrada en queries.tsv (disponibles: {', '.join(queries_df.index)}).")
            return
        q_row = queries_df.loc[qid]
        qrels_df = pd.read_csv(_require(QRELS_PATH), sep="\t")
        qrels_sub = qrels_df[qrels_df["query_id"] == qid]
        qrels_map = {str(int(r.document_id)): int(r.relevance) for r in qrels_sub.itertuples(index=False)}

        _header(f"BÚSQUEDA BENCHMARK · {qid} (Nivel {q_row['difficulty_level']})")
        _wrap(f"Consulta: {q_row['query']}")

        comp_df = pd.read_csv(_require(SEMANTIC_TSV / "retrieval_comparison.tsv"), sep="\t")
        q_metrics = comp_df[comp_df["query_id"] == qid]
        if not q_metrics.empty:
            print("\n  Métricas oficiales de la consulta:")
            for r in q_metrics.itertuples(index=False):
                print(
                    f"    {r.model:<8} -> P@10={r.P_at_10:.4f} | R@10={r.R_at_10:.4f} | "
                    f"F1@10={r.F1_at_10:.4f} | RR={r.RR:.4f} | nDCG@10={r.nDCG_at_10:.4f}"
                )

        if "lexica" in modes:
            lex_res = _load_benchmark_ranking(LEXICAL_RANKINGS_PATH, qid, corpus, qrels_map, top_k=top_k)
            _print_ranking("Etapa I — Léxica (TF-IDF unigramas)", lex_res, show_relevance=True)
        if "semantico" in modes:
            sem_res = _load_benchmark_ranking(SEMANTIC_TSV / "embeddings_rankings.tsv", qid, corpus, qrels_map, top_k=top_k)
            _print_ranking("Etapa III — Semántica (BAAI/bge-m3)", sem_res, show_relevance=True)
        print()
        return

    if not query or not query.strip():
        print("Debes proporcionar una consulta con -q/--query o un --query-id (ej. Q13).")
        return

    _header(f"BÚSQUEDA LIBRE · modo={mode}")
    _wrap(f"Consulta: {query.strip()}")

    if "lexica" in modes:
        try:
            norm_q, lex_res = _search_lexical(query, top_k=top_k)
            print(f"  Consulta normalizada (Etapa I): {norm_q or '(vacía)'}")
            _print_ranking("Etapa I — Léxica (TF-IDF unigramas)", lex_res)
        except Exception as exc:
            print(f"\n  [Aviso Etapa I léxica] No se pudo ejecutar búsqueda libre: {exc}")

    if "semantico" in modes:
        try:
            sem_res = _search_semantic(query, top_k=top_k, corpus=corpus)
            _print_ranking("Etapa III — Semántica (BAAI/bge-m3)", sem_res)
        except Exception as exc:
            print(f"\n  [Aviso Etapa III semántica] No se pudo ejecutar búsqueda libre: {exc}")
    print()


def cmd_pasaje(fragment_id: str, bertopic_model: str | None = None) -> None:
    fid = str(fragment_id).strip()
    corpus = _load_corpus()
    if fid not in corpus.index:
        print(f"No existe el fragmento {fid}. Rango válido: 1..{len(corpus)}.")
        return

    doc = corpus.loc[fid]
    assignments = pd.read_csv(_require(TOPICS_TSV / "topic_assignments.tsv"), sep="\t", dtype={"document_id": str})
    reps = pd.read_csv(_require(TOPICS_TSV / "topic_representations.tsv"), sep="\t")

    # Datos de Etapa II (reutilizando Passages/TSV/Results/)
    experiments = pd.read_csv(_require(PASSAGES_RESULTS / "experiments.tsv"), sep="\t")
    selected = (
        experiments[experiments["selected"].astype(str).str.lower() == "yes"]
        .drop_duplicates("method")
        .set_index("method")["experiment_id"]
        .to_dict()
    )
    topic_results = pd.read_csv(_require(PASSAGES_RESULTS / "topic_results.tsv"), sep="\t", dtype={"fragment_id": str})
    topic_words = pd.read_csv(_require(PASSAGES_RESULTS / "topic_words.tsv"), sep="\t")
    clusters = pd.read_csv(_require(PASSAGES_RESULTS / "clustering_results.tsv"), sep="\t", dtype={"fragment_id": str})

    split_rows = clusters[clusters["fragment_id"] == fid]
    split_label = split_rows.iloc[0]["split"] if not split_rows.empty else "N/A"

    _header(f"PASAJE {fid} · {doc['title']} ({doc['author']}) · split={split_label}")
    print(f"  Capítulo: {doc['chapter/position']}")
    _wrap(_preview(doc["text"], 300), indent="  ")

    models_to_show = [bertopic_model] if bertopic_model else ["BT01", "BT02"]
    print("\n  ETAPA III — MODELADO DE TEMAS SEMÁNTICO (BERTopic)")
    _line()
    for m_name in models_to_show:
        row = assignments[(assignments["model"] == m_name) & (assignments["document_id"] == fid)]
        if row.empty:
            print(f"  {m_name}: sin asignación registrada.")
            continue
        tid = int(row.iloc[0]["topic_id"])
        if tid == -1:
            print(f"  {m_name}: tópico -1 (OUTLIER — sin tema literario asignado)")
            continue

        rep_row = reps[(reps["model"] == m_name) & (reps["topic_id"] == tid)]
        theme_name = rep_row.iloc[0]["topic_name"] if (not rep_row.empty and "topic_name" in rep_row.columns) else "Sin nombre manual"
        keywords = rep_row.iloc[0]["keywords"] if not rep_row.empty else ""
        print(f"  {m_name} -> Tópico {tid}: {theme_name}")
        _wrap(f"Palabras (c-TF-IDF): {keywords}", indent="    ")

    print("\n  ETAPA II — COMPARACIÓN CON LDA, NMF Y CLUSTERING")
    _line()
    for alg in ("LDA", "NMF"):
        exp_id = selected.get(alg)
        sub = topic_results[(topic_results["experiment_id"] == exp_id) & (topic_results["fragment_id"] == fid)].copy()
        if sub.empty:
            print(f"  {alg} ({exp_id}): sin pesos registrados.")
            continue
        sub["topic_weight"] = sub["topic_weight"].astype(float)
        top = sub.sort_values("topic_weight", ascending=False).iloc[0]
        tid = int(top["topic_id"])
        rep_row = reps[(reps["model"] == alg) & (reps["topic_id"] == tid)]
        theme_name = rep_row.iloc[0]["topic_name"] if (not rep_row.empty and "topic_name" in rep_row.columns) else ""
        w_row = topic_words[(topic_words["experiment_id"] == exp_id) & (topic_words["topic_id"] == tid)]
        words_str = w_row.iloc[0]["top_words"] if not w_row.empty else ""
        print(f"  {alg} ({exp_id}) -> Tema {tid} (peso={top['topic_weight']:.4f}): {theme_name}")
        _wrap(f"Palabras originales: {words_str}", indent="    ")

    for alg in ("K-Means", "Agglomerative"):
        exp_id = selected.get(alg)
        c_row = clusters[(clusters["experiment_id"] == exp_id) & (clusters["fragment_id"] == fid)]
        if not c_row.empty:
            c = c_row.iloc[0]
            print(f"  {alg} ({exp_id}) -> Cluster {c['cluster_id']} [{c['assignment_note']}]")
    print()


def cmd_comparar(section: str | None = None) -> None:
    show_ret = section in (None, "recuperacion")
    show_top = section in (None, "temas")

    if show_ret:
        _header("COMPARACIÓN DE RECUPERACIÓN · ETAPA I (TF-IDF) vs. ETAPA III (BGE-M3)")
        avgs = pd.read_csv(_require(SEMANTIC_TSV / "retrieval_averages.tsv"), sep="\t")
        print("\n  Promedios globales y por dificultad:")
        print(textwrap.indent(avgs.to_string(index=False, float_format=lambda x: f"{x:.4f}"), "  "))

        comp = pd.read_csv(_require(SEMANTIC_TSV / "retrieval_comparison.tsv"), sep="\t")
        piv = comp.pivot(index="query_id", columns="model", values="nDCG_at_10")
        piv["diff_(BGE-M3 - TF-IDF)"] = piv["BGE-M3"] - piv["TF-IDF"]
        print("\n  nDCG@10 por consulta:")
        print(textwrap.indent(piv.round(4).to_string(), "  "))

    if show_top:
        _header("COMPARACIÓN DE MODELADO DE TEMAS · ETAPA II (LDA/NMF) vs. BERTopic (BT01/BT02)")
        tcomp = pd.read_csv(_require(TOPICS_TSV / "topic_comparison.tsv"), sep="\t", dtype=str)
        print("\n  Métricas sobre vocabulario común de referencia:")
        print(textwrap.indent(tcomp.to_string(index=False, na_rep="N/A"), "  "))

        reps = pd.read_csv(_require(TOPICS_TSV / "topic_representations.tsv"), sep="\t")
        bt01 = reps[reps["model"] == "BT01"].sort_values("topic_id")
        print("\n  Tópicos descubiertos (BT01 / BT02) y nombres manuales:")
        for r in bt01.itertuples(index=False):
            tname = getattr(r, "topic_name", "")
            print(f"    Tópico {r.topic_id} ({tname})")
            print(f"      {r.keywords}")

        cases_path = TOPICS_TSV / "topic_passage_cases.tsv"
        if cases_path.is_file():
            cases = pd.read_csv(cases_path, sep="\t")
            print("\n  Casos comparativos de pasajes:")
            cols = ["document_id", "title", "lda_topic", "nmf_topic", "bt01_topic", "outcome_category"]
            print(textwrap.indent(cases[cols].to_string(index=False), "  "))
    print()


def interactive_menu() -> None:
    print("\nInterfaz Integrada — Etapa III (Literary Passage Retrieval)")
    while True:
        print(
            "\n  1) Buscar consulta (léxica / semántica / ambas)"
            "\n  2) Buscar consulta del benchmark (Q01–Q15)"
            "\n  3) Inspeccionar pasaje por fragment_id (BERTopic + Etapa II)"
            "\n  4) Ver comparación de recuperación (Etapa I vs Etapa III)"
            "\n  5) Ver comparación de temas (Etapa II vs BERTopic)"
            "\n  0) Salir"
        )
        try:
            choice = input("  Opción: ").strip()
        except EOFError:
            print()
            break
        if choice == "1":
            mode = (input("  Modo [lexica / semantico / ambos]: ").strip() or "ambos").lower()
            if mode not in ("lexica", "semantico", "ambos"):
                print("  Modo no válido.")
                continue
            q = input("  Consulta: ").strip()
            cmd_buscar(mode=mode, query=q)
        elif choice == "2":
            qid = input("  query_id (Q01..Q15): ").strip()
            mode = (input("  Modo [lexica / semantico / ambos]: ").strip() or "ambos").lower()
            if mode not in ("lexica", "semantico", "ambos"):
                print("  Modo no válido.")
                continue
            cmd_buscar(mode=mode, query_id=qid)
        elif choice == "3":
            fid = input("  fragment_id (1..500): ").strip()
            cmd_pasaje(fid)
        elif choice == "4":
            cmd_comparar("recuperacion")
        elif choice == "5":
            cmd_comparar("temas")
        elif choice == "0":
            break
        else:
            print("  Opción no válida.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interfaz CLI integrada de la Etapa III (recuperación léxica/semántica y temas BERTopic)"
    )
    sub = parser.add_subparsers(dest="command")

    p_buscar = sub.add_parser("buscar", help="Buscar pasajes con recuperación léxica, semántica o ambas")
    p_buscar.add_argument(
        "-m",
        "--modo",
        default="ambos",
        choices=["lexica", "semantico", "ambos"],
        help="Motor de recuperación a usar",
    )
    p_buscar.add_argument("-q", "--query", default=None, help="Consulta libre en lenguaje natural")
    p_buscar.add_argument("--query-id", default=None, help="ID de consulta del benchmark (Q01..Q15)")
    p_buscar.add_argument("--top-k", type=int, default=10, help="Número de resultados a mostrar (por defecto 10)")

    p_pasaje = sub.add_parser("pasaje", help="Inspeccionar el tópico BERTopic, nombre manual y Etapa II de un pasaje")
    p_pasaje.add_argument("fragment_id", help="ID del fragmento (1..500)")
    p_pasaje.add_argument("--modelo", default=None, choices=["BT01", "BT02"], help="Filtrar configuración BERTopic")

    p_comp = sub.add_parser("comparar", help="Mostrar comparaciones de recuperación y modelado de temas")
    p_comp.add_argument(
        "seccion",
        nargs="?",
        default=None,
        choices=["recuperacion", "temas"],
        help="Sección específica a mostrar (opcional)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        interactive_menu()
    elif args.command == "buscar":
        cmd_buscar(mode=args.modo, query=args.query, query_id=args.query_id, top_k=args.top_k)
    elif args.command == "pasaje":
        cmd_pasaje(args.fragment_id, bertopic_model=args.modelo)
    elif args.command == "comparar":
        cmd_comparar(args.seccion)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupción por usuario.")
        sys.exit(0)
