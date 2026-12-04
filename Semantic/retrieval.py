# Este script implementa un motor de recuperación semántica de
# fragmentos literarios utilizando el modelo preentrenado BGE-M3.
# Carga los embeddings previamente generados y verifica su
# correspondencia con el corpus original.
# Convierte una consulta en lenguaje natural en un embedding
# normalizado y calcula su similitud coseno con los 500 documentos
# mediante el producto punto.
# Finalmente, ordena los resultados de mayor a menor similitud
# y muestra los 10 fragmentos más relevantes, incluyendo su
# identificador, puntuación, obra, autor y extracto del texto.

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

CORPUS = ROOT / "literature_raw_corpus.tsv"
OUTPUT = ROOT / "Semantic" / "TSV"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SemanticRetriever:

    def __init__(self):

        # Cargar corpus original
        self.df = pd.read_csv(CORPUS, sep="\t")

        # Cargar embeddings almacenados
        with np.load(
            OUTPUT / "document_embeddings.npz",
            allow_pickle=False
        ) as data:

            self.embeddings = data["embeddings"]
            self.document_ids = data["document_ids"]
            self.checkpoint = str(
                data["checkpoint"].item()
            )

        # Verificar correspondencia con el corpus
        metadata = json.loads(
            (OUTPUT / "embeddings_metadata.json")
            .read_text(encoding="utf-8")
        )

        corpus_hash = hashlib.sha256(
            CORPUS.read_bytes()
        ).hexdigest()

        assert corpus_hash == metadata["corpus_sha256"]
        assert self.checkpoint == metadata["checkpoint"]

        assert np.array_equal(
            self.document_ids,
            self.df["fragment_id"].to_numpy()
        )

        assert self.embeddings.shape == (500, 1024)

        assert np.allclose(
            np.linalg.norm(self.embeddings, axis=1),
            1.0,
            atol=1e-5
        )

        # Cargar el mismo modelo preentrenado
        self.model = SentenceTransformer(
            self.checkpoint,
            device=DEVICE
        )

    def rank(self, query, top_k=10):

        if not query.strip():
            raise ValueError("La consulta esta vacia")

        tokens = self.model.tokenizer.encode(
            query,
            truncation=False,
            add_special_tokens=True,
            verbose=False
        )

        if len(tokens) > self.model.max_seq_length:
            raise ValueError("Consulta demasiado larga")

        # Generar embedding de la consulta
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        # Similitud coseno mediante producto punto
        scores = self.embeddings @ query_embedding

        # Ordenar de mayor a menor similitud
        indices = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        # Recuperar identificadores y puntuaciones
        return [
            (int(self.document_ids[i]), float(scores[i]))
            for i in indices
        ]


def main():

    parser = argparse.ArgumentParser(
        description="Motor de recuperacion semantica"
    )

    parser.add_argument(
        "-q",
        "--query",
        required=True,
        help="Consulta en lenguaje natural"
    )

    args = parser.parse_args()

    retriever = SemanticRetriever()

    ranking = retriever.rank(args.query)

    documents = retriever.df.set_index("fragment_id")

    print("\n=== RECUPERACION SEMANTICA ===")
    print("Modelo:", retriever.checkpoint)
    print("Dispositivo:", DEVICE)
    print("Consulta:", args.query)

    for rank, (doc_id, score) in enumerate(ranking, 1):

        doc = documents.loc[doc_id]

        print("\n" + "=" * 70)
        print(f"Posicion: {rank}")
        print(f"Fragmento: {doc_id}")
        print(f"Similitud: {score:.6f}")
        print(f"Obra: {doc['title']}")
        print(f"Autor: {doc['author']}")
        print("Texto:", doc["text"][:400], "...")


if __name__ == "__main__":
    main()