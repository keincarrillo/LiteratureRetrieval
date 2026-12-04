# Este script genera los embeddings semánticos de los 500 fragmentos
# literarios utilizando el modelo Transformer preentrenado BGE-M3.
# Verifica la integridad del corpus y la longitud de los textos para
# evitar truncamientos. Genera y normaliza un vector de 1024 dimensiones
# por documento, utilizando GPU si está disponible.
# Finalmente, almacena los embeddings y sus identificadores en un
# archivo NPZ, junto con los metadatos necesarios para garantizar
# la reproducibilidad del experimento.
# Los embeddings serán reutilizados para la recuperación semántica
# de documentos y el modelado de tópicos mediante BERTopic.

from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# Configuracion
ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "literature_raw_corpus.tsv"
OUTPUT = ROOT / "Semantic" / "TSV"

CHECKPOINT = "BAAI/bge-m3"
SEED = 42
BATCH_SIZE = 4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

np.random.seed(SEED)
torch.manual_seed(SEED)

# 1. Cargar corpus original
df = pd.read_csv(CORPUS, sep="\t")

assert len(df) == 500
assert df["fragment_id"].is_unique
assert df["fragment_id"].notna().all()
assert df["text"].notna().all()
assert df["text"].str.strip().ne("").all()

documents = df["text"].tolist()
document_ids = df["fragment_id"].to_numpy()

# 2. Cargar modelo preentrenado
print("Cargando modelo...")
model = SentenceTransformer(
    CHECKPOINT,
    device=DEVICE
)

print("Dispositivo:", DEVICE)
print("Dimensiones:", model.get_embedding_dimension())
print("Limite:", model.max_seq_length)

# 3. Verificar que no exista truncamiento
token_counts = [
    len(model.tokenizer.encode(
        text,
        truncation=False,
        add_special_tokens=True,
        verbose=False
    ))
    for text in documents
]

assert max(token_counts) <= model.max_seq_length

# 4. Generar embeddings
print("\nGenerando embeddings...")

if DEVICE == "cuda":
    torch.cuda.synchronize()

start = time.perf_counter()

embeddings = model.encode(
    documents,
    batch_size=BATCH_SIZE,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

if DEVICE == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start

embeddings = embeddings.astype(np.float32)

# 5. Validar resultados
assert embeddings.shape == (500, 1024)
assert np.isfinite(embeddings).all()

norms = np.linalg.norm(embeddings, axis=1)

assert np.allclose(norms, 1.0, atol=1e-5)

# 6. Guardar embeddings
OUTPUT.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT / "document_embeddings.npz",
    embeddings=embeddings,
    document_ids=document_ids,
    checkpoint=CHECKPOINT
)

# 7. Guardar metadatos de reproducibilidad
metadata = {
    "checkpoint": CHECKPOINT,
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "device": DEVICE,
    "hardware": (
        torch.cuda.get_device_name(0)
        if DEVICE == "cuda"
        else platform.processor()
    ),
    "documents": len(documents),
    "embedding_dimension": embeddings.shape[1],
    "max_seq_length": model.max_seq_length,
    "max_document_tokens": max(token_counts),
    "mean_document_tokens": float(np.mean(token_counts)),
    "normalized": True,
    "chunking": False,
    "execution_seconds": round(elapsed, 4),
    "corpus_sha256": hashlib.sha256(
        CORPUS.read_bytes()
    ).hexdigest(),
    "versions": {
        package: version(package)
        for package in [
            "sentence-transformers",
            "transformers",
            "torch",
            "numpy",
            "pandas"
        ]
    }
}

with open(
    OUTPUT / "embeddings_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4, ensure_ascii=False)

# 8. Mostrar resultados
print("\n=== RESULTADOS ===")
print("Modelo:", CHECKPOINT)
print("Dispositivo:", DEVICE)
print("Documentos:", len(documents))
print("Matriz:", embeddings.shape)
print("Norma minima:", norms.min())
print("Norma maxima:", norms.max())
print(f"Tiempo de generacion: {elapsed:.2f} segundos")
print("Embeddings guardados correctamente.")