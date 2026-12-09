# LiteratureRetrieval

Sistema integral de recuperación de información (Information Retrieval - IR), agrupamiento (*clustering*), modelado de temas y búsqueda semántica sobre un corpus literario de **500 fragmentos** (~500 palabras por fragmento) distribuidos equitativamente entre 5 obras de la literatura universal:

1. **La insoportable levedad del ser** (Milan Kundera) — Fragmentos `1` al `100`
2. **La Odisea** (Homero) — Fragmentos `101` al `200`
3. **El mundo de Sofía** (Jostein Gaarder) — Fragmentos `201` al `300`
4. **Mi Lucha** (Adolf Hitler) — Fragmentos `301` al `400`
5. **1984** (George Orwell) — Fragmentos `401` al `500`

---

## Mapa general del proyecto (Etapas 1 → 2 → 3)

El repositorio está organizado en **tres etapas acumulativas**. Cada etapa reutiliza los datos generados en etapas anteriores y tiene su propio conjunto de scripts:

| Etapa | Enfoque | Carpetas y archivos que le corresponden | Punto de entrada / Ejecución principal |
| :--- | :--- | :--- | :--- |
| **1. Etapa 1** | **Recuperación léxica (VSM + Similitud coseno + Benchmark)** | `corpus/`, `src/`, `main.py`, `tools/`, `models/`, `results/`, `literature_raw_corpus.tsv`, `literature_normalized_corpus.tsv`, `queries.tsv`, `qrels.tsv`, `rankings.tsv`, `combined_view.tsv` | `python main.py --all`<br>`python -m src.vsm`<br>`python -m src.retrieval -q "..."`<br>`python main.py --benchmark` |
| **2. Etapa 2** | **Pasajes: Clustering (`K-Means`, `Agglomerative`) y Topic Modeling (`LDA`, `NMF`)** | `Passages/` (`split.py`, `normalize.py`, `explore_vocab.py`, `representation.py`, `kmeans.py`, `agglomerative.py`, `lda.py`, `nmf.py`, `results.py`, `interfaz.py`, `Passages/TSV/`) | `python Passages/kmeans.py` (y demás algoritmos)<br>`python Passages/results.py`<br>`python Passages/interfaz.py` |
| **3. Etapa 3** | **Recuperación semántica (`BGE-M3`), `BERTopic` e interfaz CLI integrada** | **Tarea A:** `Semantic/` (`embeddings.py`, `retrieval.py`, `evaluation.py`, `case_analysis.py`, `Semantic/TSV/`)<br>**Tarea B:** `Topics/` (`bertopic_run.py`, `topic_evaluation.py`, `visualize_bertopic.py`, `Topics/TSV/`, `Topics/models/`, `Topics/figures/`)<br>**CLI unificada:** `interfaz.py` | `python Semantic/embeddings.py`<br>`python -m Semantic.evaluation`<br>`python Topics/bertopic_run.py`<br>`python Topics/topic_evaluation.py`<br>`python interfaz.py` |

> **Nota sobre archivos precalculados:** Los `.tsv`, `.pkl`, `.npz` y modelos de las 3 etapas ya se encuentran generados en el repositorio, por lo que puedes consultar resultados o usar `interfaz.py` / `Passages/interfaz.py` directamente, o bien regenerar cualquier etapa siguiendo los pasos de abajo.

---

## Guía rápida de ejecución (Etapas 1 → 2 → 3)

Ejecutar todos los comandos desde la raíz del repositorio con el entorno virtual activado (`.venv`) y las dependencias instaladas (`pip install -r requirements.txt` + `python -m spacy download es_core_news_lg`).

### Etapa 1: Cómo ejecutar (Paso a paso)

```bash
# 1. (Opcional: los TSV ya están generados) Consolidar corpus crudo y normalizar con spaCy
python main.py --phase1                       # genera literature_raw_corpus.tsv
python main.py --phase2                       # genera literature_normalized_corpus.tsv
#    (Atajo para ejecutar Fases 1 y 2 juntas: python main.py --all)

# 2. Probar la normalización lingüística sobre una consulta libre
python main.py --query "descripcion de una tormenta violenta en alta mar"

# 3. Entrenar las 6 representaciones VSM en models/*.pkl (Opcional: exportar a CSV)
python -m src.vsm
python tools/ver_pkl.py models                # omite ceros (usa --completo para matriz entera)

# 4. Consultar el motor de recuperación por similitud coseno (TF-IDF unigramas recomendado)
python -m src.retrieval -q "¿que relacion tiene la vida y la muerte?"
python -m src.retrieval -q "el odio y la propaganda en el pueblo" -r frequency -f unigram

# 5. Evaluar el benchmark completo (15 consultas) y generar métricas en results/benchmark/
python main.py --benchmark
```

### Etapa 2: Cómo ejecutar (Paso a paso)

```bash
# 1. (Opcional: los TSV ya están generados) Regenerar partición, normalizaciones (N0-N4),
#    análisis exploratorio de vocabulario y verificar recetas de vectorización
python Passages/split.py
python Passages/normalize.py
python Passages/explore_vocab.py
python Passages/representation.py

# 2. Ejecutar los 4 algoritmos (cada uno guarda sus experimentos y figura en Passages/TSV/Results/<algoritmo>/)
python Passages/kmeans.py
python Passages/agglomerative.py
python Passages/lda.py
python Passages/nmf.py

# 3. Consolidar los resultados de los 4 algoritmos en Passages/TSV/Results/*.tsv
python Passages/results.py

# 4. Consultar clusters, pesos de temas y métricas en la interfaz CLI de Etapa 2
python Passages/interfaz.py pasaje 432        # cluster y temas de un pasaje
python Passages/interfaz.py resumen           # clusters y temas con palabras y pasajes
python Passages/interfaz.py resumen temas     # solo temas (o: resumen clustering)
python Passages/interfaz.py metricas          # receta, hiperparámetros y métricas de K38, A23, L43 y N19
python Passages/interfaz.py                   # menú interactivo
```

### Etapa 3: Cómo ejecutar (Paso a paso)

```bash
# 1. (Tarea A - Opcional: document_embeddings.npz ya está generado) Verificar CUDA y generar embeddings BGE-M3
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python Semantic/embeddings.py

# 2. (Tarea A) Probar recuperación semántica, evaluar benchmark vs. TF-IDF e inspeccionar casos
python Semantic/retrieval.py -q "Una sociedad donde las autoridades vigilan constantemente a sus ciudadanos"
python -m Semantic.evaluation
python Semantic/case_analysis.py
python Semantic/case_analysis.py Q13 --full

# 3. (Tarea B) Entrenar BERTopic (BT01 y BT02), evaluar coherencia/casos y generar gráficas
python Topics/bertopic_run.py
python Topics/topic_evaluation.py
python Topics/visualize_bertopic.py --model BT01

# 4. Consultar todo (Etapas 1, 2 y 3) desde la interfaz CLI integrada
python interfaz.py                                            # menú interactivo
python interfaz.py buscar -m ambos --query-id Q13             # consulta del benchmark lado a lado
python interfaz.py buscar -m ambos -q "sociedad vigilada"     # consulta libre léxica vs. semántica
python interfaz.py pasaje 281                                 # tópico BERTopic y comparación Etapa 2
python interfaz.py comparar                                   # tablas comparativas de recuperación y temas
```

---

## Requisitos e instalación

Se requiere **Python 3.10 o superior** (probado con Python `3.12.16`; mínimo `3.9` para Etapa 1).

### 1. Crear y activar el entorno virtual

En macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

En Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Instalar dependencias

```bash
python -m pip install -r requirements.txt
```

### 3. Descargar el modelo en español de spaCy

Se recomienda el modelo grande (`lg`) para máxima precisión lematizadora y sintáctica (requerido en Etapa 1, Etapa 2 y consultas léxicas en `interfaz.py`):
```bash
python -m spacy download es_core_news_lg
```

*Nota:* El pipeline de Etapa 1 cuenta con tolerancia automática a fallos; si `es_core_news_lg` no está presente, intentará cargar `es_core_news_md` o `es_core_news_sm`.

### 4. Verificar CUDA (opcional, para Etapa 3)

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

---

## Estructura completa del proyecto

```text
LiteratureRetrieval/
│
├── requirements.txt                        # Dependencias globales (Etapas 1, 2 y 3)
├── main.py                                 # [Etapa 1] CLI principal (Fases 1, 2, 3 y 6)
├── interfaz.py                             # [Etapa 3] CLI integrada (Etapa 1 + Etapa 2 + Etapa 3)
│
├── corpus/                                 # [Etapa 1] Archivos fuente originales (.csv, .tsv, .txt, .pdf) por obra
│   ├── 1984/                               # 1984 (George Orwell)
│   ├── ElMundoDeSofia/                     # El mundo de Sofía (Jostein Gaarder)
│   ├── Levedad/                            # La insoportable levedad del ser (Milan Kundera)
│   ├── MiLucha/                            # Mi Lucha (Adolf Hitler)
│   └── Odisea/                             # La Odisea (Homero)
│
├── src/                                    # [Etapa 1] Código fuente modular VSM
│   ├── __init__.py
│   ├── corpus.py                           # Fase 1: Ingestión, unificación y consolidación del corpus
│   ├── nlp.py                              # Fases 2 y 3: Normalización lingüística con spaCy
│   ├── vsm.py                              # Fase 4: Vectorización y modelos VSM (6 configuraciones)
│   ├── retrieval.py                        # Fase 5: Motor de búsqueda por similitud coseno
│   └── benchmark.py                        # Fase 6: Evaluación del benchmark y métricas de IR
│
├── tools/                                  # [Etapa 1] Scripts auxiliares y herramientas de desarrollo
│   ├── ver_pkl.py                          # Inspección y exportación de modelos .pkl a CSV
│   ├── epubtxt.py                          # Extracción de texto plano desde archivos EPUB
│   ├── filter.py                           # Segmentación y filtrado de fragmentos
│   └── keywords.py                         # Generación de palabras clave por obra
│
├── models/                                 # [Etapa 1] Modelos VSM entrenados y serializados (.pkl)
│   ├── binary_unigram.pkl
│   ├── binary_bigram.pkl
│   ├── frequency_unigram.pkl
│   ├── frequency_bigram.pkl
│   ├── tfidf_unigram.pkl
│   ├── tfidf_bigram.pkl
│   └── csv/                                # Exportaciones en CSV de las matrices término-documento
│
├── literature_raw_corpus.tsv               # [Etapa 1] Corpus crudo consolidado (500 filas + cabecera)
├── literature_normalized_corpus.tsv        # [Etapa 1] Corpus lematizado y filtrado
├── queries.tsv                             # [Etapa 1 y 3] Conjunto de 15 consultas de prueba (Q01–Q15)
├── qrels.tsv                               # [Etapa 1 y 3] Juicios de relevancia ground-truth (escala 0, 1, 2)
├── rankings.tsv                            # [Etapa 1] Ranking oficial Top-10 (TF-IDF unigramas)
├── combined_view.tsv                       # [Etapa 1] Ranking oficial combinado con juicios de relevancia
│
├── results/                                # [Etapa 1] Salidas de recuperación y evaluación
│   ├── <timestamp>_<slug>_<repr>_<feat>.txt
│   └── benchmark/
│       ├── metrics_by_config.tsv           # Promedios comparativos de las 6 configuraciones (Tabla 9)
│       ├── metrics_by_query.tsv            # Desglose de métricas por consulta y configuración (Tabla 10)
│       ├── metrics_by_level.tsv            # Métricas desglosadas por nivel de dificultad (Tabla 11)
│       ├── rankings_<config>.tsv           # Rankings Top-10 de cada configuración
│       └── combined_view_<config>.tsv      # Vista combinada ranking + relevancia por configuración
│
├── Passages/                               # [Etapa 2] Clustering y modelado de temas clásico sobre pasajes
│   ├── split.py                            # Partición reproducible train / dev / test por capítulo (SEED=3)
│   ├── normalize.py                        # 5 niveles de normalización (N0–N4) con spaCy
│   ├── explore_vocab.py                    # Análisis exploratorio de vocabulario y varianza SVD
│   ├── representation.py                   # 13 recetas y constructor común de vectorizadores
│   ├── results.py                          # Funciones compartidas de guardado y consolidación TSV
│   ├── kmeans.py                           # Experimentos y evaluación de K-Means (K01–K61, sel. K38)
│   ├── agglomerative.py                    # Experimentos y evaluación de Agglomerative (A01–A31, sel. A23)
│   ├── lda.py                              # Experimentos y evaluación de LDA (L01–L43, sel. L43)
│   ├── nmf.py                              # Experimentos y evaluación de NMF (N01–N25, sel. N19)
│   ├── interfaz.py                         # Interfaz CLI específica de la Etapa 2
│   └── TSV/                                # Particiones, corpus normalizados y resultados en TSV/PNG
│
├── Semantic/                               # [Etapa 3 - Tarea A] Recuperación semántica con BGE-M3
│   ├── embeddings.py                       # Generación de embeddings (BAAI/bge-m3) de los 500 fragmentos
│   ├── retrieval.py                        # Búsqueda semántica por similitud coseno
│   ├── evaluation.py                       # Evaluación y comparación contra TF-IDF unigramas
│   ├── case_analysis.py                    # Análisis cualitativo de casos (Q02, Q13, Q07)
│   └── TSV/                                # Embeddings .npz, metadatos y tablas comparativas
│
├── Topics/                                 # [Etapa 3 - Tarea B] Modelado de temas semántico con BERTopic
│   ├── bertopic_run.py                     # Entrenamiento de BT01 y BT02 sobre embeddings BGE-M3
│   ├── topic_evaluation.py                 # Coherencia (C_v, NPMI), diversidad, nombres manuales y casos
│   ├── visualize_bertopic.py               # Generación de mapa intertópico y gráfica de barras (HTML/PNG)
│   ├── models/                             # Modelos guardados BT01 y BT02
│   ├── figures/                            # Visualizaciones HTML y PNG de BT01
│   └── TSV/                                # Asignaciones, representaciones y comparación Stage II vs BERTopic
│
└── docs/                                   # Documentación técnica detallada
    ├── README.md
    ├── ARCHITECTURE.md
    ├── CORPUS_SPEC.md
    ├── NLP_PIPELINE.md
    ├── SPACY_CONSIDERATIONS.md
    └── AGENT_NOTES.md
```

---

## 1. Etapa 1: Recuperación Léxica (VSM y Benchmark)

Sistema base de recuperación de información sobre textos literarios basado en el **Modelo de Espacio Vectorial (VSM)** y **similitud coseno**.

### 1.1. Archivos que corresponden a la Etapa 1

- **Entrada:** `corpus/`, `queries.tsv`, `qrels.tsv`
- **Código fuente:** `main.py`, `src/corpus.py`, `src/nlp.py`, `src/vsm.py`, `src/retrieval.py`, `src/benchmark.py`, `tools/`
- **Salidas generadas:** `literature_raw_corpus.tsv`, `literature_normalized_corpus.tsv`, `models/*.pkl`, `rankings.tsv`, `combined_view.tsv`, `results/`

### 1.2. Cómo ejecutar la Etapa 1 (Paso a paso)

Ejecutar los comandos desde la raíz del repositorio con el entorno virtual activado:

```bash
# 1. (Opcional: los TSV ya están generados) Consolidar corpus crudo y normalizar con spaCy
python main.py --phase1                       # genera literature_raw_corpus.tsv
python main.py --phase2                       # genera literature_normalized_corpus.tsv
#    (Atajo para ejecutar Fases 1 y 2 juntas: python main.py --all)

# 2. Probar la normalización lingüística sobre una consulta libre
python main.py --query "descripcion de una tormenta violenta en alta mar"

# 3. Entrenar las 6 representaciones VSM en models/*.pkl (Opcional: exportar a CSV)
python -m src.vsm
python tools/ver_pkl.py models                # omite ceros (usa --completo para matriz entera)

# 4. Consultar el motor de recuperación por similitud coseno (TF-IDF unigramas recomendado)
python -m src.retrieval -q "¿que relacion tiene la vida y la muerte?"
python -m src.retrieval -q "el odio y la propaganda en el pueblo" -r frequency -f unigram

# 5. Evaluar el benchmark completo (15 consultas) y generar métricas en results/benchmark/
python main.py --benchmark
```

### 1.3. Cómo funciona cada fase (Fases 1 a 6)

El flujo completo de la Etapa 1 consta de **6 fases secuenciales**, gestionadas desde `main.py` y los módulos de `src/`:

#### Fase 1: Consolidar el corpus crudo
Examina recursivamente todos los archivos en `corpus/`, maneja codificaciones con BOM (`utf-8-sig`), estandariza separadores (comas y tabuladores), descarta columnas no estándar y preserva los identificadores del `1` al `500` con las columnas oficiales (`fragment_id`, `book_id`, `title`, `author`, `chapter/position`, `text`, `language`, `source`, `url`, `keywords`).

```bash
python main.py --phase1
```
- **Genera:** `literature_raw_corpus.tsv` (500 registros + cabecera).

#### Fase 2: Normalizar el corpus lingüísticamente
Toma `literature_raw_corpus.tsv` y procesa el campo `text` con spaCy en lotes (`nlp.pipe(batch_size=100)`), aplicando limpieza, filtrado POS, separación de pronombres enclíticos y lematización en minúsculas (conservando intactos `title` y `keywords`).

```bash
python main.py --phase2
```
- **Genera:** `literature_normalized_corpus.tsv`.

> **Atajo para ejecutar Fases 1 y 2 consecutivamente:**
> ```bash
> python main.py --all
> ```
> *(Si no se pasan argumentos a `main.py`, se ejecuta `--all` por defecto).*

#### Fase 3: Probar normalización de una consulta libre
Permite verificar cómo el pipeline lingüístico normaliza, filtra y lematiza una consulta en lenguaje natural:

```bash
python main.py --query "descripcion de una tormenta violenta en alta mar"
```
- **Salida en consola:** consulta original, tokens conservados/lematizados y texto final normalizado.

#### Fase 4: Construcción de representaciones VSM (Modelos vectoriales)
Entrena las **6 configuraciones oficiales** sobre `literature_normalized_corpus.tsv` usando `scikit-learn`:
- **Representaciones:** Frecuencia (`CountVectorizer`), Binaria (`CountVectorizer(binary=True)`), TF-IDF (`TfidfVectorizer`).
- **Características:** Unigramas (`ngram_range=(1, 1)`), Bigramas (`ngram_range=(2, 2)`).

```bash
# Ejecución directa (por defecto lee literature_normalized_corpus.tsv y guarda en models/)
python -m src.vsm

# O con rutas personalizadas
python -m src.vsm --input literature_normalized_corpus.tsv --out models
```
- **Genera en `models/`:** `frequency_unigram.pkl`, `frequency_bigram.pkl`, `binary_unigram.pkl`, `binary_bigram.pkl`, `tfidf_unigram.pkl`, `tfidf_bigram.pkl`.

Inspección y exportación opcional de los `.pkl` a CSV:
```bash
# Exporta ternas (fragment_id, termino, valor) omitiendo ceros:
python tools/ver_pkl.py models

# Exporta la matriz completa con ceros (terminos x documentos) en models/csv_completo/:
python tools/ver_pkl.py models --completo
```

#### Fase 5: Motor de recuperación de información (Similitud coseno)
Normaliza una consulta libre con `src.nlp.normalize_query()`, la proyecta en el modelo elegido y calcula similitud coseno contra los 500 fragmentos, mostrando el Top-10 en consola y guardando el detalle en `results/`.

```bash
# Configuración recomendada (TF-IDF y unigramas)
python -m src.retrieval -q "¿que relacion tiene la vida y la muerte?"

# Seleccionar representación y n-gramas explícitamente
python -m src.retrieval -q "evadirse sin ser visto de una guarida" -r tfidf -f unigram
python -m src.retrieval -q "el odio y la propaganda en el pueblo" -r frequency -f unigram
python -m src.retrieval -q "libertad y control del pensamiento" -r binary -f bigram
```
- **Parámetros:** `-q` / `--query` (obligatorio), `-r` / `--representation` (`tfidf`, `frequency`, `binary`; defecto `tfidf`), `-f` / `--feature` (`unigram`, `bigram`; defecto `unigram`).
- **Genera:** `results/<timestamp>_<slug_consulta>_<representacion>_<n-grama>.txt`.

#### Fase 6: Evaluación del Benchmark y Generación de Métricas
Evalúa las 6 configuraciones VSM sobre las 15 consultas (`queries.tsv`) contra los 150 juicios de relevancia (`qrels.tsv`, escala `0`, `1`, `2`):

```bash
# Ejecución rápida desde CLI principal
python main.py --benchmark

# Ejecución modular con rutas explícitas
python -m src.benchmark --queries queries.tsv --qrels qrels.tsv --output rankings.tsv --results-dir results/benchmark
```
- **Métricas calculadas (Top-10):** `P@10`, `R@10`, `F1@10`, `MRR`, `nDCG@10`.
- **Salidas generadas:**
  1. `rankings.tsv`: ranking Top-10 oficial de la mejor configuración (`query_id`, `document_id`, `rank`, `score`).
  2. `combined_view.tsv`: ranking Top-10 oficial combinado con `relevance` y `relevant: Yes/No`.
  3. `results/benchmark/metrics_by_config.tsv`: tabla comparativa promedio entre las 6 configuraciones (Tabla 9).
  4. `results/benchmark/metrics_by_query.tsv`: desglose de métricas por consulta y configuración (Tabla 10).
  5. `results/benchmark/metrics_by_level.tsv`: promedios por nivel de dificultad — Fácil, Media, Difícil (Tabla 11).
  6. `results/benchmark/rankings_<config>.tsv` y `results/benchmark/combined_view_<config>.tsv`: salidas individuales por configuración.

### 1.4. Resultados del Benchmark (Etapa 1)

#### Comparación de configuraciones (Promedios globales)

| Representación | N-gramas | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF** | **Unigramas** | **0.33** | **0.33** | **0.33** | **0.58** | **0.399** |
| Binaria | Unigramas | 0.25 | 0.25 | 0.25 | 0.49 | 0.316 |
| Frecuencia | Unigramas | 0.22 | 0.22 | 0.22 | 0.47 | 0.277 |
| TF-IDF | Bigramas | 0.07 | 0.07 | 0.07 | 0.19 | 0.067 |
| Frecuencia | Bigramas | 0.07 | 0.07 | 0.07 | 0.20 | 0.068 |
| Binaria | Bigramas | 0.07 | 0.07 | 0.07 | 0.15 | 0.063 |

> **Conclusión:** **TF-IDF con unigramas** es la configuración más efectiva globalmente. Las representaciones de bigramas sufren dispersión léxica severa, generando vectores de consulta vacíos en 8 de las 15 consultas.

#### Desempeño por nivel de dificultad (Mejor configuración: TF-IDF Unigramas)

| Nivel de Dificultad | Consultas | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Fácil (Nivel 1)** | Q01 - Q05 | 0.38 | 0.38 | 0.38 | 0.75 | 0.455 |
| **Media (Nivel 2)** | Q06 - Q10 | 0.54 | 0.54 | 0.54 | 0.87 | 0.650 |
| **Difícil (Nivel 3)** | Q11 - Q15 | 0.08 | 0.08 | 0.08 | 0.12 | 0.093 |
| **Promedio Global** | Q01 - Q15 | **0.33** | **0.33** | **0.33** | **0.58** | **0.399** |

- En el **nivel medio**, las consultas incluyen términos concretos (nombres propios o conceptos específicos como *Karenin*, *Odiseo*, *pensadores*), alcanzando `MRR = 0.87` y `nDCG@10 = 0.650`.
- En el **nivel difícil**, el lenguaje metafórico o abstracto provoca vacío semántico (*vocabulary mismatch*), lo que motiva el uso de embeddings en la **Etapa 3**.

### 1.5. Reglas de normalización lingüística (`src/nlp.py`)

1. **Limpieza de caracteres:** `\n`, `\r`, `\t` y espacios contiguos se reemplazan por un único espacio en blanco.
2. **Filtrado por categorías sintácticas (POS):**
   - **Conservados:** `NOUN`, `PROPN`, `VERB`, `AUX`, `ADJ`, `ADV`.
   - **Descartados:** `DET`, `ADP`, `CCONJ`, `SCONJ`, `PRON`, `PUNCT`, `SPACE`.
3. **Lematización y resolución de clíticos:** cada token aceptado pasa a `token.lemma_.lower()`; si spaCy separa enclíticos (ej. `meterse` -> `meter él`), se toma únicamente la raíz base (`meter`).
4. **Campos protegidos:** `title` y `keywords` se mantienen intactos.

---

## 2. Etapa 2: Pasajes (Clustering y Modelado de Temas clásico)

La carpeta `Passages/` extiende el proyecto sobre el corpus consolidado (`literature_raw_corpus.tsv`) con partición reproducible por capítulo (`train`: 357 / `dev`: 72 / `test`: 71, semilla `SEED = 3`), cinco niveles de normalización (`N0`–`N4`), trece recetas de representación vectorial (`R1`–`R3`, n-gramas, vocabulario, SVD), evaluación de 4 algoritmos (*K-Means*, *Agglomerative*, *LDA*, *NMF*) y consolidación en `Passages/TSV/Results/`.

### 2.1. Archivos que corresponden a la Etapa 2

- **Código fuente:** `Passages/split.py`, `Passages/normalize.py`, `Passages/explore_vocab.py`, `Passages/representation.py`, `Passages/kmeans.py`, `Passages/agglomerative.py`, `Passages/lda.py`, `Passages/nmf.py`, `Passages/results.py`, `Passages/interfaz.py`
- **Datos y resultados:** `Passages/TSV/documents.tsv`, `Passages/TSV/Normalized/`, `Passages/TSV/Exploration/`, `Passages/TSV/Results/`

### 2.2. Cómo ejecutar la Etapa 2 (Paso a paso)

Ejecutar los comandos desde la raíz del repositorio con el entorno virtual activado:

```bash
# 1. (Opcional: los TSV ya están generados) Regenerar partición, normalizaciones (N0-N4),
#    análisis exploratorio de vocabulario y verificar recetas de vectorización
python Passages/split.py
python Passages/normalize.py
python Passages/explore_vocab.py
python Passages/representation.py

# 2. Ejecutar los 4 algoritmos (cada uno guarda sus experimentos y figura en Passages/TSV/Results/<algoritmo>/)
python Passages/kmeans.py
python Passages/agglomerative.py
python Passages/lda.py
python Passages/nmf.py

# 3. Consolidar los resultados de los 4 algoritmos en Passages/TSV/Results/*.tsv
python Passages/results.py

# 4. Consultar clusters, pesos de temas y métricas en la interfaz CLI de Etapa 2
python Passages/interfaz.py pasaje 432        # cluster y temas de un pasaje
python Passages/interfaz.py resumen           # clusters y temas con palabras y pasajes
python Passages/interfaz.py resumen temas     # solo temas (o: resumen clustering)
python Passages/interfaz.py metricas          # receta, hiperparámetros y métricas de K38, A23, L43 y N19
python Passages/interfaz.py                   # menú interactivo
```

### 2.3. Guía de evaluación y entregables (Etapa 2)

| Requisito de evaluación | Dónde verlo en el repositorio | Detalles clave verificables |
| :--- | :--- | :--- |
| **1. Código fuente con Pipelines, entorno, semillas e instrucciones reproducibles** | [requirements.txt](requirements.txt)<br>[Passages/split.py](Passages/split.py)<br>[Passages/normalize.py](Passages/normalize.py)<br>[Passages/explore_vocab.py](Passages/explore_vocab.py)<br>[Passages/representation.py](Passages/representation.py)<br>[Passages/results.py](Passages/results.py)<br>[Passages/kmeans.py](Passages/kmeans.py)<br>[Passages/agglomerative.py](Passages/agglomerative.py)<br>[Passages/lda.py](Passages/lda.py)<br>[Passages/nmf.py](Passages/nmf.py)<br>[Passages/interfaz.py](Passages/interfaz.py) | • **Pipelines:** encapsulados con `scikit-learn` (`armar_vectorizador` en `representation.py`, ajustados solo sobre `train`).<br>• **Semilla fija:** `SEED = 3` compartida desde `representation.py` y `split.py`.<br>• **Entorno:** `pandas`, `spacy` (`es_core_news_lg`), `scikit-learn==1.7.2`, `numpy`. |
| **2. `documents.tsv`** | [Passages/TSV/documents.tsv](Passages/TSV/documents.tsv) | • 500 fragmentos (`train`: 357, `dev`: 72, `test`: 71) partidos por capítulo (`chapter_group`) sin fuga.<br>• Columnas iniciales: `fragment_id`, `book_id`, `title`, `author`, `text`, `split` + metadatos de Etapa 1.<br>• `text` conserva el pasaje literario original sin etiquetas objetivo. |
| **3. `clustering_results.tsv` + tamaños, top 10 palabras y pasajes representativos (`K-Means` y `Agglomerative`)** | Consolidados:<br>[clustering_results.tsv](Passages/TSV/Results/clustering_results.tsv)<br>[cluster_summary.tsv](Passages/TSV/Results/cluster_summary.tsv)<br><br>Por algoritmo:<br>[TSV/Results/kmeans/](Passages/TSV/Results/kmeans/) (`K38`)<br>[TSV/Results/agglomerative/](Passages/TSV/Results/agglomerative/) (`A23`) | • `clustering_results.tsv` incluye `experiment_id`, `algorithm`, `fragment_id`, `split`, `cluster_id`, `assignment_note`.<br>• En **Agglomerative (`A23`)**, `assignment_note` distingue `fit_predict on train only` (357 filas de `train`) de `approximate assignment (nearest centroid)` (72 de `dev` y 71 de `test`).<br>• `cluster_summary.tsv` reporta `size`, `top_words` (10 palabras originales) y `representative_passages` (`fragment_id`).<br>• Gráficas 2D: [figura1_kmeans_K38.png](Passages/TSV/Results/kmeans/figura1_kmeans_K38.png) · [figura1_agglomerative_A23.png](Passages/TSV/Results/agglomerative/figura1_agglomerative_A23.png). |
| **4. `topic_results.tsv` + palabras por tema, pasajes representativos, perplejidad (`LDA`) y error de reconstrucción (`NMF`)** | Consolidados:<br>[topic_results.tsv](Passages/TSV/Results/topic_results.tsv)<br>[topic_words.tsv](Passages/TSV/Results/topic_words.tsv)<br><br>Por algoritmo:<br>[TSV/Results/lda/](Passages/TSV/Results/lda/) (`L43`)<br>[TSV/Results/nmf/](Passages/TSV/Results/nmf/) (`N19`) | • `topic_results.tsv` contiene `experiment_id`, `algorithm`, `fragment_id`, `split`, `topic_id`, `topic_weight`.<br>• `topic_words.tsv` incluye las 10 palabras principales y pasajes representativos por tema.<br>• `metrics.tsv` registra `perplexity` para LDA y `reconstruction_error` para NMF. |
| **5. `experiments.tsv` (registro completo de los 4 métodos)** | Individuales (completos):<br>• [kmeans/experiments.tsv](Passages/TSV/Results/kmeans/experiments.tsv) (`K01`–`K61`, sel. `K38`)<br>• [agglomerative/experiments.tsv](Passages/TSV/Results/agglomerative/experiments.tsv) (`A01`–`A31`, sel. `A23`)<br>• [lda/experiments.tsv](Passages/TSV/Results/lda/experiments.tsv) (`L01`–`L43`, sel. `L43`)<br>• [nmf/experiments.tsv](Passages/TSV/Results/nmf/experiments.tsv) (`N01`–`N25`, sel. `N19`)<br><br>Consolidado:<br>• [Results/experiments.tsv](Passages/TSV/Results/experiments.tsv) y [Results/metrics.tsv](Passages/TSV/Results/metrics.tsv) | • Columnas: `experiment_id`, `task`, `method`, `recipe`, `normalization`, `representation`, `ngram_range`, `vocabulary`, `dim_reduction`, `hyperparameters`, `dev_metric`, `dev_value`, `selected`, `notes`.<br>• Registra todas las recetas, búsqueda de hiperparámetros, evidencia en `dev` (o `train` en Agglomerative) y decisión `selected` (`yes`/`no`). |
| **6. Reporte PDF** | Entrega externa / carpeta de reporte | • Reporte `ProjectReport_Stage2-Passages.pdf` con tablas, figuras, análisis de errores/limitaciones e integrantes del equipo. |

#### Resumen de scripts y experimentos seleccionados (Etapa 2)

| Tarea | Script | Carpeta de salida | Experimento seleccionado |
| :--- | :--- | :--- | :--- |
| Base y vectorización | `Passages/representation.py`, `Passages/results.py` | `Passages/TSV/` | Pipeline común (`SEED=3`) |
| Agglomerative Clustering | `Passages/agglomerative.py` | `Passages/TSV/Results/agglomerative/` | `A23` (de `A01`–`A31`) |
| K-Means | `Passages/kmeans.py` | `Passages/TSV/Results/kmeans/` | `K38` (de `K01`–`K61`) |
| LDA | `Passages/lda.py` | `Passages/TSV/Results/lda/` | `L43` (de `L01`–`L43`) |
| NMF | `Passages/nmf.py` | `Passages/TSV/Results/nmf/` | `N19` (de `N01`–`N25`) |
| Interfaz CLI (Etapa 2) | `Passages/interfaz.py` | Consola (`pasaje`, `resumen`, `metricas`) | — |

---

## 3. Etapa 3: Recuperación Semántica, BERTopic e Interfaz Integrada

La Etapa 3 incorpora modelos neuronales basados en **BGE-M3** (`BAAI/bge-m3`), modelado de temas semántico con **BERTopic**, comparación directa frente a las Etapas 1 y 2, y una interfaz CLI unificada en la raíz (`interfaz.py`).

### 3.1. Archivos que corresponden a la Etapa 3

- **Tarea A (Recuperación semántica):** `Semantic/embeddings.py`, `Semantic/retrieval.py`, `Semantic/evaluation.py`, `Semantic/case_analysis.py`, `Semantic/TSV/`
- **Tarea B (Modelado de temas semántico):** `Topics/bertopic_run.py`, `Topics/topic_evaluation.py`, `Topics/visualize_bertopic.py`, `Topics/models/`, `Topics/figures/`, `Topics/TSV/`
- **CLI integrada (Etapas 1 + 2 + 3):** `interfaz.py`

---

### 3.2. Cómo ejecutar la Etapa 3 (Paso a paso)

Ejecutar los comandos desde la raíz del repositorio con el entorno virtual activado:

```bash
# 1. (Tarea A - Opcional: document_embeddings.npz ya está generado) Verificar CUDA y generar embeddings BGE-M3
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python Semantic/embeddings.py

# 2. (Tarea A) Probar recuperación semántica, evaluar benchmark vs. TF-IDF e inspeccionar casos
python Semantic/retrieval.py -q "Una sociedad donde las autoridades vigilan constantemente a sus ciudadanos"
python -m Semantic.evaluation
python Semantic/case_analysis.py
python Semantic/case_analysis.py Q13 --full

# 3. (Tarea B) Entrenar BERTopic (BT01 y BT02), evaluar coherencia/casos y generar gráficas
python Topics/bertopic_run.py
python Topics/topic_evaluation.py
python Topics/visualize_bertopic.py --model BT01

# 4. Consultar todo (Etapas 1, 2 y 3) desde la interfaz CLI integrada
python interfaz.py                                            # menú interactivo
python interfaz.py buscar -m ambos --query-id Q13             # consulta del benchmark lado a lado
python interfaz.py buscar -m ambos -q "sociedad vigilada"     # consulta libre léxica vs. semántica
python interfaz.py pasaje 281                                 # tópico BERTopic y comparación Etapa 2
python interfaz.py comparar                                   # tablas comparativas de recuperación y temas
```

---

### 3.3. Tarea A — Recuperación semántica con embeddings (`Semantic/`)

Amplía la recuperación de información mediante embeddings densos generados con **BGE-M3** (`BAAI/bge-m3`) sobre los 500 fragmentos originales sin normalización lingüística ni ajuste fino, permitiendo recuperar pasajes por similitud de significado.

*Nota:* El modelo `BAAI/bge-m3` se descarga la primera vez que se ejecuta y puede correr en CPU o GPU (CUDA). Las versiones empleadas en el experimento están documentadas en [embeddings_metadata.json](Semantic/TSV/embeddings_metadata.json).

#### Guía de evaluación y entregables (Tarea A)

| Requisito | Archivo en el repositorio | Detalles verificables |
| :--- | :--- | :--- |
| Generación de embeddings | [Semantic/embeddings.py](Semantic/embeddings.py) | Utiliza los 500 fragmentos de `literature_raw_corpus.tsv`, sin normalización ni ajuste fino. |
| Embeddings y metadatos | [document_embeddings.npz](Semantic/TSV/document_embeddings.npz) · [embeddings_metadata.json](Semantic/TSV/embeddings_metadata.json) | Matriz `500 × 1024`, identificadores originales, checkpoint, semilla, hardware, versiones y tiempo. |
| Recuperación semántica | [Semantic/retrieval.py](Semantic/retrieval.py) | Codifica la consulta y obtiene el Top-10 por similitud coseno. |
| Evaluación y comparación | [Semantic/evaluation.py](Semantic/evaluation.py) | Reutiliza `queries.tsv`, `qrels.tsv` y las métricas de [src/benchmark.py](src/benchmark.py). |
| Ranking semántico | [embeddings_rankings.tsv](Semantic/TSV/embeddings_rankings.tsv) | 150 resultados: 10 documentos por consulta (`query_id`, `document_id`, `rank`, `score`). |
| Comparación por consulta | [retrieval_comparison.tsv](Semantic/TSV/retrieval_comparison.tsv) | 30 registros con `P@10`, `R@10`, `F1@10`, `RR` y `nDCG@10` para BGE-M3 y TF-IDF. |
| Promedios de evaluación | [retrieval_averages.tsv](Semantic/TSV/retrieval_averages.tsv) | Resultados globales y por nivel de dificultad. |
| Análisis cualitativo | [Semantic/case_analysis.py](Semantic/case_analysis.py) | Compara rankings, posiciones y fragmentos relevantes de ambos métodos. |

#### Configuración del experimento (Tarea A)

| Parámetro | Valor |
| :--- | :--- |
| Modelo preentrenado | `BAAI/bge-m3` |
| Corpus | `literature_raw_corpus.tsv` (500 documentos) |
| Dimensión del embedding | 1024 |
| Límite de tokens del modelo | 8192 |
| Máximo de tokens por fragmento | 1443 (promedio: 779.118) |
| Normalización L2 de vectores | Sí (similitud coseno = producto punto) |
| División de fragmentos (*chunking*) | No |
| Semilla / Tamaño de lote | `42` / `4` |
| Hardware utilizado | NVIDIA GeForce RTX 4070 Ti (CUDA) |
| Tiempo de generación de embeddings | 20.23 s |
| Modelo léxico de referencia | TF-IDF con unigramas (Etapa 1) |

#### Resultados del benchmark oficial (Tarea A)

Se evalúan las mismas 15 consultas (`queries.tsv`) y juicios (`qrels.tsv`) de la Etapa 1, tomando [rankings_tfidf_unigram.tsv](results/benchmark/rankings_tfidf_unigram.tsv) como línea base.

##### Promedios globales

| Modelo | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF (unigramas)** | **0.3333** | **0.3333** | **0.3333** | **0.5796** | **0.3994** |
| BGE-M3 | 0.2533 | 0.2533 | 0.2533 | 0.5729 | 0.3336 |

##### Resultados por dificultad

| Dificultad | Modelo | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fácil | TF-IDF | 0.3800 | 0.3800 | 0.3800 | 0.7500 | 0.4552 |
| Fácil | BGE-M3 | 0.3200 | 0.3200 | 0.3200 | 0.7000 | 0.4082 |
| Media | TF-IDF | 0.5400 | 0.5400 | 0.5400 | 0.8667 | 0.6496 |
| Media | BGE-M3 | 0.3000 | 0.3000 | 0.3000 | 0.6900 | 0.4219 |
| Difícil | TF-IDF | 0.0800 | 0.0800 | 0.0800 | 0.1222 | 0.0935 |
| Difícil | **BGE-M3** | **0.1400** | **0.1400** | **0.1400** | **0.3286** | **0.1707** |

TF-IDF conserva mejores resultados globales y en los niveles fácil y medio; **BGE-M3** supera al modelo léxico en todas las métricas del nivel **difícil** (+82.6 % aproximado en `nDCG@10`).

#### Análisis de casos representativos y conclusión (Tarea A)

| Consulta | nDCG@10 TF-IDF | nDCG@10 BGE-M3 | Diferencia (BGE-M3 − TF-IDF) | Interpretación |
| :--- | ---: | ---: | ---: | :--- |
| Q02 | 0.2279 | 0.5677 | +0.3398 | BGE-M3 recupera 6 documentos relevantes frente a 3 de TF-IDF; posiciona el fragmento 492 en 1.º lugar (vs. 7.º). |
| Q13 | 0.0000 | 0.2681 | +0.2681 | BGE-M3 identifica la huida de Odiseo de la cueva de Polifemo (fragmentos 137 y 136 en pos. 4 y 6); TF-IDF no recupera relevantes. |
| Q07 | 0.6536 | 0.3093 | -0.3443 | TF-IDF posiciona mejor textos sobre razón y sentidos (fragmentos 255 y 213 en pos. 2 y 3, vs. 6 y 5 en BGE-M3). |

- **Conclusión:** El modelo semántico mejora `nDCG@10` en 5 consultas, empeora en 9 y empata en 1. La recuperación léxica mantiene la ventaja global cuando hay términos específicos, mientras que BGE-M3 aporta valor cuando existe desajuste de vocabulario en consultas difíciles.

---

### 3.4. Tarea B — Modelado de temas semántico con BERTopic (`Topics/`)

Aplica **BERTopic** sobre los 500 fragmentos literarios reutilizando los embeddings normalizados de `BAAI/bge-m3` generados en la Tarea A ([document_embeddings.npz](Semantic/TSV/document_embeddings.npz)), sin división train/dev/test ni ajuste fino. Se comparan dos configuraciones (`BT01` y `BT02`) frente a los modelos seleccionados de la Etapa 2 (**LDA `L43`** y **NMF `N19`**).

#### Guía de evaluación y entregables (Tarea B)

| Requisito | Archivo en el repositorio | Detalles verificables |
| :--- | :--- | :--- |
| Entrenamiento BERTopic (`BT01`, `BT02`) | [Topics/bertopic_run.py](Topics/bertopic_run.py) | Reutiliza los 500 embeddings BGE-M3 con `language="multilingual"`, `UMAP(seed=42)`, `HDBSCAN(min_samples=5)` y `CountVectorizer` con stopwords en español de spaCy. |
| Registro de experimentos | [bertopic_experiments.tsv](Topics/TSV/bertopic_experiments.tsv) · [bertopic_run_metadata.json](Topics/TSV/bertopic_run_metadata.json) | Parámetros, hardware (`macOS arm64` / Python `3.12.16`), versiones, tiempos (`4.61 s` en `BT01`, `0.88 s` en `BT02`) y tasas de outliers. |
| Asignaciones de tópicos | [topic_assignments.tsv](Topics/TSV/topic_assignments.tsv) | 1000 filas (`500` de `BT01` + `500` de `BT02`) con `document_id`, `model`, `topic_id` (soporta `-1`). |
| Representaciones y nombres manuales | [topic_representations.tsv](Topics/TSV/topic_representations.tsv) · [bertopic_representative_docs.tsv](Topics/TSV/bertopic_representative_docs.tsv) | 10 unigramas originales por tópico (` \| `) para `BT01`, `BT02`, `LDA` (`L43`) y `NMF` (`N19`), más `topic_name` manual. |
| Evaluación comparativa | [Topics/topic_evaluation.py](Topics/topic_evaluation.py) · [topic_comparison.tsv](Topics/TSV/topic_comparison.tsv) · [topic_evaluation_metadata.json](Topics/TSV/topic_evaluation_metadata.json) | Evalúa `C_v`, `NPMI`, diversidad y `outlier_rate` con vocabulario común y elegibilidad de 10 palabras válidas. |
| Análisis comparativo de pasajes | [topic_passage_cases.tsv](Topics/TSV/topic_passage_cases.tsv) | Compara 6 pasajes representativos y casos límite entre `LDA` (`L43`), `NMF` (`N19`) y `BERTopic` (`BT01`/`BT02`). |
| Visualizaciones | [Topics/visualize_bertopic.py](Topics/visualize_bertopic.py) · [Topics/figures/](Topics/figures/) | Mapa intertópico y gráfica de barras `c-TF-IDF` para `BT01` (`.html` y `.png`). |

**Configuración fija:** `SEED = 42`, `UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42)`, `HDBSCAN(min_samples=5, metric="euclidean", prediction_data=True)`, `CountVectorizer(stop_words=sorted(STOP_WORDS), ngram_range=(1, 1))`, `language="multilingual"` (conserva acentos y `ñ`). Única variación: `min_cluster_size=10` en `BT01` vs. `20` en `BT02`.

#### Resultados: comparación Stage II vs. BERTopic

Con diccionario de referencia construido sobre los 500 textos crudos (`23,126` términos únicos) y elegibilidad de 10 palabras únicas presentes en dicho diccionario:

| Modelo | Tópicos | Elegibles | Coherencia `C_v` | `NPMI` | Diversidad | Tasa de outliers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LDA (`L43`)** | 5 | 0 | N/A | N/A | N/A | N/A |
| **NMF (`N19`)** | 8 | 2 | 0.7378 | 0.0554 | 0.9000 | N/A |
| **BT01 (`min_cluster_size=10`)** | 5 | 5 | 0.6785 | **0.0819** | **0.9200** | 0.0000 |
| **BT02 (`min_cluster_size=20`)** | 5 | 5 | 0.6785 | **0.0819** | **0.9200** | 0.0000 |

- **`LDA (L43)` (`0/5` elegibles → `N/A`):** utilizó `N2` (filtrado POS sin stopwords ni lematización), por lo que predominan palabras funcionales (`es`, `había`, `era`, `también`, `ser`, `ya`).
- **`NMF (N19)` (`2/8` elegibles → 25 %):** utilizó `N4` (lematización sin `PROPN`); solo 2 tópicos políticos/bélicos (`2` y `7`) conservan 10 palabras válidas sin lematizar/stopwords, por lo que su `C_v` (`0.7378`) no es comparable directamente.
- **`BT01` y `BT02` (`5/5` elegibles → 100 %):** producen exactamente la misma partición de 5 tópicos sin outliers (`0.0000`), superando a `NMF` en `NPMI` (`0.0819` vs. `0.0554`) y diversidad (`0.9200` vs. `0.9000`).

#### Interpretación manual de tópicos (`BT01` / `BT02`)

| ID | Pasajes | Palabras representativas (`c-TF-IDF`) | Nombre manual asignado |
| :---: | ---: | :--- | :--- |
| `0` | 104 | `pueblo \| política \| alemania \| guerra \| alemán \| movimiento \| lucha \| nación \| nacional \| judío` | Nacionalismo, ideología política y conflicto |
| `1` | 102 | `tomás \| teresa \| sabina \| franz \| vida \| hombre \| amor \| mujer \| karenin \| madre` | Relaciones amorosas, deseo y dilemas existenciales |
| `2` | 100 | `odiseo \| telémaco \| zeus \| dioses \| palacio \| pretendientes \| oh \| tierra \| casa \| hombres` | Épica homérica, dioses y regreso de Odiseo |
| `3` | 100 | `winston \| partido \| brien \| julia \| podía \| años \| parecía \| telepantalla \| guerra \| cara` | Totalitarismo, vigilancia y resistencia en 1984 |
| `4` | 94 | `sofía \| hilde \| alberto \| madre \| mundo \| vida \| filosofía \| naturaleza \| hombre \| razón` | Historia de la filosofía y trama epistolar (Sofía) |

#### Casos comparativos de pasajes (Stage II vs. BERTopic)

| ID | Obra (capítulo) | LDA (`L43`) | NMF (`N19`) | BERTopic (`BT01`/`BT02`) | Resultado y análisis |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **481** | *1984* (Parte Tres, cap. II) | T1 (`0.9962`) | T3 (`0.1045`) | **T3** | **Mejora frente a LDA:** `LDA` fusiona *1984* y Kundera en T1; `BERTopic` aísla el universo distópico en T3, mientras `NMF` capta el subtema de dolor/interrogatorio. |
| **125** | *La Odisea* (Canto VII) | T4 (`0.7835`) | T1 (`0.1332`) | **T2** | **Equivalencia:** los tres modelos identifican con nitidez el tópico épico homérico por su léxico específico. |
| **240** | *El mundo de Sofía* (La Edad Media) | T0 (`0.7724`) | T0 (`0.1270`) | **T4** | **Equivalencia positiva:** los tres ubican el pasaje en el entorno familiar y epistolar de Sofía. |
| **9** | *La insoportable levedad del ser* (Cap. 12) | T1 (`0.6924`) | **T6 (`0.0674`)** | T1 | **Tema minoritario:** `LDA` y `BERTopic` asignan el eje principal de Tomás/Teresa; `NMF` detecta en T6 el subtema de prensa, policía y ocupación rusa. |
| **281** | *El mundo de Sofía* (Marx) | T2 (`0.5229`) / T3 (`0.475`) | T4 (`0.0916`) / T2 (`0.026`) | **T0** | **Caso ambiguo inter-obra:** `LDA`/`NMF` reflejan filosofía + política; `BERTopic` lo mueve de Sofía (`T4`) a `T0` por contenido político-social, aunque el léxico c-TF-IDF de `T0` está dominado por *Mi Lucha*. |
| **286** | *El mundo de Sofía* (Freud) | T2 (`0.6127`) | T4 (`0.0878`) | **T1** | **Reasignación semántica:** los embeddings acercan el psicoanálisis freudiano al tema psicológico-afectivo de Kundera (`T1`); `LDA` y `NMF` lo conservan en filosofía. |

#### Visualizaciones (`BT01`)

Disponibles en [Topics/figures/](Topics/figures/) en HTML interactivo y PNG:

![Mapa intertópico BT01](Topics/figures/bt01_intertopic_distance_map.png)
![Top-10 palabras por tópico BT01](Topics/figures/bt01_topic_barchart.png)

#### Limitaciones observadas en Tarea B

1. **Alineación obra–tópico por embeddings de pasaje completo:** con fragmentos largos (~530 palabras) y nombres propios conservados, UMAP+HDBSCAN separa principalmente las 5 obras (con 6 pasajes filosóficos de *El mundo de Sofía* reasignados a `0` y `1`), sin subdividir subtemas internos dentro de una novela como sí logra `NMF` (`k=8`, sin `PROPN`).
2. **Invarianza entre `BT01` y `BT02`:** cambiar `min_cluster_size` de `10` a `20` no modifica clusters ni produce outliers porque la densidad de los 5 bloques en UMAP supera ambos umbrales.
3. **Comparabilidad parcial frente a Etapa 2:** las diferencias de normalización (`N2` en LDA, `N4` lematizada en NMF y texto crudo con `STOP_WORDS` en BERTopic) reducen la elegibilidad de `LDA` (`0/5`) y `NMF` (`2/8`) bajo un diccionario común sin lematizar.

---

### 3.5. Interfaz CLI integrada ([interfaz.py](interfaz.py))

Integra en una sola herramienta de línea de comandos las **tres etapas**: recuperación léxica de la **Etapa 1** (`tfidf_unigram`), recuperación semántica de la **Etapa 3** (`BAAI/bge-m3`), modelado de temas BERTopic (`BT01`/`BT02` con nombres manuales y detección de outliers `-1`) y resultados de la **Etapa 2** (`LDA L43`, `NMF N19`, `K-Means K38`, `Agglomerative A23`).

#### Referencia completa de comandos (`interfaz.py`)

```bash
# Modo interactivo (menú con todas las acciones)
python interfaz.py

# 1. Alternar entre recuperación léxica, semántica o ambas (consulta libre)
python interfaz.py buscar -m semantico -q "Una sociedad vigilada donde el pensamiento es castigado"
python interfaz.py buscar -m lexica -q "Una sociedad vigilada donde el pensamiento es castigado"
python interfaz.py buscar -m ambos -q "Una sociedad vigilada donde el pensamiento es castigado"

# 2. Consultar cualquiera de las 15 consultas del benchmark (Q01–Q15) lado a lado
python interfaz.py buscar -m ambos --query-id Q13

# 3. Inspeccionar un pasaje: tópico BERTopic, nombre manual, palabras y comparación Etapa 2
python interfaz.py pasaje 281
python interfaz.py pasaje 481 --modelo BT01

# 4. Mostrar tablas comparativas de recuperación y modelado de temas
python interfaz.py comparar
python interfaz.py comparar recuperacion
python interfaz.py comparar temas
```

*Nota:* Las búsquedas sobre consultas del benchmark (`--query-id`), la inspección de pasajes (`pasaje`) y las comparaciones (`comparar`) operan directamente sobre los archivos `.tsv` ya generados sin requerir descarga de modelos. Para consultas libres (`-q`) en modo `lexica` se requiere el modelo de spaCy (`python -m spacy download es_core_news_lg`), y en modo `semantico` el checkpoint `BAAI/bge-m3`.

---

## Referencias técnicas

Para una revisión exhaustiva de los diseños, contratos de datos y notas de desarrollo, consultar la carpeta `docs/`:

- [ARCHITECTURE.md](docs/ARCHITECTURE.md): Diagrama de arquitectura y flujo de datos modular.
- [CORPUS_SPEC.md](docs/CORPUS_SPEC.md): Esquema de datos y especificaciones técnicas de las obras.
- [NLP_PIPELINE.md](docs/NLP_PIPELINE.md): Especificación del pipeline lingüístico.
- [SPACY_CONSIDERATIONS.md](docs/SPACY_CONSIDERATIONS.md): Análisis de sesgos y limitaciones lematizadoras.
- [AGENT_NOTES.md](docs/AGENT_NOTES.md): Bitácora de contexto técnico y decisiones de ingeniería.
