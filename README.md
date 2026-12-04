# LiteratureRetrieval

> **Guía rápida de revisión (Etapa 2 — "Passages"):** La primera sección mapea directamente cada punto de **11. Required deliverables** a los archivos exactos dentro del repositorio. Debajo se conserva íntegra la documentación técnica original del proyecto.

---

## 1. Guía de evaluación y entregables (Etapa 2: Pasajes)

Tabla de verificación directa frente a los entregables requeridos:

| Requisito de evaluación | Dónde verlo en el repositorio | Detalles clave verificables |
| :--- | :--- | :--- |
| **1. Código fuente con Pipelines, entorno, semillas e instrucciones reproducibles** | [requirements.txt](requirements.txt)<br>[Passages/split.py](Passages/split.py)<br>[Passages/normalize.py](Passages/normalize.py)<br>[Passages/explore_vocab.py](Passages/explore_vocab.py)<br>[Passages/representation.py](Passages/representation.py)<br>[Passages/results.py](Passages/results.py)<br>[Passages/kmeans.py](Passages/kmeans.py)<br>[Passages/agglomerative.py](Passages/agglomerative.py)<br>[Passages/lda.py](Passages/lda.py)<br>[Passages/nmf.py](Passages/nmf.py)<br>[Passages/interfaz.py](Passages/interfaz.py) | • **Pipelines:** encapsulados con `scikit-learn` (`armar_vectorizador` en `representation.py`, ajustados solo sobre `train`).<br>• **Semilla fija:** `SEED = 3` compartida desde `representation.py` y `split.py`.<br>• **Entorno:** `pandas`, `spacy` (`es_core_news_lg`), `scikit-learn==1.7.2`, `numpy` (ver instrucciones de reproducción abajo). |
| **2. `documents.tsv`** | [Passages/TSV/documents.tsv](Passages/TSV/documents.tsv) | • 500 fragmentos (`train`: 357, `dev`: 72, `test`: 71) partidos por capítulo (`chapter_group`) sin fuga.<br>• Columnas iniciales: `fragment_id`, `book_id`, `title`, `author`, `text`, `split` + metadatos de Etapa 1.<br>• `text` conserva el pasaje literario original sin etiquetas objetivo. |
| **3. `clustering_results.tsv` + tamaños, top 10 palabras y pasajes representativos (K-Means y Agglomerative)** | Consolidados:<br>[clustering_results.tsv](Passages/TSV/Results/clustering_results.tsv)<br>[cluster_summary.tsv](Passages/TSV/Results/cluster_summary.tsv)<br><br>Por algoritmo:<br>[TSV/Results/kmeans/](Passages/TSV/Results/kmeans/) (`K38`)<br>[TSV/Results/agglomerative/](Passages/TSV/Results/agglomerative/) (`A23`) | • `clustering_results.tsv` incluye `experiment_id`, `algorithm`, `fragment_id`, `split`, `cluster_id`, `assignment_note`.<br>• En **Agglomerative (`A23`)**, `assignment_note` distingue explícitamente `fit_predict on train only` (357 filas de `train`) de `approximate assignment (nearest centroid)` (72 de `dev` y 71 de `test`).<br>• `cluster_summary.tsv` reporta `size`, `top_words` (10 palabras originales) y `representative_passages` (`fragment_id`).<br>• Gráficas 2D: [figura1_kmeans_K38.png](Passages/TSV/Results/kmeans/figura1_kmeans_K38.png) · [figura1_agglomerative_A23.png](Passages/TSV/Results/agglomerative/figura1_agglomerative_A23.png). |
| **4. `topic_results.tsv` + palabras por tema, pasajes representativos, perplejidad (LDA) y error de reconstrucción (NMF)** | Consolidados:<br>[topic_results.tsv](Passages/TSV/Results/topic_results.tsv)<br>[topic_words.tsv](Passages/TSV/Results/topic_words.tsv)<br><br>Por algoritmo:<br>[TSV/Results/lda/](Passages/TSV/Results/lda/) (`L43`)<br>[TSV/Results/nmf/](Passages/TSV/Results/nmf/) (`N19`) | • `topic_results.tsv` contiene `experiment_id`, `algorithm`, `fragment_id`, `split`, `topic_id`, `topic_weight`.<br>• `topic_words.tsv` incluye las 10 palabras principales y pasajes representativos por tema.<br>• `metrics.tsv` registra `perplexity` para LDA y `reconstruction_error` para NMF. |
| **5. `experiments.tsv` (registro completo de los 4 métodos)** | Individuales (completos):<br>• [kmeans/experiments.tsv](Passages/TSV/Results/kmeans/experiments.tsv) (`K01`–`K61`, sel. `K38`)<br>• [agglomerative/experiments.tsv](Passages/TSV/Results/agglomerative/experiments.tsv) (`A01`–`A31`, sel. `A23`)<br>• [lda/experiments.tsv](Passages/TSV/Results/lda/experiments.tsv) (`L01`–`L43`, sel. `L43`)<br>• [nmf/experiments.tsv](Passages/TSV/Results/nmf/experiments.tsv) (`N01`–`N25`, sel. `N19`)<br><br>Consolidado:<br>• [Results/experiments.tsv](Passages/TSV/Results/experiments.tsv) y [Results/metrics.tsv](Passages/TSV/Results/metrics.tsv) | • Columnas: `experiment_id`, `task`, `method`, `recipe`, `normalization`, `representation`, `ngram_range`, `vocabulary`, `dim_reduction`, `hyperparameters`, `dev_metric`, `dev_value`, `selected`, `notes`.<br>• Cada archivo registra todas las recetas (`N0`–`N4`, `R1`–`R3`, n-gramas, vocabulario, SVD), búsqueda de hiperparámetros, evidencia en `dev` (o `train` en Agglomerative) y decisión `selected` (`yes`/`no`). |
| **6. Reporte PDF** | Entrega externa / carpeta de reporte | • Reporte `ProjectReport_Stage2-Passages.pdf` con tablas, figuras, análisis de errores/limitaciones e integrantes del equipo. |

### Reproducción rápida (Etapa 2)

```bash
# 1. Instalar dependencias (Python >= 3.10 recomendado)
pip install -r requirements.txt
python -m spacy download es_core_news_lg

# 2. (Opcional: los TSV ya están generados) Regenerar partición, normalización y análisis exploratorio
python Passages/split.py
python Passages/normalize.py
python Passages/explore_vocab.py
python Passages/representation.py

# 3. Ejecutar los 4 algoritmos (cada uno guarda en Passages/TSV/Results/<algoritmo>/)
python Passages/kmeans.py
python Passages/agglomerative.py
python Passages/lda.py
python Passages/nmf.py

# 4. Consolidar los 4 algoritmos en Passages/TSV/Results/*.tsv
python Passages/results.py

# 5. Consultar clusters, pesos de temas y métricas en la interfaz CLI
python Passages/interfaz.py pasaje 432        # cluster y temas de un pasaje
python Passages/interfaz.py resumen           # clusters y temas con palabras y pasajes
python Passages/interfaz.py resumen temas     # solo temas (o: resumen clustering)
python Passages/interfaz.py metricas          # receta, hiperparámetros y métricas de K38, A23, L43 y N19
python Passages/interfaz.py                   # menú interactivo
```

---

## 2. Documentación completa del proyecto (Etapa 1 y Etapa 2)

Sistema integral de recuperacion de informacion (Information Retrieval - IR) sobre textos literarios, basado en el Modelo de Espacio Vectorial (Vector Space Model - VSM) y similitud coseno para la practica de Procesamiento de Lenguaje Natural (PLN).

El sistema permite indexar, normalizar, representar vectorialmente, consultar y evaluar sistematicamente un corpus literario de 500 fragmentos (~500 palabras por fragmento) distribuidos equitativamente entre 5 obras fundamentales de la literatura universal:

1. **La insoportable levedad del ser** (Milan Kundera) - Fragmentos 1 al 100
2. **La Odisea** (Homero) - Fragmentos 101 al 200
3. **El mundo de Sofia** (Jostein Gaarder) - Fragmentos 201 al 300
4. **Mi Lucha** (Adolf Hitler) - Fragmentos 301 al 400
5. **1984** (George Orwell) - Fragmentos 401 al 500

---

## Estructura del proyecto

```text
LiteratureRetrieval/
│
├── corpus/                                 # Archivos fuente originales (.csv y .tsv) por obra
│   ├── 1984/                               # 1984 (George Orwell)
│   ├── ElMundoDeSofia/                     # El mundo de Sofia (Jostein Gaarder)
│   ├── Levedad/                            # La insoportable levedad del ser (Milan Kundera)
│   ├── MiLucha/                            # Mi Lucha (Adolf Hitler)
│   └── Odisea/                             # La Odisea (Homero)
│
├── src/                                    # Codigo fuente modular
│   ├── __init__.py
│   ├── corpus.py                           # Fase 1: Ingestion, unificacion y consolidacion del corpus
│   ├── nlp.py                              # Fases 2 y 3: Normalizacion linguistica con spaCy
│   ├── vsm.py                              # Fase 4: Vectorizacion y modelos VSM (6 configuraciones)
│   ├── retrieval.py                        # Fase 5: Motor de busqueda por similitud coseno
│   └── benchmark.py                        # Fase 6: Evaluacion del benchmark y metricas de IR
│
├── main.py                                 # Interfaz de linea de comandos (CLI) principal
├── requirements.txt                        # Dependencias del proyecto
│
├── literature_raw_corpus.tsv               # Corpus crudo consolidado (Fase 1, 500 filas + cabecera)
├── literature_normalized_corpus.tsv        # Corpus lematizado y filtrado (Fase 2)
│
├── models/                                 # Modelos entrenados y serializados (.pkl)
│   ├── binary_unigram.pkl
│   ├── binary_bigram.pkl
│   ├── frequency_unigram.pkl
│   ├── frequency_bigram.pkl
│   ├── tfidf_unigram.pkl
│   ├── tfidf_bigram.pkl
│   └── csv/                                # Exportaciones en CSV de las matrices de termino-documento
│
├── queries.tsv                             # Conjunto de 15 consultas de prueba (Fases 5 y 6)
├── qrels.tsv                               # Juicios de relevancia ground-truth (escala 0, 1, 2)
├── rankings.tsv                            # Ranking oficial Top-10 generado por la mejor configuracion
├── combined_view.tsv                       # Ranking oficial combinado con los juicios de relevancia
│
├── results/                                # Salidas de recuperacion y evaluacion
│   ├── <timestamp>_<slug>_<repr>_<feat>.txt # Resultados detallados de consultas individuales
│   └── benchmark/                          # Reportes detallados del benchmark
│       ├── metrics_by_config.tsv           # Promedios comparativos de las 6 configuraciones (Tabla 9)
│       ├── metrics_by_query.tsv            # Desglose de metricas por consulta y configuracion (Tabla 10)
│       ├── metrics_by_level.tsv            # Metricas desglosadas por nivel de dificultad (Tabla 11)
│       ├── rankings_<config>.tsv           # Rankings Top-10 de cada configuracion
│       └── combined_view_<config>.tsv      # Vista combinada ranking + relevancia por configuracion
│
├── tools/                                  # Scripts auxiliares y herramientas de desarrollo
│   ├── ver_pkl.py                          # Inspeccion y exportacion de modelos .pkl a CSV
│   ├── epubtxt.py                          # Extraccion de texto plano desde archivos EPUB
│   ├── filter.py                           # Segmentacion y filtrado de fragmentos
│   └── keywords.py                         # Generacion de palabras clave por obra
│
├── Passages/                               # Etapa 2: Clustering y modelado de temas sobre pasajes
│   ├── split.py                            # Particion reproducible train / dev / test por capitulo
│   ├── normalize.py                        # 5 niveles de normalizacion (N0 - N4) con spaCy
│   ├── explore_vocab.py                    # Analisis exploratorio de vocabulario y varianza SVD
│   ├── representation.py                   # 13 recetas y constructor comun de vectorizadores
│   ├── results.py                          # Funciones compartidas de guardado y consolidacion TSV
│   ├── kmeans.py                           # Experimentos y evaluacion de K-Means
│   ├── agglomerative.py                    # Experimentos y evaluacion de Agglomerative Clustering
│   ├── lda.py                              # Experimentos y evaluacion de LDA
│   ├── nmf.py                              # Experimentos y evaluacion de NMF
│   ├── interfaz.py                         # Interfaz CLI para consultar clusters, temas y metricas
│   └── TSV/                                # Particiones, corpus normalizados y resultados por metodo
│
└── docs/                                   # Documentacion tecnica detallada
    ├── README.md                           # Indice de la documentacion
    ├── ARCHITECTURE.md                     # Arquitectura de software y flujo de datos
    ├── CORPUS_SPEC.md                      # Especificacion de columnas y obras
    ├── NLP_PIPELINE.md                     # Reglas del pipeline de normalizacion
    ├── SPACY_CONSIDERATIONS.md             # Consideraciones y sesgos del modelo linguistico
    └── AGENT_NOTES.md                      # Notas tecnicas de contexto para desarrolladores
```

---

## Requisitos e instalacion

Se requiere Python 3.9 o superior.

### 1. Clonar el repositorio y preparar el entorno virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

En sistemas Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3. Descargar el modelo en espanol de spaCy

Se recomienda el modelo grande (`lg`) para maxima precision lematizadora y sintactica:
```bash
python -m spacy download es_core_news_lg
```

*Nota*: El pipeline cuenta con tolerancia automatica a fallos; si `es_core_news_lg` no esta presente, intentara cargar `es_core_news_md` o `es_core_news_sm`.

---

## Modo de uso: Paso a paso por fases

El sistema puede gestionarse de forma centralizada a traves del CLI principal `main.py` o mediante llamadas modulares dedicadas.

### Fase 1: Consolidar el corpus crudo

Examina recursivamente todos los archivos de corpus en `corpus/`, maneja codificaciones con BOM (`utf-8-sig`), estandariza separadores heterogeneos (comas y tabuladores), descarta columnas no estandar y preserva los identificadores originales del 1 al 500 y las columnas oficiales (`fragment_id`, `book_id`, `title`, `author`, `chapter/position`, `text`, `language`, `source`, `url`, `keywords`).

```bash
python main.py --phase1
```

Genera el archivo: `literature_raw_corpus.tsv` (500 registros + cabecera).

---

### Fase 2: Normalizar el corpus linguisticamente

Toma `literature_raw_corpus.tsv` y procesa el campo `text` mediante spaCy en lotes (`nlp.pipe(batch_size=100)`). Aplica limpieza de caracteres, filtrado estricto por categorias sintacticas (POS), eliminacion de puntuacion y simbolos, separacion de pronombres encliticos y lematizacion en minusculas. Conserva intactos los campos `title` y `keywords`.

```bash
python main.py --phase2
```

Genera el archivo: `literature_normalized_corpus.tsv`.

---

### Ejecutar Fases 1 y 2 consecutivamente

Para regenerar ambos datasets de forma continua:

```bash
python main.py --all
```

*(Si no se pasan argumentos a `main.py`, se ejecuta `--all` por defecto).*

---

### Fase 3: Probar normalizacion de una consulta libre

Permite verificar como el pipeline linguistico normaliza, filtra y lematiza una consulta de texto libre en lenguaje natural:

```bash
python main.py --query "descripcion de una tormenta violenta en alta mar"
```

Salida en consola:
- Consulta original
- Tokens conservados y lematizados
- Texto final normalizado listo para vectorizacion

---

### Fase 4: Construccion de representaciones VSM (Modelos vectoriales)

Entrena las 6 configuraciones oficiales de representacion en espacio vectorial sobre el corpus normalizado utilizando `scikit-learn`:

- **Representaciones**: Frecuencia (`CountVectorizer`), Binaria (`CountVectorizer(binary=True)`), TF-IDF (`TfidfVectorizer`).
- **Caracteristicas**: Unigramas (`ngram_range=(1, 1)`), Bigramas (`ngram_range=(2, 2)`).

Ejecucion directa:
```bash
python -m src.vsm
```

O con rutas personalizadas:
```bash
python -m src.vsm --input literature_normalized_corpus.tsv --out models
```

Cada configuracion guarda su vectorizador entrenado, matriz dispersa y lista de identificadores en `models/<representacion>_<n-grama>.pkl`:
- `models/frequency_unigram.pkl`
- `models/frequency_bigram.pkl`
- `models/binary_unigram.pkl`
- `models/binary_bigram.pkl`
- `models/tfidf_unigram.pkl`
- `models/tfidf_bigram.pkl`

#### Inspeccion y exportacion de modelos a CSV

Para inspeccionar las dimensiones, vocabulario, dispersion de ceros y exportar matrices a formato CSV:

```bash
# Exporta un archivo CSV con las ternas (fragment_id, termino, valor) omitiendo ceros:
python tools/ver_pkl.py models

# Exporta la matriz completa con ceros (terminos x documentos) en models/csv_completo/:
python tools/ver_pkl.py models --completo
```

---

### Fase 5: Motor de recuperacion de informacion (Similitud coseno)

Recibe una consulta libre en lenguaje natural, la normaliza a traves de `src.nlp.normalize_query()`, la proyecta en el espacio vectorial del modelo seleccionado y calcula la similitud coseno frente a los 500 fragmentos del corpus literario.

Muestra el ranking Top-10 formateado en consola y genera automaticamente un archivo de texto exhaustivo con los fragmentos completos, puntuaciones de similitud y metadatos en la carpeta `results/`.

#### Ejecucion con configuracion recomendada (TF-IDF y unigramas):

```bash
python -m src.retrieval -q "¿que relacion tiene la vida y la muerte?"
```

#### Seleccionar representacion y n-gramas:

```bash
python -m src.retrieval -q "evadirse sin ser visto de una guarida" -r tfidf -f unigram
python -m src.retrieval -q "el odio y la propaganda en el pueblo" -r frequency -f unigram
python -m src.retrieval -q "libertad y control del pensamiento" -r binary -f bigram
```

#### Parametros disponibles:
- `-q`, `--query`: Consulta en lenguaje natural (obligatorio).
- `-r`, `--representation`: Representacion vectorial (`tfidf`, `frequency`, `binary`). Por defecto: `tfidf`.
- `-f`, `--feature`: Tipo de n-grama (`unigram`, `bigram`). Por defecto: `unigram`.

#### Archivo generado:
Cada busqueda guarda un archivo unico con timestamp en `results/`:
`results/<timestamp>_<slug_consulta>_<representacion>_<n-grama>.txt`

---

### Fase 6: Evaluacion del Benchmark y Generacion de Metricas

Evalua el rendimiento de las 6 configuraciones VSM sobre el conjunto de 15 consultas de prueba (`queries.tsv`) contra los juicios de relevancia anotados en `qrels.tsv` (150 juicios con relevancia graduada: 0 = No relevante, 1 = Parcialmente relevante, 2 = Altamente relevante).

#### Ejecucion rapida desde CLI principal:

```bash
python main.py --benchmark
```

#### Ejecucion modular avanzada:

```bash
python -m src.benchmark --queries queries.tsv --qrels qrels.tsv --output rankings.tsv --results-dir results/benchmark
```

#### Metricas calculadas (sobre los primeros 10 resultados):

- **P@10 (Precision at 10)**: Proporcion de documentos recuperados en el Top-10 que son relevantes.
- **R@10 (Recall at 10)**: Proporcion de documentos relevantes recuperados respecto al total de relevantes existentes para la consulta.
- **F1@10**: Media armonica balanceada entre P@10 y R@10.
- **MRR (Mean Reciprocal Rank)**: Posicion inversa ($1 / \text{rank}$) del primer documento relevante encontrado.
- **nDCG@10 (Normalized Discounted Cumulative Gain at 10)**: Calidad del ranking considerando la relevancia graduada (ganancia $2^{\text{rel}} - 1$) y penalizando posiciones tardias mediante descuento logaritmico $\log_2(\text{rank} + 1)$.

#### Salidas generadas por el benchmark:

1. **`rankings.tsv`**: Ranking Top-10 oficial generado por la mejor configuracion (`query_id`, `document_id`, `rank`, `score`).
2. **`combined_view.tsv`**: Ranking Top-10 oficial con la columna de relevancia de cada documento segun `qrels.tsv` (`relevance`, `relevant: Yes/No`).
3. **`results/benchmark/metrics_by_config.tsv`**: Tabla comparativa de desempeno promedio entre las 6 configuraciones (Tabla 9 de la especificacion).
4. **`results/benchmark/metrics_by_query.tsv`**: Desglose detallado de todas las metricas para cada consulta individual y configuracion (Tabla 10).
5. **`results/benchmark/metrics_by_level.tsv`**: Promedios agrupados segun la dificultad de la consulta (Fácil, Media, Difícil) para cada configuracion (Tabla 11).
6. **`results/benchmark/rankings_<config>.tsv`**: Rankings individuales Top-10 para cada una de las 6 configuraciones.
7. **`results/benchmark/combined_view_<config>.tsv`**: Vistas combinadas individuales para cada una de las 6 configuraciones.

---

## Resultados del Benchmark

Resumen de resultados obtenidos sobre las 15 consultas del benchmark (`queries.tsv` y `qrels.tsv`):

### Comparacion de configuraciones (Promedios globales)

| Representacion | N-gramas | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TF-IDF** | **Unigramas** | **0.33** | **0.33** | **0.33** | **0.58** | **0.399** |
| Binaria | Unigramas | 0.25 | 0.25 | 0.25 | 0.49 | 0.316 |
| Frecuencia | Unigramas | 0.22 | 0.22 | 0.22 | 0.47 | 0.277 |
| TF-IDF | Bigramas | 0.07 | 0.07 | 0.07 | 0.19 | 0.067 |
| Frecuencia | Bigramas | 0.07 | 0.07 | 0.07 | 0.20 | 0.068 |
| Binaria | Bigramas | 0.07 | 0.07 | 0.07 | 0.15 | 0.063 |

> **Conclusion**: La configuracion **TF-IDF con unigramas** es la mas efectiva globalmente, ponderando negativamente terminos omnipresentes y priorizando terminos discriminativos. Las representaciones de bigramas sufren un problema severo de dispersion léxica (escasez de coocurrencias exactas entre la consulta y los fragmentos), generando vectores de consulta vacios en 8 de las 15 consultas evaluadas.

### Desempeno por nivel de dificultad (Mejor configuracion: TF-IDF Unigramas)

| Nivel de Dificultad | Consultas | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Fácil (Nivel 1)** | Q01 - Q05 | 0.38 | 0.38 | 0.38 | 0.75 | 0.455 |
| **Media (Nivel 2)** | Q06 - Q10 | 0.54 | 0.54 | 0.54 | 0.87 | 0.650 |
| **Difícil (Nivel 3)** | Q11 - Q15 | 0.08 | 0.08 | 0.08 | 0.12 | 0.093 |
| **Promedio Global** | Q01 - Q15 | **0.33** | **0.33** | **0.33** | **0.58** | **0.399** |

- En el **nivel medio**, las consultas poseen terminos concretos y tematicos claros (ej. nombres propios o conceptos especificos como *Karenin*, *Odiseo*, *pensadores*), alcanzando un MRR de 0.87 y nDCG@10 de 0.650.
- En el **nivel dificil**, las consultas utilizan lenguaje metaforico, abstracto o descriptivo sin coincidencia lexica directa con los terminos del pasaje, lo que evidencia la limitacion de los modelos de bolsa de palabras frente al vacio semantico (*vocabulary mismatch*).

---

## Reglas de normalizacion linguistica

El modulo `src/nlp.py` implementa las siguientes reglas sistematicas:

1. **Limpieza de caracteres**: Saltos de linea (`\n`, `\r`), tabulaciones (`\t`) y espacios contiguos se reemplazan por un unico espacio en blanco.
2. **Filtrado por categorias sintacticas (POS)**:
   - **Conservados**: Sustantivos (`NOUN`, `PROPN`), verbos y auxiliares (`VERB`, `AUX`), adjetivos (`ADJ`) y adverbios (`ADV`).
   - **Descartados**: Articulos (`DET`), preposiciones (`ADP`), conjunciones (`CCONJ`, `SCONJ`), pronombres (`PRON`), signos de puntuacion (`PUNCT`) y espacios (`SPACE`).
3. **Lematizacion y resolucion de cliticos**: Cada token aceptado se convierte a su lema en minusculas (`token.lemma_.lower()`). Si spaCy separa pronombres encliticos (por ejemplo, `meterse` -> `meter él`), se toma unicamente la raiz base (`meter`).
4. **Campos protegidos**: La columna `title` y la columna `keywords` se mantienen intactas sin lematizar ni podar para preservar la integridad de los metadatos bibliograficos.

---

## Etapa 2: Pasajes (Clustering y Modelado de Temas)

La carpeta `Passages/` extiende el proyecto con particion reproducible (`train` 357 / `dev` 72 / `test` 71, semilla `SEED = 3`), cinco normalizaciones (`N0`–`N4`), trece recetas de representacion vectorial y una interfaz comun de resultados en `Passages/TSV/Results/`.

### Comandos principales (Etapa 2)

```bash
# Verificar recetas y dimensiones por split
python Passages/representation.py

# Ejecutar experimentos de Agglomerative Clustering (A01-A31)
python Passages/agglomerative.py

# Consolidar los resultados de todos los algoritmos en Passages/TSV/Results/
python Passages/results.py
```

| Tarea | Script | Carpeta de salida | Estado |
| :--- | :--- | :--- | :--- |
| Base y vectorizacion | `Passages/representation.py`, `Passages/results.py` | `Passages/TSV/` | Listo |
| Agglomerative Clustering | `Passages/agglomerative.py` | `Passages/TSV/Results/agglomerative/` | Listo (`A23`) |
| K-Means | `Passages/kmeans.py` | `Passages/TSV/Results/kmeans/` | Listo (`K38`) |
| LDA | `Passages/lda.py` | `Passages/TSV/Results/lda/` | Listo (`L43`) |
| NMF | `Passages/nmf.py` | `Passages/TSV/Results/nmf/` | Listo (`N19`) |
| Interfaz CLI | `Passages/interfaz.py` | Consola (`pasaje`, `resumen`, `metricas`) | Listo |

---

## Referencias tecnicas

Para una revision exhaustiva de los disenos, contratos de datos y notas de desarrollo, consultar los documentos en `docs/`:

- [ARCHITECTURE.md](docs/ARCHITECTURE.md): Diagrama de arquitectura y flujo de datos modular.
- [CORPUS_SPEC.md](docs/CORPUS_SPEC.md): Esquema de datos y especificaciones tecnicas de las obras.
- [NLP_PIPELINE.md](docs/NLP_PIPELINE.md): Especificacion del pipeline linguistico.
- [SPACY_CONSIDERATIONS.md](docs/SPACY_CONSIDERATIONS.md): Analisis de sesgos y limitaciones lematizadoras.
- [AGENT_NOTES.md](docs/AGENT_NOTES.md): Bitacora de contexto tecnico y decisiones de ingenieria.

---

## 3. Etapa III: Tarea A — Recuperación semántica con embeddings

Esta etapa amplía el sistema de recuperación de información mediante embeddings generados por el modelo Transformer preentrenado **BGE-M3** (`BAAI/bge-m3`). Su propósito es recuperar fragmentos literarios por similitud de significado, además de las coincidencias léxicas utilizadas en la Etapa 1.

### 3.1. Guía de evaluación y entregables

| Requisito | Archivo en el repositorio | Detalles verificables |
| :--- | :--- | :--- |
| Generación de embeddings | [Semantic/embeddings.py](Semantic/embeddings.py) | Utiliza los 500 fragmentos del corpus original, sin normalización lingüística ni ajuste fino del modelo. |
| Embeddings y metadatos | [document_embeddings.npz](Semantic/TSV/document_embeddings.npz) · [embeddings_metadata.json](Semantic/TSV/embeddings_metadata.json) | Matriz de 500 × 1024, identificadores originales, checkpoint, semilla, hardware, versiones y tiempo de ejecución. |
| Recuperación semántica | [Semantic/retrieval.py](Semantic/retrieval.py) | Codifica la consulta y obtiene los 10 documentos con mayor similitud coseno. |
| Evaluación y comparación | [Semantic/evaluation.py](Semantic/evaluation.py) | Reutiliza las 15 consultas, los juicios de relevancia y las métricas de la Etapa 1. |
| Ranking semántico | [embeddings_rankings.tsv](Semantic/TSV/embeddings_rankings.tsv) | 150 resultados: 10 documentos distintos por consulta, con columnas `query_id`, `document_id`, `rank` y `score`. |
| Comparación por consulta | [retrieval_comparison.tsv](Semantic/TSV/retrieval_comparison.tsv) | 30 registros con P@10, R@10, F1@10, RR y nDCG@10 para BGE-M3 y TF-IDF. |
| Promedios de evaluación | [retrieval_averages.tsv](Semantic/TSV/retrieval_averages.tsv) | Resultados globales y por nivel de dificultad. |
| Análisis cualitativo | [Semantic/case_analysis.py](Semantic/case_analysis.py) | Compara rankings, posiciones y fragmentos relevantes de ambos métodos. |

### 3.2. Configuración del experimento

| Parámetro | Valor |
| :--- | :--- |
| Modelo preentrenado | `BAAI/bge-m3` |
| Corpus | `literature_raw_corpus.tsv` |
| Documentos | 500 |
| Dimensión del embedding | 1024 |
| Límite de tokens del modelo | 8192 |
| Máximo de tokens por fragmento | 1443 |
| Promedio de tokens por fragmento | 779.118 |
| Normalización L2 de vectores | Sí |
| División de fragmentos (chunking) | No |
| Semilla | 42 |
| Tamaño de lote | 4 |
| Hardware utilizado | NVIDIA GeForce RTX 4070 Ti (CUDA) |
| Tiempo de generación de embeddings | 20.23 s |
| Modelo léxico de referencia | TF-IDF con unigramas |

Se seleccionó BGE-M3 porque admite fragmentos largos en español sin necesidad de truncar o dividir el texto. Se conserva el contenido original de los documentos, incluyendo las palabras funcionales y la puntuación. Los embeddings se normalizan a norma unitaria, lo que permite calcular la similitud coseno mediante el producto punto.

### 3.3. Estructura de archivos de la Tarea A

```text
Semantic/
├── embeddings.py
├── retrieval.py
├── evaluation.py
├── case_analysis.py
└── TSV/
    ├── document_embeddings.npz
    ├── embeddings_metadata.json
    ├── embeddings_rankings.tsv
    ├── retrieval_comparison.tsv
    └── retrieval_averages.tsv
```

### 3.4. Reproducción del experimento

Ejecutar los siguientes comandos desde la raíz del repositorio y con el entorno virtual activado:

```bash
# Instalar las dependencias del proyecto
python -m pip install -r requirements.txt

# Verificar disponibilidad de CUDA (opcional)
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

# Generar los embeddings de los 500 fragmentos (opcional si ya están guardados)
python Semantic/embeddings.py

# Ejecutar una consulta semántica
python Semantic/retrieval.py -q "Una sociedad donde las autoridades vigilan constantemente a sus ciudadanos"

# Evaluar BGE-M3 y compararlo contra TF-IDF
python -m Semantic.evaluation

# Inspeccionar los tres casos representativos del benchmark
python Semantic/case_analysis.py

# Consultar un caso individual con fragmentos completos
python Semantic/case_analysis.py Q13 --full
```

El modelo se descarga la primera vez que se ejecuta y puede utilizar CPU o GPU. Para ejecutar con CUDA se requiere una instalación de PyTorch compatible con el equipo. Las versiones empleadas en el experimento están documentadas en [embeddings_metadata.json](Semantic/TSV/embeddings_metadata.json).

### 3.5. Resultados del benchmark oficial

Se evalúan las mismas 15 consultas de la Etapa 1 (5 fáciles, 5 medias y 5 difíciles), conservando los identificadores de los documentos y los juicios de relevancia originales de `queries.tsv` y `qrels.tsv`.

Se reutiliza [rankings_tfidf_unigram.tsv](results/benchmark/rankings_tfidf_unigram.tsv) como línea base y [src/benchmark.py](src/benchmark.py) para calcular las métricas con las mismas definiciones. La relevancia binaria considera los juicios mayores que cero, mientras que nDCG@10 utiliza la ganancia graduada.

#### Promedios globales

| Modelo | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF (unigramas)** | **0.3333** | **0.3333** | **0.3333** | **0.5796** | **0.3994** |
| BGE-M3 | 0.2533 | 0.2533 | 0.2533 | 0.5729 | 0.3336 |

#### Resultados por dificultad

| Dificultad | Modelo | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fácil | TF-IDF | 0.3800 | 0.3800 | 0.3800 | 0.7500 | 0.4552 |
| Fácil | BGE-M3 | 0.3200 | 0.3200 | 0.3200 | 0.7000 | 0.4082 |
| Media | TF-IDF | 0.5400 | 0.5400 | 0.5400 | 0.8667 | 0.6496 |
| Media | BGE-M3 | 0.3000 | 0.3000 | 0.3000 | 0.6900 | 0.4219 |
| Difícil | TF-IDF | 0.0800 | 0.0800 | 0.0800 | 0.1222 | 0.0935 |
| Difícil | **BGE-M3** | **0.1400** | **0.1400** | **0.1400** | **0.3286** | **0.1707** |

TF-IDF obtiene mejores resultados globales y en los niveles fácil y medio. BGE-M3 supera al modelo léxico en todas las métricas del nivel difícil, con un incremento aproximado del 82.6 % en nDCG@10.

### 3.6. Análisis de casos representativos

| Consulta | nDCG@10 TF-IDF | nDCG@10 BGE-M3 | Diferencia (BGE-M3 − TF-IDF) | Interpretación |
| :--- | ---: | ---: | ---: | :--- |
| Q02 | 0.2279 | 0.5677 | +0.3398 | BGE-M3 recupera seis documentos relevantes frente a tres de TF-IDF. Posiciona el fragmento 492 en primer lugar, frente al séptimo de TF-IDF. |
| Q13 | 0.0000 | 0.2681 | +0.2681 | BGE-M3 identifica el episodio de la huida de Odiseo de la cueva de Polifemo (fragmentos 137 y 136, posiciones 4 y 6). TF-IDF no recupera documentos relevantes. |
| Q07 | 0.6536 | 0.3093 | -0.3443 | TF-IDF posiciona mejor los textos sobre razón y sentidos (fragmentos 255 y 213, posiciones 2 y 3, frente a 6 y 5 en BGE-M3). |

### Conclusión de la Tarea A

El modelo semántico mejora nDCG@10 en 5 consultas, empeora en 9 y mantiene el mismo resultado en 1. La recuperación léxica conserva la ventaja global, especialmente cuando las consultas contienen vocabulario específico. BGE-M3 muestra ventajas cuando existe una diferencia de vocabulario entre la consulta y el fragmento, particularmente en consultas difíciles.

Estos resultados corresponden exclusivamente al benchmark original, que permanece sin modificaciones.

---

## 4. Etapa III: Tarea B — Modelado de temas semántico con BERTopic

Esta parte aplica **BERTopic** sobre los 500 fragmentos literarios reutilizando exactamente los embeddings normalizados de `BAAI/bge-m3` generados en la Tarea A ([document_embeddings.npz](Semantic/TSV/document_embeddings.npz)), sin división train/dev/test ni ajuste fino. Se comparan dos configuraciones (`BT01` y `BT02`) frente a los modelos seleccionados de la Etapa II (**LDA `L43`** y **NMF `N19`**).

### 4.1. Guía de evaluación y entregables

| Requisito | Archivo en el repositorio | Detalles verificables |
| :--- | :--- | :--- |
| Entrenamiento BERTopic (`BT01`, `BT02`) | [Topics/bertopic_run.py](Topics/bertopic_run.py) | Reutiliza los 500 embeddings BGE-M3 con `language="multilingual"`, `UMAP(seed=42)`, `HDBSCAN(min_samples=5)` y `CountVectorizer` con stopwords en español de spaCy. |
| Registro de experimentos | [bertopic_experiments.tsv](Topics/TSV/bertopic_experiments.tsv) · [bertopic_run_metadata.json](Topics/TSV/bertopic_run_metadata.json) | Parámetros, hardware (`macOS arm64` / Python `3.12.16`), versiones, tiempos (`4.61 s` en `BT01`, `0.88 s` en `BT02`) y tasas de outliers. |
| Asignaciones de tópicos | [topic_assignments.tsv](Topics/TSV/topic_assignments.tsv) | 1000 filas (`500` de `BT01` + `500` de `BT02`) con `document_id`, `model`, `topic_id` (incluye soporte para `-1`). |
| Representaciones y nombres manuales | [topic_representations.tsv](Topics/TSV/topic_representations.tsv) · [bertopic_representative_docs.tsv](Topics/TSV/bertopic_representative_docs.tsv) | 10 unigramas originales por tópico (` \| `) para `BT01`, `BT02`, `LDA` (`L43`) y `NMF` (`N19`), más columna `topic_name` con interpretación manual. |
| Evaluación comparativa | [Topics/topic_evaluation.py](Topics/topic_evaluation.py) · [topic_comparison.tsv](Topics/TSV/topic_comparison.tsv) · [topic_evaluation_metadata.json](Topics/TSV/topic_evaluation_metadata.json) | Evalúa `C_v`, `NPMI`, diversidad y `outlier_rate` con vocabulario común y regla de elegibilidad de 10 palabras válidas. |
| Análisis comparativo de pasajes | [topic_passage_cases.tsv](Topics/TSV/topic_passage_cases.tsv) | Compara 6 pasajes representativos y casos límite entre `LDA` (`L43`), `NMF` (`N19`) y `BERTopic` (`BT01`/`BT02`). |
| Visualizaciones | [Topics/visualize_bertopic.py](Topics/visualize_bertopic.py) · [Topics/figures/](Topics/figures/) | Mapa intertópico y gráfica de barras de puntuación c-TF-IDF para `BT01` (en `.html` interactivo y `.png`). |

### 4.2. Configuración y reproducción

Se mantienen fijos `SEED = 42`, `UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42)`, `HDBSCAN(min_samples=5, metric="euclidean", prediction_data=True)` y `CountVectorizer(stop_words=sorted(STOP_WORDS), ngram_range=(1, 1))`, variando únicamente `min_cluster_size`: `10` en `BT01` y `20` en `BT02`. Además, se especifica `language="multilingual"` en `BERTopic` para evitar el preprocesamiento solo-ASCII por defecto (`language="english"`), conservando acentos y `ñ` en español.

```bash
# 1. Entrenar BT01 y BT02 y exportar asignaciones/representaciones
python Topics/bertopic_run.py

# 2. Evaluar coherencia (C_v, NPMI), diversidad, nombres manuales y 6 casos comparativos
python Topics/topic_evaluation.py

# 3. Generar mapa intertópico y gráfica de barras de BT01 (HTML y PNG)
python Topics/visualize_bertopic.py --model BT01
```

### 4.3. Resultados: comparación Stage II vs. BERTopic

Siguiendo la regla del notebook base, el diccionario de referencia se construye sobre los 500 textos crudos con el mismo `CountVectorizer` (23,126 términos únicos) y un tópico solo es elegible si sus 10 palabras originales son únicas y existen en dicho diccionario:

| Modelo | Tópicos | Elegibles | Coherencia `C_v` | `NPMI` | Diversidad | Tasa de outliers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LDA (`L43`)** | 5 | 0 | N/A | N/A | N/A | N/A |
| **NMF (`N19`)** | 8 | 2 | 0.7378 | 0.0554 | 0.9000 | N/A |
| **BT01 (`min_cluster_size=10`)** | 5 | 5 | 0.6785 | **0.0819** | **0.9200** | 0.0000 |
| **BT02 (`min_cluster_size=20`)** | 5 | 5 | 0.6785 | **0.0819** | **0.9200** | 0.0000 |

**Lectura metodológica de elegibilidad y cobertura:**
* **`LDA (L43)` (`0/5` elegibles → `N/A`):** En la Etapa II utilizó la receta `N2` (filtrado POS sin lista de stopwords ni lematización), por lo que en sus 5 tópicos predominan palabras funcionales/auxiliares (`es`, `había`, `era`, `también`, `ser`, `ya`) excluidas por `STOP_WORDS` en el diccionario de referencia.
* **`NMF (N19)` (`2/8` elegibles → 25 % de cobertura):** Utilizó `N4` (lematización y eliminación de nombres propios). Solo los tópicos políticos/bélicos (`2` y `7`) conservan 10 palabras válidas en el diccionario de formas superficiales; los otros 6 incluyen lemas como `decir`, `poder`, `hacer`, `ver`, `vez`, `día` (presentes en `STOP_WORDS`) o `pretendiente` (lematizado). Por esa baja cobertura (25 % vs. 100 %), su `C_v` de `0.7378` no es comparable de forma directa con BERTopic.
* **`BT01` y `BT02` (`5/5` elegibles → 100 % de cobertura):** Ambas configuraciones producen la misma partición de 5 tópicos y 0 outliers (`0.0000`), superando a `NMF` en `NPMI` (`0.0819` vs. `0.0554`) y diversidad (`0.9200` vs. `0.9000`).

### 4.4. Interpretación manual de tópicos (`BT01` / `BT02`)

| ID | Pasajes | Palabras representativas (`c-TF-IDF`) | Nombre manual asignado |
| :---: | ---: | :--- | :--- |
| `0` | 104 | `pueblo \| política \| alemania \| guerra \| alemán \| movimiento \| lucha \| nación \| nacional \| judío` | Nacionalismo, ideología política y conflicto |
| `1` | 102 | `tomás \| teresa \| sabina \| franz \| vida \| hombre \| amor \| mujer \| karenin \| madre` | Relaciones amorosas, deseo y dilemas existenciales |
| `2` | 100 | `odiseo \| telémaco \| zeus \| dioses \| palacio \| pretendientes \| oh \| tierra \| casa \| hombres` | Épica homérica, dioses y regreso de Odiseo |
| `3` | 100 | `winston \| partido \| brien \| julia \| podía \| años \| parecía \| telepantalla \| guerra \| cara` | Totalitarismo, vigilancia y resistencia en 1984 |
| `4` | 94 | `sofía \| hilde \| alberto \| madre \| mundo \| vida \| filosofía \| naturaleza \| hombre \| razón` | Historia de la filosofía y trama epistolar (Sofía) |

### 4.5. Casos comparativos de pasajes (Stage II vs. BERTopic)

| ID | Obra (capítulo) | LDA (`L43`) | NMF (`N19`) | BERTopic (`BT01`/`BT02`) | Resultado y análisis |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **481** | *1984* (Parte Tres, cap. II) | T1 (`0.9962`) | T3 (`0.1045`) | **T3** | **Mejora frente a LDA:** `LDA` fusiona *1984* y Kundera en T1; `BERTopic` aísla el universo distópico en T3, mientras `NMF` capta el subtema de dolor/interrogatorio. |
| **125** | *La Odisea* (Canto VII) | T4 (`0.7835`) | T1 (`0.1332`) | **T2** | **Equivalencia:** los tres modelos identifican con nitidez el tópico épico homérico por su léxico específico. |
| **240** | *El mundo de Sofía* (La Edad Media) | T0 (`0.7724`) | T0 (`0.1270`) | **T4** | **Equivalencia positiva:** los tres ubican el pasaje en el entorno familiar y epistolar de Sofía. |
| **9** | *La insoportable levedad del ser* (Cap. 12) | T1 (`0.6924`) | **T6 (`0.0674`)** | T1 | **Tema minoritario:** `LDA` y `BERTopic` asignan el eje principal de Tomás/Teresa; `NMF` detecta en T6 el subtema de prensa, policía y ocupación rusa. |
| **281** | *El mundo de Sofía* (Marx) | T2 (`0.5229`) / T3 (`0.475`) | T4 (`0.0916`) / T2 (`0.026`) | **T0** | **Caso ambiguo inter-obra:** `LDA`/`NMF` reflejan la mezcla filosofía + política; `BERTopic` lo mueve de Sofía (`T4`) a `T0` por contenido político-social, aunque el léxico c-TF-IDF de `T0` está dominado por *Mi Lucha*. |
| **286** | *El mundo de Sofía* (Freud) | T2 (`0.6127`) | T4 (`0.0878`) | **T1** | **Reasignación semántica:** los embeddings acercan el psicoanálisis freudiano (deseo, sueños) al tema psicológico-afectivo de Kundera (`T1`); `LDA` y `NMF` lo conservan en filosofía. |

### 4.6. Visualizaciones (`BT01`)

Se eligió `BT01` como configuración representativa porque `BT01` y `BT02` generan particiones y métricas idénticas. Ambas gráficas están disponibles en [Topics/figures/](Topics/figures/) en versión HTML interactiva y PNG:

![Mapa intertópico BT01](Topics/figures/bt01_intertopic_distance_map.png)
![Top-10 palabras por tópico BT01](Topics/figures/bt01_topic_barchart.png)

### 4.7. Limitaciones observadas en Tarea B

1. **Alineación obra–tópico por embeddings de pasaje completo:** Al representar fragmentos largos (~530 palabras) con `BAAI/bge-m3` conservando nombres propios, UMAP+HDBSCAN separa principalmente las 5 obras (con solo 6 pasajes filosóficos de *El mundo de Sofía* reasignados a los tópicos `0` y `1`). A diferencia de `NMF` (`k=8`, sin `PROPN`), no subdivide escenas o subtemas internos dentro de una misma novela.
2. **Invarianza entre `BT01` y `BT02`:** Cambiar `min_cluster_size` de `10` a `20` con `n_neighbors=15` y `n_components=5` no modifica los clusters ni produce outliers, porque la densidad de los 5 bloques en el espacio UMAP supera ambos umbrales.
3. **Comparabilidad parcial frente a Stage II:** Las diferencias de normalización (`N2` en LDA, `N4` lematizada en NMF y texto crudo con `STOP_WORDS` en BERTopic) reducen la elegibilidad de `LDA` (`0/5`) y `NMF` (`2/8`) al evaluarlos con un vocabulario común sin lematizar.

---

## 5. Etapa III: Interfaz CLI integrada ([interfaz.py](interfaz.py))

Integra en una sola interfaz de línea de comandos la recuperación léxica de la Etapa I (`tfidf_unigram`), la recuperación semántica de la Etapa III (`BAAI/bge-m3`), el modelado de temas BERTopic (`BT01`/`BT02` con nombres manuales y detección de outliers `-1`) y los resultados de la Etapa II (`LDA L43`, `NMF N19`, `K-Means K38`, `Agglomerative A23`).

### Comandos disponibles

```bash
# Modo interactivo (menú con las 5 acciones)
python interfaz.py

# 1. Alternar entre recuperación léxica, semántica o ambas (consulta libre)
python interfaz.py buscar -m semantico -q "Una sociedad vigilada donde el pensamiento es castigado"
python interfaz.py buscar -m lexica -q "Una sociedad vigilada donde el pensamiento es castigado"
python interfaz.py buscar -m ambos -q "Una sociedad vigilada donde el pensamiento es castigado"

# 2. Consultar cualquiera de las 15 consultas del benchmark (Q01–Q15) lado a lado
python interfaz.py buscar -m ambos --query-id Q13

# 3. Inspeccionar un pasaje: tópico BERTopic, nombre manual, palabras y comparación Etapa II
python interfaz.py pasaje 281
python interfaz.py pasaje 481 --modelo BT01

# 4. Mostrar tablas comparativas de recuperación y modelado de temas
python interfaz.py comparar
python interfaz.py comparar recuperacion
python interfaz.py comparar temas
```

*Nota:* Las búsquedas sobre consultas del benchmark (`--query-id`), la inspección de pasajes (`pasaje`) y las comparaciones (`comparar`) operan directamente sobre los archivos `.tsv` ya generados sin requerir descarga de modelos. Para ejecutar consultas libres (`-q`) en modo `lexica` se requiere el modelo de spaCy (`python -m spacy download es_core_news_lg`), y en modo `semantico` la descarga del checkpoint `BAAI/bge-m3`.