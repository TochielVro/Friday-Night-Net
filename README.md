<div align="center">

# 🎤 Friday Night Net (FNN)

### Generación automática de *charts* de 4 carriles para **Friday Night Funkin'** a partir de audio, con Deep Learning y *snapping* rítmico

*Fine-tuning del modelo **AutoOsu** + decodificación guiada por onsets anclada a la rejilla musical*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-NVIDIA%20L4-F9AB00?logo=googlecolab&logoColor=white)
![FNF](https://img.shields.io/badge/Target-FNF%20Psych%20Engine%201.0.4-A64DFF)

</div>

---

> [!IMPORTANT]
> **Créditos del modelo base.** FNN **no** es una arquitectura nueva: reutiliza la arquitectura `OsuModel` y el checkpoint pre-entrenado **`osu_model_v2.pt`** del proyecto **[AutoOsu](https://github.com/issyun/AutoOsu)** (autor: [@issyun](https://github.com/issyun)). Todo el mérito del diseño original y del pre-entrenamiento sobre *osu!mania* corresponde a sus autores. Este repositorio aporta el **ajuste fino (fine-tuning)**, el **algoritmo de snapping / decodificación guiada**, la **evaluación** y la adaptación del flujo hacia *Friday Night Funkin'*.

---

## 📑 Tabla de contenidos

1. [¿Qué es FNN?](#-qué-es-fnn)
2. [Pipeline general](#-pipeline-general)
3. [Representación de los datos](#-representación-de-los-datos)
4. [Arquitectura del modelo](#-arquitectura-del-modelo)
5. [Función de pérdida y entrenamiento](#-función-de-pérdida-y-entrenamiento)
6. [Algoritmo de snapping (Guided-NP)](#-algoritmo-de-snapping-guided-np)
7. [Resultados](#-resultados)
8. [Estructura del repositorio](#-estructura-del-repositorio)
9. [Uso](#-uso)
10. [Limitaciones y trabajo futuro](#-limitaciones-y-trabajo-futuro)
11. [Créditos y agradecimientos](#-créditos-y-agradecimientos)

---

## 🎵 ¿Qué es FNN?

En *Friday Night Funkin'* (FNF) el jugador debe pulsar 4 flechas (←, ↓, ↑, →) sincronizadas con la música. Crear estos *charts* a mano es lento y requiere experiencia rítmica. **Friday Night Net** aborda el problema como una tarea de **generación secuencial condicionada por audio**:

> Dada una canción (audio), su BPM/offset y una dificultad objetivo, generar **cuándo** debe aparecer una nota y **en qué carril(es)**.

Como FNF y *osu!mania 4K* comparten la misma mecánica (4 carriles, notas simples y sostenidas), se parte de **AutoOsu**, pre-entrenado sobre *osu!mania*, y se especializa mediante *fine-tuning* sobre un corpus 4K curado. Luego, un **post-procesador rítmico** (snapping) garantiza que todas las notas caigan exactamente en la rejilla musical, que es como el motor de FNF (Psych Engine) las representa (`stepCrochet`).

---

## 🔁 Pipeline general

```mermaid
flowchart LR
    A["🎧 Audio (.ogg/.mp3)"] --> B["Mel-espectrograma<br/>3 resoluciones × 80 bandas<br/>hop = 10 ms"]
    T["BPM + offset"] --> C["Fase de beat (1/48)<br/>Nº de beat (0-3)"]
    D["Dificultad (★)"] --> E
    B --> E["OsuModel (AutoOsu)<br/>fine-tuned"]
    C --> E
    E --> F["np_pred<br/>prob. de onset por frame"]
    E --> G["ns_logits<br/>256 tokens por frame"]
    F --> H["Snapping Guided-NP<br/>peak-picking + rejilla"]
    G --> H
    H --> I["Notas on-grid<br/>(tiempo, carril, sustain)"]
    I --> J["Puente autoosu_fnf<br/>→ chart .json de Psych Engine"]
```

---

## 🧮 Representación de los datos

### Entrada de audio
El audio se convierte a mono, 44.1 kHz y se transforma en un **mel-espectrograma logarítmico de 3 canales**, uno por cada tamaño de ventana FFT, para capturar a la vez resolución temporal (transitorios/percusión) y frecuencial (melodía/armonía):

| Parámetro | Valor |
|---|---|
| Tamaños de FFT (canales) | `1024`, `2048`, `4096` |
| Bandas Mel | `80` (f<sub>max</sub> = 11 kHz) |
| Salto (*hop*) | `10 ms` → **1 frame = 10 ms** |
| Tensor resultante | `[3, T, 80]` |

### Contexto rítmico y dificultad
- **Fase de beat** (`beat_phase`): posición dentro del beat cuantizada a **1/48** (índices `0..48`), lo que cubre semicorcheas, tresillos y fusas.
- **Número de beat** (`beat_num`): posición dentro del compás 4/4 (`0..3`).
- **Dificultad**: *star rating* del chart (cuantizado a pasos de 0.2), que condiciona la densidad de notas.

### Salida: vocabulario de 256 tokens
Cada frame se describe con un único token que codifica simultáneamente el estado de los 4 carriles, cada uno con 4 estados posibles:

| Estado | Significado |
|---|---|
| `0` | Vacío |
| `1` | Nota simple (*tap*) |
| `2` | Inicio de nota sostenida (*hold*) |
| `3` | Fin de nota sostenida |

$$\text{token} = \sum_{l=0}^{3} s_l \cdot 4^{\,l}, \qquad s_l \in \{0,1,2,3\} \;\Rightarrow\; 4^4 = 256 \text{ tokens}$$

Por ejemplo, `T1` = tap en el carril 0, `T5` = tap en carriles 0 y 1 (*jump*), `T0` = silencio.

---

## 🧠 Arquitectura del modelo

La arquitectura es la `OsuModel` original de AutoOsu (≈ **3.36 M parámetros**). Se divide en un *backbone* convolucional compartido y **dos cabezas recurrentes** que resuelven el problema en dos etapas, al estilo de *Dance Dance Convolution*:

1. **Note Placement (NP)** — *¿hay una nota en este frame?* (detección de onsets)
2. **Note Selection (NS)** — *¿qué combinación de carriles se pulsa?* (generación autoregresiva)

```mermaid
flowchart TB
    S["Espectrograma [B, 3, T, 80]"] --> CNN
    subgraph CNN["Backbone CNN (4 bloques)"]
        direction TB
        C1["Conv2d 3→8, k(5×3), stride(1,2) + BN + ReLU"] --> C2["Conv2d 8→16 + BN + ReLU"]
        C2 --> C3["Conv2d 16→32 + BN + ReLU"] --> C4["Conv2d 32→64 + BN + ReLU"]
    end
    CNN --> F["Features por frame: 64 × 5 = 320"]

    BP["Emb. fase de beat (49→32)"] --> NPIN
    BN["Emb. nº de beat (4→16)"] --> NPIN
    DF["MLP dificultad (1→16)"] --> NPIN
    F --> NPIN["concat (384)"]

    subgraph NP["Cabeza Note Placement"]
        NPIN --> G1["BiGRU 2 capas, 256 ocultas"] --> P1["Linear 512→128 + GELU"] --> P2["Linear 128→1 + Sigmoid"]
    end
    P2 --> NPP["np_pred ∈ [0,1]"]

    P1 --> PRE["ns_pre_proj 128→32 + GELU"]
    A["Emb. token previo (256→32)"] --> NSIN
    F --> NSIN
    PRE --> NSIN
    BP --> NSIN
    BN --> NSIN
    DF --> NSIN["concat (448)"]

    subgraph NS["Cabeza Note Selection (autoregresiva)"]
        NSIN --> G2["GRU unidireccional 2 capas, 256 ocultas"] --> Q1["Linear 256→256 + GELU"] --> Q2["Linear 256→256"]
    end
    Q2 --> L["ns_logits (256 tokens)"]
```

### Detalles clave

| Componente | Descripción | Parámetros |
|---|---|---|
| **CNN** | 4 convoluciones con *stride* 2 solo en frecuencia (80→40→20→10→5); conserva la resolución temporal de 10 ms | 41 K |
| **Embeddings rítmicos** | Fase de beat (32-d), nº de beat (16-d), dificultad (16-d) | ~2 K |
| **NP – BiGRU** | Bidireccional: puede "mirar al futuro" del audio para decidir onsets | 2.17 M |
| **NS – GRU** | Unidireccional y **autoregresiva**: recibe el token emitido en el frame anterior | 0.94 M |
| **Salida NS** | Distribución sobre 256 combinaciones de carriles | 66 K |

- **Entrenamiento** con *teacher forcing*: la cabeza NS recibe el token real del frame anterior.
- **Inferencia original** (`OsuModel.infer`): bucle frame a frame tomando `argmax(ns_logits)`; **ignora `np_pred`**. Esta es la principal debilidad que motiva el algoritmo de snapping de FNN (ver más abajo).

---

## ⚙️ Función de pérdida y entrenamiento

### Pérdida
Ambas cabezas usan **Focal Loss** para combatir el fuerte desbalance (la gran mayoría de frames son silencio):

$$\mathcal{L} = 7.0 \cdot \mathcal{L}_{NP}^{\text{focal}}(\gamma=2,\; w_{neg}=0.8) \;+\; \mathcal{L}_{NS}^{\text{focal}}(\gamma=3,\; w_{T0}=0.5)$$

### Configuración del fine-tuning (`configs/v2_l4_full124.json`)

| Hiperparámetro | Valor |
|---|---|
| Punto de partida | `osu_model_v2.pt` (AutoOsu) |
| Hardware | Google Colab Pro · NVIDIA L4 (24 GB) · FP32 |
| Optimizador | AdamW, `weight_decay = 0.02` |
| LR diferencial | cabezas `3e-5` · CNN `1e-5` |
| CNN congelada | primeras **2** épocas |
| Batch / ventana | 8 ventanas de **30 s** (3001 frames) |
| Ventanas por chart y época | 3 (aleatorias en train, deterministas en val) |
| Scheduler | `ReduceLROnPlateau` (factor 0.5, paciencia 2) |
| Early stopping | paciencia 6 (máx. 25 épocas) · gradiente recortado a 1.0 |
| Aumento de datos | **Espejo de carriles** (←↓↑→ ⇄ →↑↓←) con p = 0.5 |

### Corpus
- **124 charts** de *osu!mania 4K* de **40 canciones** con BPM constante y compás 4/4.
- **Split por canción** (sin fuga de audio entre conjuntos): 34 canciones / 113 charts de entrenamiento y 6 canciones / 11 charts de validación.

---

## 🧲 Algoritmo de snapping (Guided-NP)

### El problema
El diagnóstico del modelo afinado reveló tres defectos al usar la inferencia original:

1. Solo el **18.7 %** de las notas generadas cae sobre la rejilla musical (error P95 ≈ 5 ms), algo que en FNF se percibe como notas "desalineadas".
2. Entre el **24 % y 31 %** de las notas simples colapsan a silencio (`T0`) porque `argmax(ns_logits)` está dominado por la clase mayoritaria, aunque `np_pred` sí detecta el onset con claridad.
3. Sobre-predicción de acordes de 3 teclas y confusiones en inicios/cierres de *holds*.

### La solución: decodificación guiada por `np_pred`
**Guided-NP** usa la cabeza NP (que el `infer()` original descartaba) para decidir **cuándo** colocar notas, y la cabeza NS solo para decidir **dónde**, restringida por una máquina de estados que garantiza un chart jugable.

```mermaid
flowchart TD
    A["np_pred (10 ms/frame)"] --> B["1. Suavizado Hamming<br/>(vessssntana 3 frames = 30 ms)"]
    B --> C["2. Peak-picking<br/>máximos locales ≥ umbral 0.44<br/>+ supresión refractaria (½ tick)"]
    G["BPM + offset"] --> H["3. Rejilla musical<br/>1/4 de beat + tresillos (1/6)<br/>con peso métrico por tick"]
    C --> I["4. Proyección al tick más cercano<br/>tolerancia = min(35 ms, 0.45·tick)<br/>colisiones → gana mayor score"]
    H --> I
    I --> J{"¿Frame es onset<br/>anclado?"}
    J -- "No" --> K["Token forzado T0<br/>(o solo cierres de hold en ticks)"]
    J -- "Sí" --> L["5. Máscara de validez por carril<br/>+ se prohíbe T0"]
    L --> M["argmax sobre logits válidos"]
    M --> N["6. Chord thinning<br/>máx. 2 cabezas (prob. marginal)"]
    N --> O["7. Anti-minijack<br/>gap mínimo 120 ms por carril"]
    O --> P["Token realimentado a la GRU (autoregresivo)"]
    K --> P
    P --> Q["8. Sanitización final de holds<br/>→ notas on-grid exactas"]
```

### Paso a paso

1. **Recuperación de la rejilla.** A partir de BPM y offset (o recuperados mediante regresión lineal sobre `beat_phase`/`beat_num`) se construye la rejilla exacta en milisegundos con subdivisión 1/4 (equivalente al `stepCrochet` de Psych Engine) y, opcionalmente, ticks de tresillo (1/6 de beat). Cada tick recibe un **peso métrico** (downbeat 1.0, beat 0.75, corchea 0.5, semicorchea 0.3, tresillo 0.2).
2. **Suavizado y peak-picking** (inspirado en *Dance Dance Convolution*). `np_pred` se suaviza con una ventana de Hamming normalizada; se buscan máximos locales que superen el umbral y se aplica supresión *greedy* para evitar picos dobles separados por menos de medio tick.
3. **Snapping.** Cada pico se proyecta al tick más cercano si está dentro de la tolerancia; si dos picos caen en el mismo tick, se conserva el de mayor probabilidad.
4. **Decodificación autoregresiva enmascarada.** La GRU de NS se ejecuta frame a frame, pero:
   - **Frames sin onset** → se fuerza `T0` (no se generan notas fuera de la rejilla).
   - **Frames con onset** → se **prohíbe `T0`**, lo que corrige el colapso a silencio.
   - **Máquina de estados por carril:** no se puede abrir una nota en un carril con un *hold* abierto, no se puede cerrar lo que no está abierto, y los *holds* respetan duraciones mínima y máxima.
5. **Chord thinning.** Si el token tiene más de 2 cabezas, se conservan los carriles con mayor **probabilidad marginal**, calculada como $P(\text{carril } l) = \sum_{t\,:\,s_l(t)\in\{1,2\}} \operatorname{softmax}(\text{logits})_t$.
6. **Anti-minijack.** Si un carril se repite en menos de 120 ms, la nota se reasigna al carril libre más probable (mejora la ergonomía sin perder precisión).
7. **Sanitización.** Se reparan pares inicio/fin de *hold* incoherentes y se generan los `NoteEvent(time_ms, lane, sustain_ms)` finales.

### Configuración final congelada (`configs/v2_l4_snapping_iter2.json`)

| Parámetro | Valor | Origen |
|---|---|---|
| `snapping_mode` | `guided_np` | Iteración 1 (comparativa A/B/C) |
| `snap_grid_subdivision` | `4` | stepCrochet de Psych Engine |
| `allow_triplets` | `true` | Iteración 2 (barrido) |
| `onset_threshold` | `0.44` | Iteración 2 (barrido 18 combinaciones) |
| `hamming_window` | `3` frames | — |
| `max_chord_size` | `2` | Diagnóstico E04 |
| `min_same_lane_gap_ms` | `120` | Iteración 2 (anti-minijack) |
| `hold_start_bias` | `0.0` | Ablación descartada (ver limitaciones) |

---

## 📊 Resultados

### Fine-tuning (validación por canción, 6 canciones no vistas)

| Métrica | Zero-shot (`osu_model_v2.pt`) | **FNN fine-tuned** | Δ |
|---|---|---|---|
| Pérdida total (val) | 0.2157 | **0.1546** | −28.3 % |
| Pérdida NP (val) | 0.01686 | **0.00929** | −44.9 % |
| F1 de onsets (por frame) | 0.850 | 0.846 | ≈ |
| Umbral óptimo de onset | 0.410 | 0.476 | — |

> La reducción de pérdida indica una **calibración** mucho mejor de `np_pred`: separa nítidamente no-onsets (0.00–0.10) de onsets (0.50–0.95), lo cual es la base que aprovecha el snapping.

<p align="center">
  <img src="runs/v2_l4_ft_full124/eval_results/E01_loss_curve.png" width="48%" alt="Curva de pérdida"/>
  <img src="runs/v2_l4_ft_full124/eval_results/E05_zeroshot_vs_finetuned.png" width="48%" alt="Zero-shot vs fine-tuned"/>
</p>

### Snapping: comparativa de decodificadores (11 charts de validación)

| Variante | F1 @ 20 ms | Precisión | Recall | **On-grid** | Defectos estructurales | Desbalance de carriles |
|---|---|---|---|---|---|---|
| Ground truth (humano) | — | — | — | 95.2 % | 17 | 0.32 % |
| A · `raw` (infer original) | 0.880 | 0.966 | 0.808 | 18.7 % | 0 | 1.91 % |
| B · `posthoc` (snap sobre tokens) | 0.880 | 0.966 | 0.807 | 100 % | 0 | 2.21 % |
| C · `guided_np` (iter. 1) | 0.905 | 0.951 | 0.862 | 100 % | 0 | 1.47 % |
| **C · `guided_np` + tresillos + anti-minijack (final)** | **0.910** | 0.924 | **0.896** | **100 %** | **0** | **0.99 %** |

**Resumen:** el decodificador final mejora el F1 en **+3.0 pp** y el recall en **+8.8 pp** respecto a la inferencia original, coloca el **100 % de las notas sobre la rejilla** y reduce el desbalance entre carriles a menos de la mitad.

<p align="center">
  <img src="runs/v2_l4_ft_full124/snapping_eval_iter1/S01_abc_metrics_comparison.png" width="48%" alt="Comparativa A/B/C"/>
  <img src="runs/v2_l4_ft_full124/snapping_eval_iter2/I2_01_threshold_grid_heatmap.png" width="48%" alt="Barrido de umbral y rejilla"/>
</p>

### Prueba en juego: *ADRENA* (170 BPM, 3.7★) en Psych Engine 1.0.4

| Chart | Notas | Error absoluto mediano vs. audio | Desviación respecto a la rejilla 1/16 |
|---|---|---|---|
| Humano (GT) | 2042 | 14.0 ms | 1.78 ms |
| FNN `raw` | 1505 | 13.3 ms | 1.48 ms |
| **FNN `guided_np`** | **1684** | 13.4 ms | **0.00 ms** |

<p align="center">
  <img src="Charts%20Images/Chart%20Adrena%20GT.png" width="32%" alt="Chart humano"/>
  <img src="Charts%20Images/Chart%20Adrena%20FT.png" width="32%" alt="Chart FNN raw"/>
  <img src="Charts%20Images/Chart%20Adrena%20Snap.png" width="32%" alt="Chart FNN snapping"/>
  <br/><em>Izquierda: chart humano · Centro: FNN sin snapping · Derecha: FNN con Guided-NP</em>
</p>

---

## 📁 Estructura del repositorio

```text
FNN/
├── configs/
│   ├── v1_l4_finetune.json          # Primer experimento (corpus reducido)
│   ├── v2_l4_full124.json           # Fine-tuning final (124 charts)
│   └── v2_l4_snapping_iter2.json    # Parámetros de snapping congelados
├── src/
│   ├── models.py                    # OsuModel (arquitectura de AutoOsu)
│   ├── convert.py                   # .osu + audio → tensores (espectrogramas, tokens)
│   ├── dataset.py                   # Dataset por ventanas, split por canción, espejo de carriles
│   ├── loss.py                      # Focal loss binaria y multiclase
│   ├── finetune.py                  # Entrenamiento (AdamW, LR diferencial, early stopping)
│   ├── evaluate_ft.py               # Figuras E01–E05 y eval_summary.json
│   ├── snapping.py                  # ⭐ Algoritmo de snapping (raw / posthoc / guided_np)
│   ├── eval_snapping.py             # Benchmark comparativo A/B/C (Iteración 1)
│   ├── tune_snapping_iter2.py       # Barrido de umbral/rejilla y ablación (Iteración 2)
│   ├── download_data.py             # Descarga del dataset desde Google Drive
│   └── utils.py
├── tests/
│   └── test_snapping.py             # Pruebas unitarias del snapping
├── runs/
│   ├── v1_l4_ft_baseline/           # Resultados del experimento v1
│   └── v2_l4_ft_full124/            # Resultados finales (métricas, figuras, snapping)
├── Charts Images/                   # Capturas de los charts generados en FNF
└── run_finetuning.ipynb             # Cuaderno orquestador para Google Colab
```

> [!NOTE]
> Los tensores pre-convertidos (`converted_cache/`), el dataset original y los checkpoints `.pt` no se incluyen en el repositorio por su tamaño. El checkpoint base `osu_model_v2.pt` debe obtenerse del [repositorio original de AutoOsu](https://github.com/issyun/AutoOsu).

---

## 🚀 Uso

### 1. Fine-tuning en Google Colab
1. Sube la carpeta a `MyDrive/AutoOsu_Colab/` y coloca `osu_model_v2.pt` en `checkpoints/`.
2. Abre `run_finetuning.ipynb`, selecciona **Entorno de ejecución → L4 GPU** y ejecuta las celdas en orden. El cuaderno:
   - descarga y convierte el dataset (solo la primera vez, se cachea en Drive);
   - mide el rendimiento *zero-shot* del checkpoint base;
   - entrena con la configuración elegida y genera `runs/<run_name>/` con métricas, figuras y `bridge_export/best_finetuned.pt`.

También puede lanzarse por línea de comandos:

```bash
python src/finetune.py --config configs/v2_l4_full124.json
```

### 2. Evaluación del snapping (local)

```bash
# Pruebas unitarias
python -m pytest tests/test_snapping.py

# Benchmark A/B/C y barrido de la Iteración 2
python src/eval_snapping.py
python src/tune_snapping_iter2.py
```

### 3. Uso programático del decodificador

```python
from snapping import SnappingConfig, decode_guided_np

cfg = SnappingConfig(
    mode="guided_np", snap_grid_subdivision=4, allow_triplets=True,
    onset_threshold=0.44, max_chord_size=2, min_same_lane_gap_ms=120.0,
)
result = decode_guided_np(model, specs, beat_phases, beat_nums, difficulties,
                          offset_ms=175.0, beat_length_ms=60000 / 170, cfg=cfg)

for note in result["notes"]:
    print(note.time_ms, note.lane, note.sustain_ms)
```

### 4. Exportación a FNF
Las notas generadas se convierten a un chart `.json` de **Psych Engine 1.0.4** mediante un puente externo (`autoosu_fnf`), que además empaqueta el mod y verifica la sincronía con el audio (`drift_check.py`).

---

## 🚧 Limitaciones y trabajo futuro

- **Notas sostenidas (holds):** en inferencia autoregresiva libre el modelo prácticamente no abre *holds* (0 % frente al 17 % del GT). Forzarlos con un sesgo alto (`hold_start_bias ≈ 4.0`) provoca una cascada autoregresiva (84 % de holds), por lo que se descartó. Se propone explorar sesgos moderados (≈ 2.0–2.8) o detección energética de sostenidos.
- **Densidad:** el decodificador final genera ≈ 0.89× las notas del chart humano; en dificultades bajas o canciones con subdivisiones 1/8 sigue siendo algo conservador.
- **BPM variable:** el conversor solo admite canciones con BPM constante y compás 4/4.
- **Corpus pequeño:** 40 canciones; ampliar el dataset (incluyendo charts nativos de FNF) es la mejora más directa.
- **Desfase de ataque:** se observa un desplazamiento sistemático de ≈ +10 ms, compensable con `note_shift_ms`.

---

## 🙏 Créditos y agradecimientos

- **[AutoOsu](https://github.com/issyun/AutoOsu)** — [@issyun](https://github.com/issyun): arquitectura `OsuModel`, pipeline de conversión de beatmaps y el **checkpoint pre-entrenado `osu_model_v2.pt`** sobre el que se construye todo FNN.
- **Friday Night Funkin'** — ninjamuffin99, PhantomArcade, evilsk8r y Kawai Sprite. Juego utilizado como entorno de experimentación.
- **[Psych Engine](https://github.com/ShadowMario/FNF-PsychEngine)** — ShadowMario y colaboradores. Motor donde se prueban los charts generados.
- **osu!** — ppy y la comunidad de *mappers* de *osu!mania*, autores de los beatmaps del corpus.
- **Dance Dance Convolution** (Donahue, Lipton & McAuley, ICML 2017) — inspiración para la separación *placement/selection* y el peak-picking de onsets.

> [!NOTE]
> Proyecto con fines **académicos y de investigación**. *Friday Night Funkin'*, *osu!* y las canciones utilizadas pertenecen a sus respectivos autores. Los derechos del modelo y checkpoint originales corresponden a los autores de AutoOsu.
