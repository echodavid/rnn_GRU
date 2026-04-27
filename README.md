# GRU4Rec — Sequential Recommender System

> Implementación educativa **desde cero** de GRU4Rec entrenado sobre el dataset público de RetailRocket.  
> Predice el siguiente ítem que un usuario va a visitar dentro de una sesión de e-commerce.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ¿Qué hace este proyecto?

Dado el historial de navegación de un usuario en una sesión:

```
ver zapato rojo → ver zapato azul → ver calcetines → ??? 
```

El modelo predice los **top-K ítems más probables** para el siguiente clic, modelando la sesión como una secuencia temporal con una GRU implementada **puerta a puerta sin usar `nn.GRU`**.

---

## Características

- **GRU artesanal**: `VanillaRNNCell` y `GRUCell` implementados a mano para entender cada compuerta
- **Sampled Softmax**: entrena con ~256 negativos por muestra en vez del vocabulario completo (~30 k ítems), reduciendo memoria 120×
- **Sub-batch evaluation**: evaluación en streaming para no saturar RAM en MacBooks con Apple Silicon
- **Tied weights**: el embedding de entrada comparte pesos con la capa de predicción
- **Métricas de ranking**: Recall@K, MRR@K y NDCG@K

---

## Arquitectura

```
item_idx (B, T)
      │
  Embedding(n_items → E)
      │
  Dropout
      │
  GRUCell × num_layers   ← loop explícito paso a paso
      │
  Dropout
      │
  Linear(H → E)          ← proyección al espacio de embeddings
      │
  dot-product con item_emb.weight   ← tied weights
      │
  scores (B, T, n_items)
      │
  Cross-Entropy enmascarada (ignora PAD)
```

---

## Estructura del proyecto

```
nn/
├── data/
│   └── raw/                        ← poner aquí los CSV de Kaggle
│       ├── events.csv
│       ├── item_properties_part1.csv
│       ├── item_properties_part2.csv
│       └── category_tree.csv
│
├── src/
│   ├── data/
│   │   ├── loader.py               # carga + preprocesamiento
│   │   └── dataset.py              # PyTorch Dataset + collate
│   ├── models/
│   │   └── gru4rec.py              # arquitectura GRU4Rec
│   ├── training/
│   │   ├── trainer.py              # bucle train/eval + checkpoint
│   │   └── metrics.py              # Recall, MRR, NDCG
│   └── utils/
│       └── config.py               # dataclasses de configuración
│
├── checkpoints/                    # generado al entrenar (en .gitignore)
├── train.py                        # punto de entrada — entrenamiento
├── evaluate.py                     # evaluación en test
├── predict.py                      # inferencia interactiva
├── MASTERCLASS.md                  # guía académica completa del proyecto
└── requirements.txt
```

---

## Instalación

```bash
# 1. Clonar
git clone https://github.com/<tu-usuario>/gru4rec-retailrocket.git
cd gru4rec-retailrocket

# 2. Entorno virtual
python -m venv .venv
source .venv/bin/activate

# 3. Dependencias
pip install -r requirements.txt
```

---

## Datos

Descarga el dataset desde Kaggle y coloca los 4 CSV en `data/raw/`:

```bash
# Opción A: Kaggle CLI
kaggle datasets download -d retailrocket/ecommerce-dataset -p data/raw --unzip

# Opción B: manual
# https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset
```

Archivos necesarios:

```
data/raw/
├── events.csv
├── item_properties_part1.csv
├── item_properties_part2.csv
└── category_tree.csv
```

---

## Uso

### Entrenar

```bash
python train.py

# Con hiperparámetros personalizados
python train.py --epochs 30 --hidden_size 256 --n_neg 512
```

### Evaluar en test

```bash
python evaluate.py --top_k 5 10 20
```

### Recomendar a partir de una sesión

```bash
# Pasa item IDs reales del dataset en orden cronológico
python predict.py --items 461686 312728 396444 --top_k 10
```

---

## Hiperparámetros principales

| Parámetro | Default | Descripción |
|---|---|---|
| `embedding_dim` | 64 | Dimensión del embedding de ítems |
| `hidden_size` | 128 | Tamaño del estado oculto GRU |
| `num_layers` | 2 | Capas GRU apiladas |
| `dropout` | 0.2 | Dropout entre capas |
| `session_gap` | 30 min | Gap que define nueva sesión |
| `min_item_freq` | 5 | Frecuencia mínima para incluir un ítem |
| `batch_size` | 256 | Tamaño de batch |
| `lr` | 1e-3 | Learning rate (Adam) |
| `n_neg` | 256 | Negativos por muestra (sampled softmax) |
| `top_k` | 5, 10, 20 | Ks para Recall / MRR / NDCG |

---

## Métricas esperadas (RetailRocket)

| Métrica | Valor típico |
|---|---|
| Recall@10 | ~0.45 – 0.55 |
| MRR@10 | ~0.20 – 0.30 |
| NDCG@10 | ~0.25 – 0.35 |

---

## Aprender más

El archivo [`MASTERCLASS.md`](MASTERCLASS.md) cubre en profundidad:

- Derivación matemática de VanillaRNN y GRU (por qué no desaparece el gradiente)
- Análisis dimensión a dimensión de toda la arquitectura
- Cómo funciona el sampled softmax y por qué reduce memoria 120×
- Métricas de ranking: Recall, MRR, NDCG con fórmulas
- 15 ejercicios graduados desde comprensión hasta investigación

---

## Referencias

- Hidasi, B. et al. (2016). *Session-based Recommendations with Recurrent Neural Networks*. ICLR 2016.
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder*. EMNLP 2014.
- Código oficial GRU4Rec: https://github.com/hidasib/GRU4Rec
