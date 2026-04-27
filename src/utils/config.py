"""
Configuración global de hiperparámetros y rutas del proyecto.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "raw"
CKPT_DIR = ROOT_DIR / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)


@dataclass
class DataConfig:
    events_path: str = str(DATA_DIR / "events.csv")
    item_props_part1_path: str = str(DATA_DIR / "item_properties_part1.csv")
    item_props_part2_path: str = str(DATA_DIR / "item_properties_part2.csv")
    category_tree_path: str = str(DATA_DIR / "category_tree.csv")

    # Pesos de eventos: transaction > addtocart > view
    event_weights: dict = field(
        default_factory=lambda: {"view": 1, "addtocart": 3, "transaction": 5}
    )

    # Sesión: gap en minutos que define corte de sesión
    session_gap_minutes: int = 30
    min_session_length: int = 2   # mínimo ítems por sesión
    min_item_freq: int = 5        # descartar ítems poco frecuentes
    max_seq_len: int = 50         # truncar sesiones largas (keep last N)
    test_split: float = 0.2       # fracción para test (últimas sesiones)


@dataclass
class ModelConfig:
    embedding_dim: int = 64
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    # "gru" o "lstm"
    rnn_type: str = "gru"


@dataclass
class TrainConfig:
    batch_size: int = 256
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-5
    top_k: list = field(default_factory=lambda: [5, 10, 20])
    # Sampled softmax: nº de negativos por muestra durante training.
    # Mantiene el tensor de scores en O(N × n_neg) en vez de O(N × n_items).
    n_neg_samples: int = 256
    device: str = "cuda"          # se detecta automáticamente en train.py
    checkpoint_path: str = str(CKPT_DIR / "best_model.pt")
    log_every: int = 100          # batches
    eval_every: int = 2           # evaluar cada N épocas (ahorra tiempo)


# Instancias por defecto
data_cfg = DataConfig()
model_cfg = ModelConfig()
train_cfg = TrainConfig()
