"""
train.py — Punto de entrada principal para entrenar el modelo GRU4Rec.

Uso:
    python train.py
    python train.py --epochs 30 --batch_size 256 --hidden_size 256
"""
import argparse
import logging
import torch
from torch.utils.data import DataLoader

from src.data.loader import preprocess
from src.data.dataset import SessionDataset, pad_collate
from src.models.gru4rec import GRU4Rec
from src.training.trainer import Trainer
from src.utils.config import DataConfig, ModelConfig, TrainConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Entrenar GRU4Rec en RetailRocket")
    # Data
    p.add_argument("--session_gap", type=int, default=30)
    p.add_argument("--min_session_len", type=int, default=2)
    p.add_argument("--min_item_freq", type=int, default=5)
    # Model
    p.add_argument("--embedding_dim", type=int, default=64)
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--rnn_type", type=str, default="gru", choices=["gru", "lstm"])
    # Train
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max_seq_len", type=int, default=50)
    p.add_argument("--top_k", nargs="+", type=int, default=[5, 10, 20])
    p.add_argument("--n_neg", type=int, default=256,
                   help="Negativos por muestra en sampled softmax")
    return p.parse_args()


def main():
    args = parse_args()

    # ---- Configs ----
    data_cfg = DataConfig(
        session_gap_minutes=args.session_gap,
        min_session_length=args.min_session_len,
        min_item_freq=args.min_item_freq,
        max_seq_len=args.max_seq_len,
    )
    model_cfg = ModelConfig(
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        rnn_type=args.rnn_type,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        top_k=args.top_k,
        n_neg_samples=args.n_neg,
    )

    # ---- Dispositivo ----
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info("Dispositivo: %s", device)

    # ---- Datos ----
    train_df, test_df, item2idx, idx2item, n_items = preprocess(data_cfg)

    train_ds = SessionDataset(train_df, max_seq_len=data_cfg.max_seq_len)
    valid_ds = SessionDataset(test_df, max_seq_len=data_cfg.max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        collate_fn=pad_collate,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        collate_fn=pad_collate,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # ---- Modelo ----
    model = GRU4Rec(n_items=n_items, cfg=model_cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Modelo: %s  |  n_items=%d  |  parámetros=%s",
                model_cfg.rnn_type.upper(), n_items, f"{n_params:,}")

    # ---- Entrenamiento ----
    trainer = Trainer(model, train_loader, valid_loader, train_cfg, device)
    history = trainer.fit()

    logger.info("Entrenamiento completado.")

    # Guardar mapeo de ítems junto al checkpoint
    import json, pathlib
    mapping_path = pathlib.Path(train_cfg.checkpoint_path).parent / "item_mapping.json"
    with open(mapping_path, "w") as f:
        json.dump({"item2idx": {str(k): int(v) for k, v in item2idx.items()},
                   "idx2item": {str(k): int(v) for k, v in idx2item.items()},
                   "n_items": int(n_items)}, f)
    logger.info("Mapeo de ítems guardado en %s", mapping_path)


if __name__ == "__main__":
    main()
