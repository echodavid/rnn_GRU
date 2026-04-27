"""
predict.py — Genera recomendaciones para una sesión dada.

Uso:
    # Recomendar a partir de un historial de item IDs (IDs reales del dataset)
    python predict.py --items 461686 461686 312728 --top_k 10

    # Pipeline completo: preprocesa datos, carga modelo y recomienda
"""
import argparse
import json
import logging
from pathlib import Path

import torch

from src.models.gru4rec import GRU4Rec
from src.utils.config import ModelConfig, TrainConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Recomendar ítems con GRU4Rec")
    p.add_argument(
        "--items", nargs="+", type=int, required=True,
        help="IDs de ítems de la sesión actual (en orden cronológico)",
    )
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    p.add_argument("--mapping", type=str, default="checkpoints/item_mapping.json")
    return p.parse_args()


def main():
    args = parse_args()

    # Cargar mapeo
    mapping_path = Path(args.mapping)
    if not mapping_path.exists():
        raise FileNotFoundError(
            f"No se encontró {mapping_path}. Ejecuta train.py primero."
        )
    with open(mapping_path) as f:
        mapping = json.load(f)

    item2idx = {int(k): v for k, v in mapping["item2idx"].items()}
    idx2item = {int(k): v for k, v in mapping["idx2item"].items()}
    n_items = mapping["n_items"]

    # Codificar ítems de entrada
    unknown = [i for i in args.items if i not in item2idx]
    if unknown:
        logger.warning("Ítems desconocidos (se omiten): %s", unknown)

    seq_idx = [item2idx[i] for i in args.items if i in item2idx]
    if not seq_idx:
        raise ValueError("Ningún ítem de entrada es conocido por el modelo.")

    # Dispositivo
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Cargar modelo
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_cfg = ModelConfig()
    model = GRU4Rec(n_items=n_items, cfg=model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    # Inferencia
    item_seq = torch.tensor([seq_idx], dtype=torch.long, device=device)  # (1, T)
    top_indices = model.recommend(item_seq, top_k=args.top_k)

    print(f"\nSesión de entrada (item IDs): {args.items}")
    print(f"\nTop-{args.top_k} recomendaciones:")
    print(f"{'Rank':<6} {'item_idx':<12} {'itemid':<12}")
    print("-" * 32)
    for rank, idx in enumerate(top_indices.tolist(), 1):
        original_id = idx2item.get(idx, "?")
        print(f"{rank:<6} {idx:<12} {original_id:<12}")


if __name__ == "__main__":
    main()
