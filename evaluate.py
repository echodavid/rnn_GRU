"""
evaluate.py — Carga el mejor checkpoint y reporta métricas en test.

Uso:
    python evaluate.py
    python evaluate.py --top_k 5 10 20
"""
import argparse
import json
import logging
import torch
from torch.utils.data import DataLoader

from src.data.loader import preprocess
from src.data.dataset import SessionDataset, pad_collate
from src.models.gru4rec import GRU4Rec
from src.training.metrics import compute_all_metrics
from src.utils.config import DataConfig, ModelConfig, TrainConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--top_k", nargs="+", type=int, default=[5, 10, 20])
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    return p.parse_args()


def main():
    args = parse_args()

    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(top_k=args.top_k, checkpoint_path=args.checkpoint)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Datos
    _, test_df, _, _, n_items = preprocess(data_cfg)
    test_ds = SessionDataset(test_df, max_seq_len=data_cfg.max_seq_len)
    test_loader = DataLoader(
        test_ds, batch_size=512, shuffle=False, collate_fn=pad_collate, num_workers=0
    )

    # Modelo
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = GRU4Rec(n_items=n_items, cfg=model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info("Checkpoint cargado (epoch %d)", ckpt["epoch"])

    # Evaluación en streaming — nunca acumula (N_total, n_items) en RAM
    max_k = max(args.top_k)
    hits  = {k: 0.0 for k in args.top_k}
    rr    = {k: 0.0 for k in args.top_k}
    dcg   = {k: 0.0 for k in args.top_k}
    total = 0

    with torch.no_grad():
        for inputs, targets, _lengths in test_loader:
            inputs  = inputs.to(device)
            targets = targets.to(device)

            hidden = model.encode(inputs)
            mask   = targets != 0
            hidden_valid = hidden[mask].cpu()
            pos_ids      = targets[mask].cpu()

            if hidden_valid.shape[0] == 0:
                continue

            scores = model.score_all_chunked(hidden_valid, chunk_size=4096)
            scores[:, 0] = float("-inf")

            _, topk_idx = torch.topk(scores, max_k, dim=-1)
            total += pos_ids.shape[0]

            for k in args.top_k:
                pred_k = topk_idx[:, :k]
                match  = (pred_k == pos_ids.unsqueeze(1))
                hits[k] += match.any(dim=1).float().sum().item()
                matched  = match.float()
                pos_1idx = (matched * torch.arange(1, k+1)).argmax(dim=1) + 1
                rr[k]   += (match.any(dim=1).float() / pos_1idx.float()).sum().item()
                discounts = 1.0 / torch.log2(torch.arange(2, k+2).float())
                dcg[k]  += (matched * discounts).sum().item()

    print("\n====  Métricas en Test  ====")
    for k in args.top_k:
        print(f"  Recall@{k:<5} = {hits[k]/total:.4f}")
        print(f"  MRR@{k:<7} = {rr[k]/total:.4f}")
        print(f"  NDCG@{k:<6} = {dcg[k]/total:.4f}")


if __name__ == "__main__":
    main()
