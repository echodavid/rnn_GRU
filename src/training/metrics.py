"""
Métricas de evaluación para sistemas de recomendación.

Métricas implementadas:
    - Recall@K   : fracción de ítems relevantes presentes en el top-K
    - MRR@K      : Mean Reciprocal Rank (posición de la primera coincidencia)
    - NDCG@K     : Normalized Discounted Cumulative Gain

Todas operan sobre tensores (B, n_items) de logits y (B,) de targets.
"""
import torch
import numpy as np


def recall_at_k(
    logits: torch.Tensor, targets: torch.Tensor, k: int
) -> float:
    """
    Args:
        logits  : (N, n_items) — puntuaciones por ítem
        targets : (N,)         — índice correcto para cada muestra
        k       : int

    Returns:
        recall : float en [0, 1]
    """
    _, topk_idx = torch.topk(logits, k, dim=-1)          # (N, K)
    hit = (topk_idx == targets.unsqueeze(1)).any(dim=1)  # (N,) bool
    return hit.float().mean().item()


def mrr_at_k(
    logits: torch.Tensor, targets: torch.Tensor, k: int
) -> float:
    """Mean Reciprocal Rank @K."""
    _, topk_idx = torch.topk(logits, k, dim=-1)           # (N, K)
    match = topk_idx == targets.unsqueeze(1)               # (N, K) bool
    # posición (1-indexed) de la primera coincidencia; 0 si no hay
    ranks = (match.float() * torch.arange(1, k + 1, device=logits.device)).argmax(dim=1) + 1
    hit = match.any(dim=1).float()
    rr = hit / ranks.float()
    return rr.mean().item()


def ndcg_at_k(
    logits: torch.Tensor, targets: torch.Tensor, k: int
) -> float:
    """Normalized Discounted Cumulative Gain @K."""
    _, topk_idx = torch.topk(logits, k, dim=-1)           # (N, K)
    match = (topk_idx == targets.unsqueeze(1)).float()     # (N, K)
    # DCG: relevancia / log2(posición + 1)
    positions = torch.arange(2, k + 2, dtype=torch.float, device=logits.device)
    discounts = 1.0 / torch.log2(positions)               # (K,)
    dcg = (match * discounts).sum(dim=1)                  # (N,)
    # IDCG = 1.0 (solo hay un ítem relevante)
    return dcg.mean().item()


def compute_all_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    top_k_list: list[int],
) -> dict[str, float]:
    """Retorna dict con todas las métricas para cada K."""
    results = {}
    for k in top_k_list:
        results[f"Recall@{k}"] = recall_at_k(logits, targets, k)
        results[f"MRR@{k}"] = mrr_at_k(logits, targets, k)
        results[f"NDCG@{k}"] = ndcg_at_k(logits, targets, k)
    return results
