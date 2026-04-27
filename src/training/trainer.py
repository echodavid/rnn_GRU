"""
Bucle de entrenamiento y evaluación del modelo GRU4Rec.
"""
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.gru4rec import GRU4Rec
from src.training.metrics import compute_all_metrics
from src.utils.config import TrainConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Función de pérdida — Sampled Softmax
# ---------------------------------------------------------------------------

def sampled_softmax_loss(
    model,
    hidden_valid: torch.Tensor,   # (N, E)  estados ocultos en posiciones no-PAD
    pos_ids: torch.Tensor,        # (N,)    índices de ítems positivos
    n_neg: int,
) -> torch.Tensor:
    """
    Para cada muestra válida:
      - el ítem positivo es la clase 0
      - se samplea n_neg ítems negativos uniformemente
      - se computa cross-entropy sobre solo (1 + n_neg) ítems

    Memoria:  O(N × (1 + n_neg) × E)  en vez de  O(N × n_items × E).
    Con N~5000 y n_neg=256:  ~5 MB  vs  ~5 GB.
    """
    N = hidden_valid.shape[0]
    n_items = model.item_emb.weight.shape[0]

    # Samplear negativos  (N, n_neg)  — se permiten colisiones, es aceptable
    neg_ids = torch.randint(
        1, n_items, (N, n_neg), device=hidden_valid.device
    )

    # Concatenar positivo (col 0) + negativos → (N, 1 + n_neg)
    item_ids = torch.cat([pos_ids.unsqueeze(1), neg_ids], dim=1)  # (N, 1+n_neg)

    # Scores  (N, 1+n_neg)
    scores = model.score_items(hidden_valid, item_ids)

    # Target = índice 0 (el positivo) para todas las filas
    labels = torch.zeros(N, dtype=torch.long, device=hidden_valid.device)

    return nn.functional.cross_entropy(scores, labels)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(
        self,
        model: GRU4Rec,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        cfg: TrainConfig,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.cfg = cfg
        self.device = device

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=3
        )

        self.best_recall = 0.0
        self.history: list[dict] = []

    # ------------------------------------------------------------------

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for step, (inputs, targets, lengths) in enumerate(self.train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            # encode en CPU si el device es MPS (el loop Python over T
            # genera muchos kernels síncronos pequeños en MPS → más lento que CPU)
            enc_device = torch.device("cpu") if self.device.type == "mps" else self.device
            hidden = self.model.encode(inputs.to(enc_device))   # (B, T, E)

            # Extraer solo posiciones no-PAD
            mask = targets != 0                          # (B, T)
            # hidden puede estar en CPU (MPS workaround), targets en MPS → alinear
            mask_cpu = mask.to(enc_device)
            hidden_valid = hidden[mask_cpu]              # (N, E)  en enc_device
            pos_ids = targets[mask].to(enc_device)       # (N,)

            if hidden_valid.shape[0] == 0:
                continue

            loss = sampled_softmax_loss(
                self.model, hidden_valid, pos_ids, self.cfg.n_neg_samples
            )
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            if step % self.cfg.log_every == 0:
                logger.info(
                    "Epoch %d  step %d/%d  loss=%.4f",
                    epoch, step, len(self.train_loader), loss.item(),
                )

        return total_loss / max(n_batches, 1)

    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """
        Evaluación en streaming: procesa cada mini-batch, extrae top-K
        inmediatamente y acumula solo contadores pequeños (hits, rr, dcg).

        Memoria máxima: O(batch_size × n_items) — nunca O(N_total × n_items).
        """
        self.model.eval()
        max_k = max(self.cfg.top_k)

        # Contadores acumulados por K: hits, reciprocal rank, dcg, total
        hits   = {k: 0.0 for k in self.cfg.top_k}
        rr     = {k: 0.0 for k in self.cfg.top_k}
        dcg    = {k: 0.0 for k in self.cfg.top_k}
        total  = 0

        for inputs, targets, _lengths in self.valid_loader:
            inputs  = inputs.to(self.device)
            targets = targets.to(self.device)

            hidden = self.model.encode(inputs)    # (B, T, E)
            mask   = targets != 0
            hidden_valid = hidden[mask].cpu()     # (N, E)
            pos_ids      = targets[mask].cpu()    # (N,)

            if hidden_valid.shape[0] == 0:
                continue

            # ── Sub-batching para evitar OOM ──────────────────────────────
            # score_all_chunked crea (N, n_items) en RAM.
            # Con N grande (batch_size * T) eso puede superar varios GB.
            # Procesar en trozos de EVAL_SUB_BS posiciones mantiene el pico
            # en ~EVAL_SUB_BS * n_items * 4 bytes (≈ 60 MB con 512 y 30k ítems).
            EVAL_SUB_BS = 512
            for sb in range(0, hidden_valid.shape[0], EVAL_SUB_BS):
                h_sb = hidden_valid[sb : sb + EVAL_SUB_BS]   # (sb, E)
                p_sb = pos_ids[sb : sb + EVAL_SUB_BS]        # (sb,)

                scores = self.model.score_all_chunked(h_sb, chunk_size=4096)
                scores[:, 0] = float("-inf")          # excluir PAD

                _, topk_idx = torch.topk(scores, max_k, dim=-1)  # (sb, max_k)

                total += p_sb.shape[0]

                for k in self.cfg.top_k:
                    pred_k  = topk_idx[:, :k]                          # (sb, k)
                    match   = (pred_k == p_sb.unsqueeze(1))            # (sb, k) bool

                    hits[k] += match.any(dim=1).float().sum().item()

                    matched  = match.float()
                    pos_1idx = (matched * torch.arange(1, k + 1)).argmax(dim=1) + 1
                    hit_mask = match.any(dim=1).float()
                    rr[k]   += (hit_mask / pos_1idx.float()).sum().item()

                    discounts = 1.0 / torch.log2(torch.arange(2, k + 2).float())
                    dcg[k]  += (matched * discounts).sum().item()

        if total == 0:
            return {}

        results = {}
        for k in self.cfg.top_k:
            results[f"Recall@{k}"] = hits[k] / total
            results[f"MRR@{k}"]    = rr[k]   / total
            results[f"NDCG@{k}"]   = dcg[k]  / total
        return results

    # ------------------------------------------------------------------

    def fit(self):
        """Bucle principal de entrenamiento."""
        logger.info("Iniciando entrenamiento por %d épocas", self.cfg.epochs)
        recall_key = f"Recall@{self.cfg.top_k[0]}"

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            elapsed_train = time.time() - t0

            do_eval = (epoch % self.cfg.eval_every == 0) or (epoch == self.cfg.epochs)

            if do_eval:
                t1 = time.time()
                metrics = self.evaluate()
                elapsed_eval = time.time() - t1
                monitor = metrics.get(recall_key, 0.0)
                self.scheduler.step(monitor)

                entry = {"epoch": epoch, "loss": train_loss, **metrics}
                self.history.append(entry)

                logger.info(
                    "Epoch %d  loss=%.4f  %s=%.4f  train=%.0fs  eval=%.0fs",
                    epoch, train_loss, recall_key, monitor,
                    elapsed_train, elapsed_eval,
                )
                for k, v in metrics.items():
                    logger.info("  %s = %.4f", k, v)

                if monitor > self.best_recall:
                    self.best_recall = monitor
                    self._save_checkpoint(epoch, metrics)
            else:
                logger.info(
                    "Epoch %d  loss=%.4f  (%.0fs)  [sin eval]",
                    epoch, train_loss, elapsed_train,
                )

        logger.info("Mejor %s = %.4f", recall_key, self.best_recall)
        return self.history

    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int, metrics: dict):
        ckpt = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "metrics": metrics,
        }
        path = Path(self.cfg.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, path)
        logger.info("Checkpoint guardado en %s", path)

    def load_best(self):
        """Carga el mejor checkpoint en el modelo."""
        ckpt = torch.load(self.cfg.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        logger.info(
            "Modelo cargado desde epoch %d  métricas=%s",
            ckpt["epoch"], ckpt["metrics"],
        )
