"""
GRU4Rec — arquitectura artesanal OPTIMIZADA para aprender cómo funciona una RNN.

Se implementan desde cero (sin nn.GRU / nn.LSTM):

  VanillaRNNCell   h_t = tanh( x_t @ Wx + h_{t-1} @ Wh + b )

  GRUCell (Cho et al., 2014):
    z_t = σ( x_t @ Wz + h_{t-1} @ Uz + bz )   ← compuerta de actualización
    r_t = σ( x_t @ Wr + h_{t-1} @ Ur + br )   ← compuerta de reset
    ñ_t = tanh( x_t @ Wn + (r_t ⊙ h_{t-1}) @ Un + bn ) ← candidato
    h_t = (1 − z_t) ⊙ h_{t-1}  +  z_t ⊙ ñ_t

  Optimización clave (sin perder claridad didáctica):
    Las proyecciones de entrada  x_t @ W  se calculan para TODOS los pasos
    a la vez con un único matmul  (B, T, E) → (B, T, 3H) antes del loop.
    El loop temporal solo ejecuta la parte recurrente  h @ U  + activaciones,
    que es O(H²) por paso — mucho más ligero que los matmuls de entrada.

Memoria eficiente:
  - Training : sampled softmax (~256 negativos, no los 80K ítems)
  - Eval     : score_all_chunked (vocabulario en bloques de 4096)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.config import ModelConfig


# ══════════════════════════════════════════════════════════════════════════════
# Celdas RNN artesanales
# ══════════════════════════════════════════════════════════════════════════════

class VanillaRNNCell(nn.Module):
    """
    Celda RNN básica:
        h_t = tanh( x_t @ Wx  +  h_{t-1} @ Wh  +  b )

    Parámetros:
        Wx : (input_size,  hidden_size)
        Wh : (hidden_size, hidden_size)
    """
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.Wx = nn.Linear(input_size,  hidden_size, bias=True)
        self.Wh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward_step(self, gate_x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        gate_x : (B, hidden_size)  ← ya pre-computado: x_t @ Wx + b
        h      : (B, hidden_size)
        """
        return torch.tanh(gate_x + self.Wh(h))


class GRUCell(nn.Module):
    """
    Celda GRU puerta a puerta.

    Para máxima velocidad, las proyecciones de entrada se fusionan en
    una sola Linear(input_size → 3*hidden_size) y se pre-computan para
    toda la secuencia antes del loop temporal.

    Internamente:
        gates_x = x @ W_in  →  (B, T, 3H)   ← UN solo matmul por capa
        luego en el loop:
          [gz, gr, gn] = gates_x[:, t, :].chunk(3, dim=-1)
          z = σ( gz + h @ Uz )
          r = σ( gr + h @ Ur )
          ñ = tanh( gn + (r⊙h) @ Un )
          h = (1−z)⊙h + z⊙ñ
    """
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

        # Proyecciones de entrada  (3 compuertas fusionadas)
        self.W_in = nn.Linear(input_size, 3 * hidden_size, bias=True)

        # Proyecciones recurrentes  (separadas para poder aplicar r⊙h en ñ)
        self.Uz = nn.Linear(hidden_size, hidden_size, bias=False)  # actualización
        self.Ur = nn.Linear(hidden_size, hidden_size, bias=False)  # reset
        self.Un = nn.Linear(hidden_size, hidden_size, bias=False)  # candidato

    def precompute(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Pre-computa las proyecciones de entrada para toda la secuencia.
        x_seq : (B, T, input_size)
        → gates_x : (B, T, 3H)   ← un solo matmul
        """
        return self.W_in(x_seq)

    def forward_step(self, gates_x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Aplica un paso temporal usando la proyección ya pre-computada.
        gates_x_t : (B, 3H)  — fila t de gates_x
        h         : (B, H)
        → h_new   : (B, H)
        """
        gz, gr, gn = gates_x_t.chunk(3, dim=-1)   # cada una (B, H)

        z = torch.sigmoid(gz + self.Uz(h))         # compuerta actualización
        r = torch.sigmoid(gr + self.Ur(h))         # compuerta reset
        n = torch.tanh(gn + self.Un(r * h))        # candidato
        return (1.0 - z) * h + z * n              # nuevo estado


# ══════════════════════════════════════════════════════════════════════════════
# Modelo completo
# ══════════════════════════════════════════════════════════════════════════════

class GRU4Rec(nn.Module):
    """
    Sistema de recomendación secuencial.

    Flujo:
        item_seq (B,T)
          → Embedding (B,T,E)
          → por cada capa GRU:
              1. precompute(x_seq) → gates_x (B,T,3H)   [1 matmul, fuera del loop]
              2. for t in range(T):                       [loop solo para h@U]
                   h_t = GRUCell.forward_step(gates_x[:,t], h_{t-1})
          → proj → (B,T,E)
          → dot-product con item_emb → scores
    """

    def __init__(self, n_items: int, cfg: ModelConfig):
        super().__init__()
        self.n_items     = n_items
        self.hidden_size = cfg.hidden_size
        self.num_layers  = cfg.num_layers
        E, H = cfg.embedding_dim, cfg.hidden_size

        self.item_emb = nn.Embedding(n_items, E, padding_idx=0)

        cell_cls = GRUCell if cfg.rnn_type.lower() == "gru" else VanillaRNNCell
        self.cells = nn.ModuleList(
            [cell_cls(E if i == 0 else H, H) for i in range(cfg.num_layers)]
        )

        self.dropout = nn.Dropout(cfg.dropout)
        self.proj = nn.Linear(H, E, bias=False) if H != E else nn.Identity()
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.item_emb.weight)
        for cell in self.cells:
            for name, p in cell.named_parameters():
                if p.dim() == 2:
                    nn.init.orthogonal_(p)
                else:
                    nn.init.zeros_(p)

    # ──────────────────────────────────────────────────────────────────────
    # Encoder optimizado
    # ──────────────────────────────────────────────────────────────────────

    def encode(self, item_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            item_seq : (B, T)  LongTensor

        Returns:
            out : (B, T, E)  representación en espacio de embeddings

        Optimización:
            precompute() saca los matmuls  x @ W  fuera del loop temporal.
            El loop solo ejecuta  h @ U  (O(H²) por paso, más barato).
        """
        B, T = item_seq.shape
        device = item_seq.device

        # Embeddings: (B, T, E)
        x = self.dropout(self.item_emb(item_seq))

        for cell in self.cells:
            # ── 1. Pre-computar proyecciones de entrada para todos los pasos
            gates_x = cell.precompute(x)       # (B, T, 3H)  ← UN matmul

            # ── 2. Loop temporal: solo la parte recurrente h @ U
            h = torch.zeros(B, self.hidden_size, device=device)
            out_steps = []
            for t in range(T):
                h = cell.forward_step(gates_x[:, t], h)
                out_steps.append(h)

            x = self.dropout(torch.stack(out_steps, dim=1))  # (B, T, H)

        # Proyectar al espacio de embeddings
        return self.proj(x)   # (B, T, E)

    # ──────────────────────────────────────────────────────────────────────
    # Scores durante training (sampled softmax)
    # ──────────────────────────────────────────────────────────────────────

    def score_items(
        self,
        hidden: torch.Tensor,   # (N, E)
        item_ids: torch.Tensor, # (N, K)  positivo + negativos
    ) -> torch.Tensor:          # (N, K)
        item_vecs = self.item_emb(item_ids)          # (N, K, E)
        return torch.einsum("ne,nke->nk", hidden, item_vecs)

    # ──────────────────────────────────────────────────────────────────────
    # Scores durante evaluación (chunks para no saturar RAM)
    # ──────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def score_all_chunked(
        self,
        hidden: torch.Tensor,   # (N, E)  — puede estar en CPU
        chunk_size: int = 4096,
    ) -> torch.Tensor:          # (N, n_items)
        # Mover el peso del embedding al mismo device que hidden
        emb_w = self.item_emb.weight.to(hidden.device)  # (n_items, E)
        n_items = emb_w.shape[0]
        all_scores = torch.empty(hidden.shape[0], n_items,
                                 dtype=hidden.dtype, device=hidden.device)
        for start in range(0, n_items, chunk_size):
            end = min(start + chunk_size, n_items)
            all_scores[:, start:end] = hidden @ emb_w[start:end].T
        return all_scores

    # ──────────────────────────────────────────────────────────────────────
    # Recomendación interactiva
    # ──────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def recommend(
        self,
        item_seq: torch.Tensor,   # (1, T)
        top_k: int = 10,
        chunk_size: int = 4096,
    ) -> torch.Tensor:            # (top_k,)
        self.eval()
        hidden   = self.encode(item_seq)               # (1, T, E)
        last_h   = hidden[0, -1, :].unsqueeze(0)       # (1, E)
        scores   = self.score_all_chunked(last_h, chunk_size)[0]
        scores[0] = float("-inf")                      # excluir PAD
        _, idx   = torch.topk(scores, k=top_k)
        return idx
