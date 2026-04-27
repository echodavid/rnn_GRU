"""
PyTorch Dataset para sesiones de usuario.

Cada muestra es:
    input_seq  : secuencia de item_idx [0..L-2]
    target_seq : secuencia desplazada   [1..L-1]

Durante el entrenamiento usamos teacher forcing:
  dado el ítem en posición i, predecir el de posición i+1.

Para secuencias de distinto largo se emplea pad_collate con padding=0.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class SessionDataset(Dataset):
    """
    Dataset de sesiones secuenciales.

    Args:
        df         : DataFrame con columnas ['session_id', 'item_idx', 'timestamp']
        max_seq_len: longitud máxima de secuencia (se trunca por la izquierda
                     conservando los ítems más recientes)
    """

    def __init__(self, df: pd.DataFrame, max_seq_len: int = 50):
        self.sequences: list[torch.Tensor] = []

        for _, grp in df.sort_values(["session_id", "timestamp"]).groupby("session_id"):
            seq = torch.tensor(grp["item_idx"].values, dtype=torch.long)
            if len(seq) >= 2:
                # Truncar: conservar los últimos max_seq_len ítems
                if len(seq) > max_seq_len:
                    seq = seq[-max_seq_len:]
                self.sequences.append(seq)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx]
        return seq[:-1], seq[1:]   # input, target


def pad_collate(
    batch: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function para DataLoader.

    Retorna:
        inputs  : (B, T_max)  - secuencias de entrada con padding 0
        targets : (B, T_max)  - secuencias objetivo con padding 0
        lengths : (B,)        - longitudes reales antes de padding
    """
    inputs, targets = zip(*batch)
    lengths = torch.tensor([len(s) for s in inputs], dtype=torch.long)
    inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0)
    targets_padded = pad_sequence(targets, batch_first=True, padding_value=0)
    return inputs_padded, targets_padded, lengths
