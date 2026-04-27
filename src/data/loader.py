"""
Carga y preprocesamiento del dataset RetailRocket.

Flujo:
  1. Cargar events.csv
  2. Filtrar ítems con baja frecuencia
  3. Dividir en sesiones (gap > session_gap_minutes)
  4. Codificar item IDs a índices contiguos
  5. Split train / test  (últimas sesiones de cada usuario → test)
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import DataConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Carga bruta
# ---------------------------------------------------------------------------

def load_events(cfg: DataConfig) -> pd.DataFrame:
    """Carga events.csv con tipos correctos."""
    path = Path(cfg.events_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}.\n"
            "Descarga el dataset desde:\n"
            "  https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset\n"
            "y coloca los CSV en data/raw/"
        )
    df = pd.read_csv(
        path,
        header=0,
        names=["timestamp", "visitorid", "event", "itemid", "transactionid"],
        dtype={"visitorid": np.int32, "itemid": np.int32},
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    logger.info("events cargados: %d filas", len(df))
    return df


def load_item_properties(cfg: DataConfig) -> pd.DataFrame:
    """Concatena ambas partes de item_properties (opcional)."""
    frames = []
    for p in [cfg.item_props_part1_path, cfg.item_props_part2_path]:
        if Path(p).exists():
            frames.append(pd.read_csv(p))
    if not frames:
        logger.warning("item_properties no encontrado; se omite.")
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def load_category_tree(cfg: DataConfig) -> pd.DataFrame:
    """Carga el árbol de categorías (opcional)."""
    p = Path(cfg.category_tree_path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, names=["categoryid", "parentid"])


# ---------------------------------------------------------------------------
# Preprocesamiento
# ---------------------------------------------------------------------------

def build_sessions(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """
    Para cada visitor, ordena por timestamp y corta en sesiones
    cuando el gap supera session_gap_minutes.

    Retorna un DataFrame con columna 'session_id' añadida.
    """
    df = df.sort_values(["visitorid", "timestamp"]).reset_index(drop=True)
    gap = pd.Timedelta(minutes=cfg.session_gap_minutes)

    # Detectar cortes de sesión
    same_visitor = df["visitorid"] == df["visitorid"].shift(1)
    time_diff = df["timestamp"] - df["timestamp"].shift(1)
    new_session = ~same_visitor | (time_diff > gap)

    df["session_id"] = new_session.cumsum().astype(np.int32)
    logger.info("Sesiones creadas: %d", df["session_id"].nunique())
    return df


def filter_items(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Elimina ítems con menos de min_item_freq interacciones."""
    counts = df["itemid"].value_counts()
    valid = counts[counts >= cfg.min_item_freq].index
    before = len(df)
    df = df[df["itemid"].isin(valid)].reset_index(drop=True)
    logger.info(
        "Filtrado ítems: %d → %d filas  |  ítems únicos: %d",
        before, len(df), df["itemid"].nunique(),
    )
    return df


def filter_sessions(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Elimina sesiones con menos de min_session_length eventos."""
    sizes = df.groupby("session_id").size()
    valid = sizes[sizes >= cfg.min_session_length].index
    before = df["session_id"].nunique()
    df = df[df["session_id"].isin(valid)].reset_index(drop=True)
    logger.info(
        "Filtrado sesiones: %d → %d sesiones válidas",
        before, df["session_id"].nunique(),
    )
    return df


def encode_items(df: pd.DataFrame):
    """
    Asigna índices contiguos (0-based) a cada itemid.

    Retorna:
        df: con columna 'item_idx'
        item2idx: dict {itemid → idx}
        idx2item: dict {idx → itemid}
        n_items: int  (incluye índice 0 reservado para padding)
    """
    unique_items = sorted(df["itemid"].unique())
    # índice 0 = PAD
    item2idx = {item: idx + 1 for idx, item in enumerate(unique_items)}
    idx2item = {idx: item for item, idx in item2idx.items()}
    df = df.copy()
    df["item_idx"] = df["itemid"].map(item2idx).astype(np.int32)
    n_items = len(unique_items) + 1   # +1 por PAD
    logger.info("Vocabulario de ítems: %d (+ 1 PAD = %d)", len(unique_items), n_items)
    return df, item2idx, idx2item, n_items


def train_test_split_sessions(
    df: pd.DataFrame, cfg: DataConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split basado en tiempo: últimas test_split*100% sesiones → test.
    Esto simula el escenario real donde evaluamos sobre sesiones futuras.
    """
    sessions = df.groupby("session_id")["timestamp"].min().sort_values()
    n_test = max(1, int(len(sessions) * cfg.test_split))
    test_sessions = sessions.iloc[-n_test:].index
    train_df = df[~df["session_id"].isin(test_sessions)].reset_index(drop=True)
    test_df = df[df["session_id"].isin(test_sessions)].reset_index(drop=True)
    logger.info(
        "Split → train: %d sesiones | test: %d sesiones",
        train_df["session_id"].nunique(),
        test_df["session_id"].nunique(),
    )
    return train_df, test_df


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------

def preprocess(cfg: DataConfig):
    """
    Ejecuta el pipeline completo y devuelve:
        train_df, test_df, item2idx, idx2item, n_items
    """
    df = load_events(cfg)
    df = filter_items(df, cfg)
    df = build_sessions(df, cfg)
    df = filter_sessions(df, cfg)
    df, item2idx, idx2item, n_items = encode_items(df)
    train_df, test_df = train_test_split_sessions(df, cfg)
    return train_df, test_df, item2idx, idx2item, n_items
