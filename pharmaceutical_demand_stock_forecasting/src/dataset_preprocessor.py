"""
Carga de ventas diarias y construcción de variables para previsión a un día.

La fila del día t solo contiene información disponible al cierre del día t-1
(retardos y estadísticos móviles desplazados al menos un día, calendario y
retardo 1 de los demás grupos ATC). Por eso puede usarse para predecir y_t sin fuga.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import ALL_ATC_CODES, DATA_DIR, FEATURE_CONFIG, SPLIT_CONFIG

# El CSV usa mes/día/año
DATE_FORMAT = "%m/%d/%Y"


def make_features(
    raw: pd.DataFrame,
    target_atc: str,
    lags: Optional[List[int]] = None,
    rolling_windows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Devuelve la matriz de variables con una fila por día objetivo.

    Añade al final una fila para el día siguiente al último dato (target = NaN):
    es la fila que se usa para la previsión operativa.
    Se descartan las primeras max(lags, ventanas) filas, que no tienen historia completa.
    """

    if target_atc not in ALL_ATC_CODES:
        raise ValueError(f"ATC desconocido '{target_atc}'. Opciones: {ALL_ATC_CODES}")
    lags = lags or FEATURE_CONFIG["lags"]
    windows = rolling_windows or FEATURE_CONFIG["rolling_windows"]

    # Añadimos una fila sintética para el día siguiente al último dato real.
    # Sus variables se calculan con la historia previa y su target queda en NaN.
    next_day = raw["datum"].iloc[-1] + pd.Timedelta(days=1)
    raw = pd.concat([raw, pd.DataFrame({"datum": [next_day]})], ignore_index=True)
    y = raw[target_atc]

    # 1. Retardos autorregresivos (lags): ventas del mismo ATC hace 1, 2, 3, 7, 14, 21 y 28 días.
    feats = pd.DataFrame({"datum": raw["datum"], "target": y})
    for lag in lags:
        feats[f"lag_{lag}"] = y.shift(lag)

    # 2. Estadísticos móviles sobre "past = y.shift(1)" (siempre desplazado 1 día para no incluir y_t).
    past = y.shift(1)
    for w in windows:
        roll = past.rolling(window=w, min_periods=w)
        feats[f"rolling_mean_{w}"] = roll.mean()
        feats[f"rolling_std_{w}"] = roll.std()
        feats[f"rolling_min_{w}"] = roll.min()
        feats[f"rolling_max_{w}"] = roll.max()

    # 3. Variables de calendario y codificación cíclica (seno/coseno).
    # La codificación cíclica evita saltos artificiales entre domingo (6) y lunes (0) o entre dic y ene.
    dt = raw["datum"].dt
    dow, doy = dt.day_of_week, dt.day_of_year
    feats["day_of_week"] = dow
    feats["day_of_month"] = dt.day
    feats["day_of_year"] = doy
    feats["month"] = dt.month
    feats["quarter"] = dt.quarter
    feats["is_weekend"] = (dow >= 5).astype(int)
    feats["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    period = FEATURE_CONFIG["fourier_period_days"]
    for k in range(1, FEATURE_CONFIG["fourier_order"] + 1):
        feats[f"fourier_sin_{k}"] = np.sin(2 * np.pi * k * doy / period)
        feats[f"fourier_cos_{k}"] = np.cos(2 * np.pi * k * doy / period)

    # 4. Variables cruzadas entre grupos ATC (retardo 1 del resto de fármacos).
    # Permiten capturar co-dispensaciones o tendencias generales de afluencia en farmacia.
    for other in ALL_ATC_CODES:
        if other != target_atc:
            feats[f"cross_lag1_{other}"] = raw[other].shift(1)

    # Descartamos el periodo inicial de warmup donde los lags/ventanas tienen NaN.
    warmup = max(max(lags), max(windows))
    return feats.iloc[warmup:].reset_index(drop=True)


@dataclass
class TemporalSplit:
    """
    Partición cronológica train | validación | test (+ fila del día siguiente).

    "frame" contiene todas las filas en orden, las particiones son rangos de índices.
    Con horizonte h el objetivo de la fila t es la demanda acumulada y_t + ... + y_{t+h-1}
    (la que necesita el punto de pedido cuando el plazo de entrega es h días).
    """

    target_atc: str
    frame: pd.DataFrame
    feature_names: List[str]
    train_end: int
    val_end: int
    test_end: int

    def rows(self, part: str) -> slice:
        """Devuelve el rango de índices (slice) correspondiente a cada partición temporal."""
        bounds = {
            "train": (0, self.train_end),
            "val": (self.train_end, self.val_end),
            "test": (self.val_end, self.test_end),
            "train_val": (0, self.val_end),         	# Se usa para reentrenar antes de evaluar en test
            "next": (self.test_end, self.test_end + 1), # Día siguiente al último dato observado
        }
        if part not in bounds:
            raise ValueError(f"Partición desconocida '{part}'")
        return slice(*bounds[part])

    def labeled_rows(self, part: str, horizon: int = 1) -> slice:
        """
	Filas de "part" cuyo objetivo a h días cae entero dentro de "part".

        Recortar las últimas h-1 filas evita entrenar con demanda de la partición siguiente.
        """
        r = self.rows(part)
        return slice(r.start, r.stop - (horizon - 1))

    def target(self, horizon: int = 1) -> np.ndarray:
        """Calcula la demanda acumulada de los próximos "horizon" días: y_t + ... + y_{t+h-1}."""
        y = self.frame["target"]
        return y.rolling(horizon).sum().shift(-(horizon - 1)).to_numpy(dtype=float)

    def X(self, part: str, horizon: Optional[int] = None) -> pd.DataFrame:
        """Sin "horizon": todas las filas (para predecir). Con "horizon": solo las etiquetadas."""
        rows = self.rows(part) if horizon is None else self.labeled_rows(part, horizon)
        return self.frame.iloc[rows][self.feature_names]

    def y(self, part: str, horizon: int = 1) -> np.ndarray:
        """Vector objetivo (demanda real) para la partición "part" y el horizonte indicado."""
        return self.target(horizon)[self.labeled_rows(part, horizon)]

    def dates(self, part: str) -> pd.Series:
        """Serie de fechas correspondiente a la partición "part"."""
        return self.frame["datum"].iloc[self.rows(part)]


class PharmaDataPreprocessor:
    """Gestiona la carga, validación de calidad y partición temporal del CSV diario."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self._daily: Optional[pd.DataFrame] = None	# Caché en memoria para no releer el disco

    def load_daily(self) -> pd.DataFrame:
        """Lee salesdaily.csv y valida que la serie sea diaria, continua y no negativa."""
        if self._daily is None:
            df = pd.read_csv(self.data_dir / "salesdaily.csv")
            df["datum"] = pd.to_datetime(df["datum"], format=DATE_FORMAT)
            df = df.sort_values("datum").reset_index(drop=True)

            # Controles de integridad del dato antes de modelar
            missing = [c for c in ALL_ATC_CODES if c not in df.columns]
            if missing:
                raise ValueError(f"Faltan columnas ATC en salesdaily.csv: {missing}")
            if (df[ALL_ATC_CODES] < 0).any().any():
                raise ValueError("salesdaily.csv contiene ventas negativas")
            gaps = int((df["datum"].diff().dropna() != pd.Timedelta(days=1)).sum())
            if gaps:
                raise ValueError(f"La serie diaria tiene {gaps} saltos de fecha")
            self._daily = df[["datum"] + ALL_ATC_CODES]
        return self._daily.copy()

    def temporal_split(
        self,
        target_atc: str,
        test_ratio: Optional[float] = None,
        validation_days: Optional[int] = None,
    ) -> TemporalSplit:
        """Construye las variables para "target_atc" y define los cortes train | val | test."""
        test_ratio = SPLIT_CONFIG["test_ratio"] if test_ratio is None else test_ratio
        validation_days = SPLIT_CONFIG["validation_days"] if validation_days is None else validation_days

        frame = make_features(self.load_daily(), target_atc)
        n_labeled = len(frame) - 1	# La última fila es el día siguiente, sin target
        val_end = int(n_labeled * (1.0 - test_ratio))
        train_end = val_end - validation_days
        if train_end <= 0:
            raise ValueError("No quedan datos de entrenamiento con esa validación")
        feature_names = [c for c in frame.columns if c not in ("datum", "target")]
        return TemporalSplit(target_atc, frame, feature_names, train_end, val_end, n_labeled)


def sliding_windows(matrix: np.ndarray, positions: np.ndarray, seq_len: int) -> np.ndarray:
    """
    Ventanas (n, seq_len, n_features) que terminan en la fila del día objetivo.

    La fila del día objetivo ya está desplazada (contiene y_{t-1}), así que incluirla
    no introduce fuga, excluirla dejaría a la red sin la observación más reciente.
    """
    positions = np.asarray(positions)
    if positions.min() < seq_len - 1:
        raise ValueError("Posición sin historia suficiente para la ventana")
    # Apila bloques de "seq_len" días consecutivos para alimentar la red BiLSTM (formato 3D).
    return np.stack([matrix[p - seq_len + 1 : p + 1] for p in positions]).astype(np.float32)
