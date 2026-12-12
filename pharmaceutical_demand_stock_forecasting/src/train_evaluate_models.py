"""
Comparativa de modelos de previsión de demanda diaria.

Protocolo:
1. Ajuste en train y predicción de validación (el año anterior al test). Con el error
   de validación se eligen el mejor modelo, los pesos del blending y las épocas de la LSTM.
2. Reajuste en train+validación con esa configuración.
3. Una única evaluación en test. Todos los modelos se evalúan sobre los mismos días.

Se ejecuta dos veces por ATC:
- horizonte 1: demanda del día siguiente (comparativa principal),
- horizonte L: demanda acumulada en el plazo de entrega, que es lo que usa el punto de
  pedido de la simulación de inventario.

Las previsiones se guardan en results/forecasts/{ATC}.csv y {ATC}_h{L}.csv, la simulación
y la API las leen de ahí en lugar de reentrenar.
"""

import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    ALL_MODELS,
    ATC_METADATA,
    BASELINES,
    BENCHMARK_TARGETS,
    ML_MODELS,
    MODEL_CONFIG,
    RESULTS_DIR,
    SPLIT_CONFIG,
    ensure_output_dirs,
    figures_dir,
    forecast_file,
    forecasts_dir,
)
from .dataset_preprocessor import PharmaDataPreprocessor, TemporalSplit, sliding_windows

BLEND_COMPONENTS = ["RandomForest", "XGBoost", "BiLSTM"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, naive_mae_train: float) -> Dict[str, float]:
    """
    MAE, RMSE, WAPE (%), MASE y R².

    MASE = MAE / MAE del naive en entrenamiento: permite comparar series de distinta
    escala, < 1 significa mejor que repetir el último día observado (en train).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    return {
        "MAE": round(float(mae), 4),                                           		# Error absoluto medio (en unidades)
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),  		# Penaliza más los errores grandes
        "WAPE": round(float(np.abs(y_true - y_pred).sum() / y_true.sum() * 100.0), 2),  # Error porcentual ponderado por volumen
        "MASE": round(float(mae / naive_mae_train), 4),                        		# Error escalado frente al Naive en train
        "R2": round(float(r2_score(y_true, y_pred)), 4),                       		# Varianza explicada
    }


def baseline_forecasts(split: TemporalSplit, part: str, history_part: str, horizon: int = 1) -> Dict[str, np.ndarray]:
    """
    Referencias simples para la demanda acumulada en "horizon" días (sin fuga).

    MediaHistorica usa la media diaria de "history_part": es la previsión implícita
    de una política Min-Max estática.
    """
    if horizon > 7:
        raise ValueError("El naive estacional semanal solo está definido para horizonte <= 7")
    y = split.frame["target"]
    r = split.rows(part)
    n = r.stop - r.start
    # Suma de la misma ventana de días de la semana anterior (hace 7 días).
    seasonal = sum(y.shift(7 - k) for k in range(horizon))  			# misma franja de la semana anterior
    return {
        "MediaHistorica": np.full(n, horizon * split.y(history_part).mean()),
        "Naive": horizon * y.shift(1).to_numpy()[r],                      	# Repite el último día conocido × horizonte
        "NaiveEstacional7": seasonal.to_numpy()[r],                       	# Repite la semana anterior
        "MediaMovil7": horizon * y.shift(1).rolling(7).mean().to_numpy()[r],  	# Media de los últimos 7 días × horizonte
    }


def fit_random_forest(X: pd.DataFrame, y: np.ndarray) -> RandomForestRegressor:
    """Entrena un bosque aleatorio (Random Forest) con los hiperparámetros de config.py."""
    return RandomForestRegressor(**MODEL_CONFIG["random_forest"]).fit(X, y)


def uses_tweedie(y: np.ndarray) -> bool:
    """Devuelve True si la proporción de ceros en "y" supera el umbral para usar pérdida Tweedie."""
    return bool(np.mean(y == 0) >= MODEL_CONFIG["xgboost"]["tweedie_min_zero_share"])


def fit_xgboost(X: pd.DataFrame, y: np.ndarray) -> xgb.XGBRegressor:
    """Pérdida Tweedie si la serie tiene muchos ceros (demanda intermitente)."""
    cfg = dict(MODEL_CONFIG["xgboost"])
    cfg.pop("tweedie_min_zero_share")
    power = cfg.pop("tweedie_variance_power")
    # Si hay >= 10 % de días con demanda cero, Tweedie modela mejor la asimetría, si no, error cuadrático estándar.
    if uses_tweedie(y):
        cfg.update(objective="reg:tweedie", tweedie_variance_power=power)
    else:
        cfg.update(objective="reg:squarederror")
    return xgb.XGBRegressor(n_jobs=-1, **cfg).fit(X, y)


class BiLSTMDemandForecaster(nn.Module):
    """LSTM bidireccional + cabeza densa, predice el objetivo a partir de la ventana que acaba en t."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        # Capa recurrente bidireccional: procesa la secuencia de 14 días en ambos sentidos.
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # MLP: toma el último estado oculto concatenado (2 * hidden_dim) y predice un escalar.
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def train_bilstm(
    split: TemporalSplit,
    fit_part: str,
    predict_parts: List[str],
    seed: int,
    horizon: int = 1,
    epochs: Optional[int] = None,
    val_part: Optional[str] = None,
    cfg: Optional[dict] = None,
) -> Dict[str, object]:
    """
    Entrena la BiLSTM en "fit_part" y predice todas las filas de "predict_parts".

    Con "val_part" aplica parada temprana sobre esa partición y devuelve la mejor época.
    Sin "val_part" entrena exactamente "epochs" épocas (reajuste final en train+val).
    Los escaladores se ajustan solo con las filas de "fit_part".
    """
    cfg = cfg or MODEL_CONFIG["bilstm"]
    seq_len = cfg["sequence_length"]
    fit_rows = split.labeled_rows(fit_part, horizon)

    X_all = split.frame[split.feature_names].to_numpy(dtype=np.float32)
    y_all = split.target(horizon).astype(np.float32).reshape(-1, 1)
    # Normalización Z-score ajustada EXCLUSIVAMENTE con "fit_part" para evitar fuga de información.
    scaler_x = StandardScaler().fit(X_all[fit_rows])
    scaler_y = StandardScaler().fit(y_all[fit_rows])
    X_scaled = scaler_x.transform(X_all).astype(np.float32)
    y_scaled = np.nan_to_num(scaler_y.transform(y_all)).astype(np.float32)

    def positions(rows: slice) -> np.ndarray:
        """Índices válidos que tienen al menos "seq_len" días previos para formar ventana."""
        return np.arange(max(rows.start, seq_len - 1), rows.stop)

    def tensors(rows: slice):
        pos = positions(rows)
        return torch.from_numpy(sliding_windows(X_scaled, pos, seq_len)), torch.from_numpy(y_scaled[pos])

    torch.manual_seed(seed)
    model = BiLSTMDemandForecaster(
        input_dim=X_scaled.shape[1],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    X_fit, y_fit = tensors(fit_rows)
    loader = DataLoader(
        TensorDataset(X_fit, y_fit),
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    # Reduce la tasa de aprendizaje a la mitad si la pérdida se estanca durante 3 épocas.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)

    X_val, y_val = tensors(split.labeled_rows(val_part, horizon)) if val_part else (None, None)
    n_epochs = cfg["max_epochs"] if val_part else epochs
    best_loss, best_epoch, best_state, waited = float("inf"), 0, None, 0

    # Bucle principal de entrenamiento por épocas
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_x)
        train_loss /= len(X_fit)

        if val_part is None:
            scheduler.step(train_loss)
            continue
        # Evaluación en validación y parada temprana para evitar sobreajuste
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg["early_stopping_patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds = {}
    with torch.no_grad():
        for part in predict_parts:
            windows = torch.from_numpy(sliding_windows(X_scaled, positions(split.rows(part)), seq_len))
            # Deshacemos el escalado de "y" y truncamos a >= 0 (no existen ventas negativas).
            preds[part] = np.maximum(scaler_y.inverse_transform(model(windows).numpy()).ravel(), 0.0)
    return {"predictions": preds, "best_epoch": best_epoch if val_part else n_epochs}


def blending_weights(components: Dict[str, np.ndarray], y_true: np.ndarray, step: float) -> Dict[str, float]:
    """Pesos convexos (rejilla de paso "step") que minimizan el MAE en validación."""
    names = list(components)
    grid = np.round(np.arange(0.0, 1.0 + step / 2, step), 10)
    best_w, best_mae = None, float("inf")
    # Búsqueda exhaustiva de combinaciones cuya suma sea 1.0 (combinación convexa).
    for w in itertools.product(grid, repeat=len(names)):
        if not np.isclose(sum(w), 1.0):
            continue
        mae = np.mean(np.abs(y_true - sum(wi * components[n] for wi, n in zip(w, names))))
        if mae < best_mae - 1e-12:
            best_w, best_mae = w, mae
    return {n: float(wi) for n, wi in zip(names, best_w)}


def apply_blending(preds: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    """Combina linealmente las predicciones de cada modelo según los pesos óptimos."""
    return sum(weights[n] * np.asarray(preds[n]) for n in weights)


def block_mae(y_true: np.ndarray, y_pred: np.ndarray, n_blocks: int) -> List[float]:
    """MAE por bloques consecutivos del test: indica si la ventaja es estable en el tiempo."""
    return [
        round(float(np.mean(np.abs(t - p))), 4)
        for t, p in zip(np.array_split(y_true, n_blocks), np.array_split(y_pred, n_blocks))
    ]


def evaluate_atc(split: TemporalSplit, horizon: int = 1, lstm_cfg: Optional[dict] = None, log=print) -> Dict[str, object]:
    """Ejecuta el protocolo completo para un ATC y un horizonte, devuelve métricas y previsiones."""
    lstm_cfg = lstm_cfg or MODEL_CONFIG["bilstm"]
    h = horizon
    y_train, y_val, y_test = split.y("train", h), split.y("val", h), split.y("test", h)
    # MAE del modelo Naive en entrenamiento, usado como denominador del MASE.
    lag1_train = split.frame["target"].shift(1).to_numpy()[split.labeled_rows("train", h)]
    naive_mae_train = float(np.nanmean(np.abs(y_train - h * lag1_train)))

    def trim(pred: np.ndarray, part: str) -> np.ndarray:
        """Predicciones de las filas con objetivo completo (para métricas)."""
        r = split.labeled_rows(part, h)
        return pred[: r.stop - r.start]

    # Fase 1: ajuste en train, predicción de validación.
    val_preds = baseline_forecasts(split, "val", history_part="train", horizon=h)
    X_fit, X_val = split.X("train", h), split.X("val")
    val_preds["RandomForest"] = fit_random_forest(X_fit, y_train).predict(X_val)
    val_preds["XGBoost"] = fit_xgboost(X_fit, y_train).predict(X_val)
    # La BiLSTM se entrena con varias semillas y se promedian sus predicciones para reducir varianza.
    lstm_runs = [
        train_bilstm(split, "train", ["val"], seed=s, horizon=h, val_part="val", cfg=lstm_cfg)
        for s in lstm_cfg["seeds"]
    ]
    best_epochs = [run["best_epoch"] for run in lstm_runs]
    val_preds["BiLSTM"] = np.mean([run["predictions"]["val"] for run in lstm_runs], axis=0)
    # Calculamos pesos del Blending y truncamos predicciones negativas a 0.
    weights = blending_weights(
        {m: trim(val_preds[m], "val") for m in BLEND_COMPONENTS}, y_val, MODEL_CONFIG["blending_grid_step"]
    )
    val_preds["Blending"] = apply_blending(val_preds, weights)
    val_preds = {m: np.maximum(p, 0.0) for m, p in val_preds.items()}

    # Selección del mejor modelo global y mejor modelo ML usando ÚNICAMENTE validación (sin tocar test).
    val_metrics = {m: compute_metrics(y_val, trim(val_preds[m], "val"), naive_mae_train) for m in ALL_MODELS}
    selected = min(ALL_MODELS, key=lambda m: val_metrics[m]["MAE"])
    selected_ml = min(ML_MODELS, key=lambda m: val_metrics[m]["MAE"])
    best_baseline = min(BASELINES, key=lambda m: val_metrics[m]["MAE"])
    log(f"  h={h}: elegido en validación {selected} (mejor ML: {selected_ml}), épocas LSTM {best_epochs}")

    # Fase 2: reajuste en train+val, predicción de test y del día siguiente.
    # Se reentrena con todos los datos previos al test usando las épocas y pesos fijados en Fase 1.
    test_preds = baseline_forecasts(split, "test", history_part="train_val", horizon=h)
    next_preds = baseline_forecasts(split, "next", history_part="train_val", horizon=h)
    X_tv, y_tv = split.X("train_val", h), split.y("train_val", h)
    for name, fitter in (("RandomForest", fit_random_forest), ("XGBoost", fit_xgboost)):
        model = fitter(X_tv, y_tv)
        test_preds[name] = model.predict(split.X("test"))
        next_preds[name] = model.predict(split.X("next"))
    final_runs = [
        train_bilstm(split, "train_val", ["test", "next"], seed=s, horizon=h, epochs=max(e, 1), cfg=lstm_cfg)
        for s, e in zip(lstm_cfg["seeds"], best_epochs)
    ]
    lstm_test_by_seed = [run["predictions"]["test"] for run in final_runs]
    test_preds["BiLSTM"] = np.mean(lstm_test_by_seed, axis=0)
    next_preds["BiLSTM"] = np.mean([run["predictions"]["next"] for run in final_runs], axis=0)
    test_preds["Blending"] = apply_blending(test_preds, weights)
    next_preds["Blending"] = apply_blending(next_preds, weights)
    test_preds = {m: np.maximum(p, 0.0) for m, p in test_preds.items()}
    next_preds = {m: np.maximum(p, 0.0) for m, p in next_preds.items()}

    test_metrics = {m: compute_metrics(y_test, trim(test_preds[m], "test"), naive_mae_train) for m in ALL_MODELS}
    n_blocks = SPLIT_CONFIG["test_blocks"]
    blocks = {m: block_mae(y_test, trim(test_preds[m], "test"), n_blocks) for m in ALL_MODELS}
    blocks_won = (
        None
        if selected in BASELINES
        else int(sum(a < b for a, b in zip(blocks[selected], blocks[best_baseline])))
    )

    def frame(part: str, preds: Dict[str, np.ndarray]) -> pd.DataFrame:
        r = split.rows(part)
        return pd.DataFrame(
            {"date": split.dates(part).values, "split": part, "demand": split.frame["target"].to_numpy()[r], **preds}
        )

    forecasts = pd.concat(
        [frame("val", val_preds), frame("test", test_preds), frame("next", next_preds)], ignore_index=True
    )[["date", "split", "demand"] + ALL_MODELS]

    def period(part: str) -> List[str]:
        d = split.dates(part)
        return [str(d.iloc[0].date()), str(d.iloc[-1].date())]

    return {
        "horizon_days": h,
        "split": {
            "train": period("train"),
            "val": period("val"),
            "test": period("test"),
            "n_train": len(y_train),
            "n_val": len(y_val),
            "n_test": len(y_test),
        },
        "naive_mae_train": round(naive_mae_train, 4),
        "xgboost_tweedie": uses_tweedie(y_train),
        "selected_model": selected,
        "selected_ml_model": selected_ml,
        "best_baseline_in_validation": best_baseline,
        "test_blocks_won_vs_best_baseline": blocks_won,
        "blending_weights": weights,
        "bilstm": {
            "seeds": list(lstm_cfg["seeds"]),
            "best_epochs": best_epochs,
            "test_mae_by_seed": [round(float(np.mean(np.abs(y_test - trim(p, "test")))), 4) for p in lstm_test_by_seed],
        },
        "validation": val_metrics,
        "test": test_metrics,
        "test_block_mae": blocks,
        "next_forecast": {
            "first_date": str(split.dates("next").iloc[0].date()),
            **{m: round(float(v[0]), 3) for m, v in next_preds.items()},
        },
        "forecasts": forecasts,
    }


def run_benchmark(
    targets: Optional[List[str]] = None,
    results_dir: Path = RESULTS_DIR,
    lstm_cfg: Optional[dict] = None,
    make_figure: bool = True,
    log=print,
) -> Dict[str, object]:
    """Orquesta el entrenamiento y evaluación para todos los ATC objetivo y guarda métricas/CSVs."""
    targets = targets or BENCHMARK_TARGETS
    ensure_output_dirs(results_dir)
    preprocessor = PharmaDataPreprocessor()
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "targets": targets, "categories": {}}

    for atc in targets:
        log(f"{atc} ({ATC_METADATA[atc]['name_es']})")
        split = preprocessor.temporal_split(atc)
        lead_time = int(ATC_METADATA[atc]["lead_time_days"])
        results = {}
        # Ejecuta para horizonte 1 día (comparativa de modelos) y horizonte L (simulación de stock).
        for h in sorted({1, lead_time}):
            res = evaluate_atc(split, horizon=h, lstm_cfg=lstm_cfg, log=log)
            res.pop("forecasts").to_csv(forecasts_dir(results_dir) / forecast_file(atc, h), index=False)
            _log_table(res, log)
            results[h] = res
        report["categories"][atc] = {**results[1], "lead_time_horizon": results[lead_time]}

    with open(results_dir / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if make_figure:
        plot_benchmark(report, figures_dir(results_dir) / "model_benchmark.png")
    return report


def _log_table(result: Dict[str, object], log) -> None:
    """Imprime por consola la tabla resumen de métricas de validación y test por modelo."""
    log(f"  {'modelo':<17}{'MAE val':>9}{'MAE test':>10}{'MASE test':>11}{'WAPE test':>11}{'R2 test':>9}")
    for m in ALL_MODELS:
        v, t = result["validation"][m], result["test"][m]
        mark = " <- elegido" if m == result["selected_model"] else ""
        log(f"  {m:<17}{v['MAE']:>9.3f}{t['MAE']:>10.3f}{t['MASE']:>11.3f}{t['WAPE']:>11.2f}{t['R2']:>9.3f}{mark}")


def plot_benchmark(report: Dict[str, object], path: Path) -> None:
    """MAE de validación y de test a un día por modelo, marca el elegido en validación."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = report["targets"]
    fig, axes = plt.subplots(len(targets), 1, figsize=(10, 3.2 * len(targets)), constrained_layout=True, squeeze=False)
    x = np.arange(len(ALL_MODELS))
    for ax, atc in zip(axes[:, 0], targets):
        cat = report["categories"][atc]
        val = [cat["validation"][m]["MAE"] for m in ALL_MODELS]
        test = [cat["test"][m]["MAE"] for m in ALL_MODELS]
        ax.bar(x - 0.2, val, 0.4, label="Validación", color="#9aa5b1")
        ax.bar(x + 0.2, test, 0.4, label="Test", color="#2f6690")
        sel = ALL_MODELS.index(cat["selected_model"])
        ax.annotate("elegido", (x[sel] + 0.2, test[sel]), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(ALL_MODELS, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel("MAE (unidades/día)")
        ax.set_title(f"{atc} - {ATC_METADATA[atc]['name_es']} (previsión a 1 día)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_benchmark()
