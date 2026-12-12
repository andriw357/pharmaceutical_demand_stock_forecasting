"""
Simulación de inventario con reposición por punto de pedido (ROP).

Las políticas comparadas comparten la misma regla y solo difieren en la previsión de
la demanda acumulada en el plazo de entrega L (F):
  - estatica:     L × media histórica (Min-Max clásico).
  - dinamica_ma7: L × media móvil de los últimos 7 días.
  - dinamica_ml:  modelo de ML entrenado directamente para la demanda de L días 
                  y elegido en validación (results/forecasts/{ATC}_h{L}.csv).

Regla, al cierre de cada día t (revisión diaria, ventas perdidas sin pedidos pendientes):
  F_t   = previsión de D_{t+1} + ... + D_{t+L}
  ROP_t = F_t + SS
  S_t   = ROP_t + C·F_t/L                  (C = días de stock de ciclo)
  si posición de inventario <= ROP_t: pedir S_t - posición, llega en L' días.

SS es el cuantil "nivel de servicio" del error de F medido en validación (cuantil
empírico, sin suponer normalidad). Así cada política calibra su stock de seguridad
con sus propios errores y con datos anteriores al test.

L' se sortea de una normal(L, sigma_L) redondeada, todas las políticas usan los mismos
sorteos en cada réplica (números aleatorios comunes) para que las diferencias se deban
a la política y no al azar. Con sigma_L < 0,5 casi siempre L' = L.
"""

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import (
    ATC_METADATA,
    INVENTORY_CONFIG,
    RESULTS_DIR,
    ensure_output_dirs,
    figures_dir,
    forecast_file,
    forecasts_dir,
)

# Mapeo de las políticas no-ML a la columna de previsión correspondiente en el CSV.
POLICY_FORECASTS = {"estatica": "MediaHistorica", "dinamica_ma7": "MediaMovil7"}
# Indicadores clave de rendimiento (KPIs) logísticos y económicos calculados en cada réplica.
KPI_NAMES = [
    "fill_rate_pct",      # % de demanda satisfecha directamente con stock disponible
    "lost_units",         # Unidades no servidas por rotura de stock (venta perdida)
    "stockout_days",      # Días en los que hubo al menos una unidad perdida
    "avg_stock_units",    # Nivel medio de inventario al cierre del día
    "n_orders",           # Número total de pedidos emitidos al proveedor
    "holding_cost_eur",   # Coste financiero y de almacenamiento del stock mantenido
    "stockout_cost_eur",  # Coste de penalización por unidades no servidas
    "order_cost_eur",     # Coste administrativo fijo por emisión de pedidos
    "total_cost_eur",     # Coste operativo total = almacenamiento + rotura + pedidos
]


def lead_time_errors(demand: np.ndarray, forecast_total: np.ndarray, lead_time: int) -> np.ndarray:
    """e_j = (D_j + ... + D_{j+L-1}) - F_j, con F_j la previsión de esos L días."""
    if lead_time < 1:
        raise ValueError("El plazo de entrega debe ser >= 1 día")
    # Suma móvil de "lead_time" días reales mediante convolución discreta.
    cumulative = np.convolve(np.asarray(demand, dtype=float), np.ones(lead_time), mode="valid")
    return cumulative - np.asarray(forecast_total, dtype=float)[: len(cumulative)]


def safety_stock(demand: np.ndarray, forecast_total: np.ndarray, lead_time: int, service_level: float) -> float:
    """Cuantil empírico del error en el plazo. Puede ser negativo si la previsión sobreestima."""
    return float(np.quantile(lead_time_errors(demand, forecast_total, lead_time), service_level))


def draw_lead_times(rng: np.random.Generator, mean: float, std: float, shape) -> np.ndarray:
    """Sortea plazos de entrega aleatorios (en días enteros >= 1) siguiendo una Normal(L, sigma_L)."""
    return np.maximum(1, np.rint(rng.normal(mean, std, size=shape))).astype(int)


def simulate_policy(
    demand: np.ndarray,
    rate: np.ndarray,
    ss: float,
    lead_time: int,
    cycle_days: float,
    lead_time_draws: np.ndarray,
    initial_stock: float,
) -> Dict[str, np.ndarray]:
    """Simula una réplica. "rate[t]" es la previsión disponible al cierre del día t."""
    n = len(demand)
    # Vector de llegadas programadas: incluye margen extra por si un pedido llega más allá del día n.
    arrivals = np.zeros(n + int(lead_time_draws.max()) + 1)
    on_hand, on_order = float(initial_stock), 0.0
    stock_end, served, lost, orders = (np.zeros(n) for _ in range(4))

    for t in range(n):
        # 1. Recepción de pedidos que llegan hoy (al inicio del día t).
        on_hand += arrivals[t]
        on_order -= arrivals[t]
        # 2. Atención de la demanda diaria sin backorders: lo que falta se pierde.
        served[t] = min(on_hand, demand[t])
        lost[t] = demand[t] - served[t]
        on_hand -= served[t]
        stock_end[t] = on_hand

        # 3. Revisión de inventario al cierre del día t: regla (s, S) / punto de pedido (ROP).
        rop = max(lead_time * rate[t] + ss, 0.0)
        position = on_hand + on_order  # Posición = stock físico + pedidos en tránsito
        if position <= rop:
            # Se pide lo necesario para alcanzar el nivel objetivo S = ROP + stock de ciclo.
            qty = rop + cycle_days * rate[t] - position
            if qty > 0:
                arrivals[t + lead_time_draws[t]] += qty
                on_order += qty
                orders[t] = qty
    return {"stock_end": stock_end, "served": served, "lost": lost, "orders": orders}


def compute_kpis(sim: Dict[str, np.ndarray], demand: np.ndarray, meta: dict, order_cost: float) -> Dict[str, float]:
    """Calcula los KPIs logísticos y económicos a partir de las series diarias simuladas."""
    holding_per_unit_day = meta["unit_cost_eur"] * meta["holding_cost_rate"] / 365.0
    lost = float(sim["lost"].sum())
    n_orders = int((sim["orders"] > 0).sum())
    holding = float(sim["stock_end"].sum() * holding_per_unit_day)
    stockout = lost * meta["stockout_penalty_eur"]
    ordering = n_orders * order_cost
    return {
        "fill_rate_pct": 100.0 * (1.0 - lost / float(np.sum(demand))),
        "lost_units": lost,
        "stockout_days": int((sim["lost"] > 0).sum()),
        "avg_stock_units": float(sim["stock_end"].mean()),
        "n_orders": n_orders,
        "holding_cost_eur": holding,
        "stockout_cost_eur": stockout,
        "order_cost_eur": ordering,
        "total_cost_eur": holding + stockout + ordering,
    }


def _summary(values: np.ndarray) -> Dict[str, float]:
    """Resume las réplicas Monte Carlo con media e intervalo empírico al 95 % [p2.5, p97.5]."""
    return {
        "mean": round(float(np.mean(values)), 3),
        "p2_5": round(float(np.percentile(values, 2.5)), 3),
        "p97_5": round(float(np.percentile(values, 97.5)), 3),
    }


def run_inventory_experiment(
    atc: str,
    forecasts: pd.DataFrame,
    ml_column: str,
    service_level: float,
    n_replicas: int,
    seed: int,
    lead_time_std: Optional[float] = None,
) -> Dict[str, object]:
    """
    Compara las tres políticas sobre los días de test con "n_replicas" réplicas.

    "forecasts" debe ser el fichero de horizonte L (previsiones de demanda acumulada en L días).
    """
    meta = ATC_METADATA[atc]
    L = int(meta["lead_time_days"])
    sigma_L = float(meta["lead_time_std_days"] if lead_time_std is None else lead_time_std)
    cycle_days = INVENTORY_CONFIG["cycle_days"]
    order_cost = INVENTORY_CONFIG["order_fixed_cost_eur"]

    val = forecasts[forecasts["split"] == "val"]
    test = forecasts[forecasts["split"] == "test"]
    nxt = forecasts[forecasts["split"] == "next"]
    demand = test["demand"].to_numpy(dtype=float)
    policies = {**POLICY_FORECASTS, "dinamica_ml": ml_column}

    params = {}
    for name, col in policies.items():
        # Al cierre de t se usa la previsión que empieza en t+1, la del último día es la fila "next".
        total = np.r_[test[col].to_numpy(dtype=float)[1:], nxt[col].to_numpy(dtype=float)]
        params[name] = {
            "forecast": col,
            "rate": total / L,
            "ss": safety_stock(val["demand"].to_numpy(), val[col].to_numpy(), L, service_level),
        }

    static_rate = params["estatica"]["rate"][0]
    initial_stock = (L + cycle_days) * static_rate + max(params["estatica"]["ss"], 0.0)

    rng = np.random.default_rng(seed)
    lt_draws = draw_lead_times(rng, L, sigma_L, (n_replicas, len(demand)))
    kpis = {name: {k: np.zeros(n_replicas) for k in KPI_NAMES} for name in policies}
    for r in range(n_replicas):
        for name, p in params.items():
            sim = simulate_policy(demand, p["rate"], p["ss"], L, cycle_days, lt_draws[r], initial_stock)
            for k, v in compute_kpis(sim, demand, meta, order_cost).items():
                kpis[name][k][r] = v

    result = {
        "atc_code": atc,
        "service_level": service_level,
        "lead_time_days": L,
        "lead_time_std_days": sigma_L,
        "n_days": len(demand),
        "n_replicas": n_replicas,
        "policies": {},
    }

    # Cobertura del ROP: % de días de test en que ROP_t >= demanda real de los L días siguientes.
    # Usa los ~400 días de decisión, no solo los pocos días con rotura, así que es más estable.
    actual = np.convolve(demand, np.ones(L), mode="valid")[1:]
    for name, p in params.items():
        rop = np.maximum(L * p["rate"][: len(actual)] + p["ss"], 0.0)
        entry = {
            "forecast": p["forecast"],
            "safety_stock_units": round(p["ss"], 3),
            "mean_reorder_point": round(float(rop.mean()), 3),
            "rop_coverage_pct": round(float(np.mean(rop >= actual) * 100.0), 2),
        }
        entry.update({k: _summary(kpis[name][k]) for k in KPI_NAMES})
        if name != "estatica":
            entry["cost_saving_vs_static_eur"] = _summary(kpis["estatica"]["total_cost_eur"] - kpis[name]["total_cost_eur"])
            entry["lost_units_reduction_vs_static"] = _summary(kpis["estatica"]["lost_units"] - kpis[name]["lost_units"])
        result["policies"][name] = entry

    # Sensibilidad a la penalización por rotura: el coste es lineal en las unidades perdidas,
    # Así que basta con reescalar ese término (las decisiones no dependen de los costes).
    result["penalty_sensitivity"] = {}
    for mult in INVENTORY_CONFIG["penalty_multipliers"]:
        cost = {
            name: kpis[name]["holding_cost_eur"] + kpis[name]["order_cost_eur"] + mult * kpis[name]["stockout_cost_eur"]
            for name in policies
        }
        result["penalty_sensitivity"][str(mult)] = {
            name: round(float(np.mean(cost["estatica"] - cost[name])), 2) for name in policies if name != "estatica"
        }
    return result


def reorder_recommendation(
    current_stock: float, on_order: float, rate: float, ss: float, lead_time: int, cycle_days: float
) -> Dict[str, float]:
    """Aplica la regla ROP a un stock real que facilita el usuario."""
    rop = max(lead_time * rate + ss, 0.0)
    order_up_to = rop + cycle_days * rate
    position = current_stock + on_order
    qty = max(order_up_to - position, 0.0) if position <= rop else 0.0
    return {"reorder_point": rop, "order_up_to": order_up_to, "inventory_position": position, "order_quantity": qty}


def load_forecasts(atc: str, horizon: int, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Carga el CSV de previsiones generado previamente por train_evaluate_models.py."""
    path = forecasts_dir(results_dir) / forecast_file(atc, horizon)
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}, ejecuta antes src.train_evaluate_models")
    return pd.read_csv(path, parse_dates=["date"])


def run_all(results_dir: Path = RESULTS_DIR, log=print) -> Dict[str, object]:
    """Ejecuta la simulación para todos los ATC y niveles de servicio y guarda JSON + gráfico."""
    with open(results_dir / "benchmark_metrics.json", encoding="utf-8") as f:
        bench = json.load(f)
    ensure_output_dirs(results_dir)
    cfg = INVENTORY_CONFIG
    report = {"config": dict(cfg), "categories": {}}

    for atc in bench["targets"]:
        lead = bench["categories"][atc]["lead_time_horizon"]
        ml_model = lead["selected_ml_model"]
        forecasts = load_forecasts(atc, lead["horizon_days"], results_dir)
        # Análisis de sensibilidad variando el nivel de servicio objetivo (0.90, 0.95, 0.98).
        runs = {
            str(sl): run_inventory_experiment(atc, forecasts, ml_model, sl, cfg["n_replicas"], cfg["random_seed"])
            for sl in cfg["sensitivity_service_levels"]
        }
        report["categories"][atc] = runs
        _log_result(runs[str(cfg["service_level"])], log)

    with open(results_dir / "inventory_simulation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    plot_tradeoff(report, figures_dir(results_dir) / "inventory_simulation.png")
    return report


def _log_result(res: Dict[str, object], log) -> None:
    """Imprime por consola la tabla comparativa de políticas para un ATC."""
    log(f"{res['atc_code']}  L={res['lead_time_days']}  nivel de servicio={res['service_level']}  réplicas={res['n_replicas']}")
    log(
        f"  {'política':<14}{'previsión':<16}{'cobertura ROP %':>16}{'ROP medio':>11}{'fill rate %':>12}"
        f"{'días rotura':>12}{'stock medio':>12}{'coste €':>9}{'ahorro € [p2.5, p97.5]':>26}"
    )
    for name, p in res["policies"].items():
        saving = p.get("cost_saving_vs_static_eur")
        saving_txt = f"{saving['mean']:.0f} [{saving['p2_5']:.0f}, {saving['p97_5']:.0f}]" if saving else "-"
        log(
            f"  {name:<14}{p['forecast']:<16}{p['rop_coverage_pct']:>16.1f}{p['mean_reorder_point']:>11.1f}"
            f"{p['fill_rate_pct']['mean']:>12.2f}{p['stockout_days']['mean']:>12.1f}"
            f"{p['avg_stock_units']['mean']:>12.1f}{p['total_cost_eur']['mean']:>9.0f}{saving_txt:>26}"
        )


def plot_tradeoff(report: Dict[str, object], path: Path) -> None:
    """
    ROP medio frente a cobertura del ROP en test, por política y nivel de servicio objetivo.

    Una política es mejor si cubre más días con el mismo ROP medio (curva más arriba y a la izquierda).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    atcs = list(report["categories"])
    ncols = 2
    nrows = int(np.ceil(len(atcs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 4 * nrows), constrained_layout=True, squeeze=False)
    colors = {"estatica": "#b23a48", "dinamica_ma7": "#9aa5b1", "dinamica_ml": "#2f6690"}
    for ax, atc in zip(axes.ravel(), atcs):
        runs = report["categories"][atc]
        for name, color in colors.items():
            pts = sorted(
                (float(sl), r["policies"][name]["mean_reorder_point"], r["policies"][name]["rop_coverage_pct"])
                for sl, r in runs.items()
            )
            label = f"{name} ({next(iter(runs.values()))['policies'][name]['forecast']})"
            ax.plot([p[1] for p in pts], [p[2] for p in pts], "o-", color=color, label=label)
            for sl, x, y in pts:
                ax.annotate(f"{sl:.2f}", (x, y), fontsize=7, xytext=(3, -8), textcoords="offset points")
        ax.set_title(f"{atc} - {ATC_METADATA[atc]['name_es']}", fontsize=10)
        ax.set_xlabel("ROP medio en test (unidades)")
        ax.set_ylabel("Cobertura del ROP en test (%)")
        ax.grid(linestyle="--", alpha=0.4)
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(atcs):]:
        ax.axis("off")
    fig.suptitle("Cobertura frente a ROP medio (etiquetas: nivel de servicio objetivo)", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_all()
