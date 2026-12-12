"""Exporta una réplica diaria real de la simulación de inventario para animarla en la maqueta.

Usa las mismas funciones, la misma semilla y los mismos sorteos de plazo que
pharmaceutical_demand_stock_forecasting/src/inventory_stock_twin.py. La réplica 0 se muestra día a día.
Para comprobar que la exportación reproduce el pipeline, también simula las 50 réplicas y compara la
media del coste total con results/inventory_simulation.json (debe coincidir con 3 decimales).

Salida: 06_Maqueta/trayectorias.json
"""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
TFM = AQUI.parent
sys.path.insert(0, str(TFM))

from pharmaceutical_demand_stock_forecasting.src.config import ATC_METADATA, INVENTORY_CONFIG, RESULTS_DIR  # noqa: E402
from pharmaceutical_demand_stock_forecasting.src.inventory_stock_twin import (  # noqa: E402
    POLICY_FORECASTS, compute_kpis, draw_lead_times, load_forecasts, safety_stock, simulate_policy)

NIVEL = INVENTORY_CONFIG["service_level"]
REPLICA = 0


def exportar():
    bench = json.loads((RESULTS_DIR / "benchmark_metrics.json").read_text(encoding="utf-8"))
    ref = json.loads((RESULTS_DIR / "inventory_simulation.json").read_text(encoding="utf-8"))
    out = {"nivel_servicio": NIVEL, "replica": REPLICA, "semilla": INVENTORY_CONFIG["random_seed"], "atc": {}}

    for atc in bench["targets"]:
        meta = ATC_METADATA[atc]
        lead = bench["categories"][atc]["lead_time_horizon"]
        fc = load_forecasts(atc, lead["horizon_days"])
        ml_col = lead["selected_ml_model"]
        L = int(meta["lead_time_days"])
        sigma = float(meta["lead_time_std_days"])
        cyc = INVENTORY_CONFIG["cycle_days"]
        val, test, nxt = (fc[fc["split"] == s] for s in ("val", "test", "next"))
        demand = test["demand"].to_numpy(dtype=float)
        pols = {**POLICY_FORECASTS, "dinamica_ml": ml_col}
        params = {}
        for name, col in pols.items():
            total = np.r_[test[col].to_numpy(dtype=float)[1:], nxt[col].to_numpy(dtype=float)]
            params[name] = {"rate": total / L, "ss": safety_stock(val["demand"].to_numpy(), val[col].to_numpy(), L, NIVEL)}
        init = (L + cyc) * params["estatica"]["rate"][0] + max(params["estatica"]["ss"], 0.0)
        rng = np.random.default_rng(INVENTORY_CONFIG["random_seed"])
        draws = draw_lead_times(rng, L, sigma, (INVENTORY_CONFIG["n_replicas"], len(demand)))

        # Comprobación contra el pipeline: media de las 50 réplicas
        costes = {n: [] for n in pols}
        for r in range(INVENTORY_CONFIG["n_replicas"]):
            for n, p in params.items():
                s = simulate_policy(demand, p["rate"], p["ss"], L, cyc, draws[r], init)
                costes[n].append(compute_kpis(s, demand, meta, INVENTORY_CONFIG["order_fixed_cost_eur"])["total_cost_eur"])
        for n in pols:
            esperado = ref["categories"][atc][str(NIVEL)]["policies"][n]["total_cost_eur"]["mean"]
            obtenido = float(np.mean(costes[n]))
            assert abs(esperado - obtenido) < 0.01, (atc, n, esperado, obtenido)

        politicas = {}
        for n, p in params.items():
            s = simulate_policy(demand, p["rate"], p["ss"], L, cyc, draws[REPLICA], init)
            assert np.allclose(s["served"] + s["lost"], demand) and (s["stock_end"] >= -1e-9).all()
            rop = np.maximum(L * p["rate"] + p["ss"], 0.0)
            ped = [{"dia": int(t), "cantidad": round(float(s["orders"][t]), 2), "plazo": int(draws[REPLICA][t])}
                   for t in range(len(demand)) if s["orders"][t] > 0]
            politicas[n] = {
                "stock": [round(float(v), 2) for v in s["stock_end"]],
                "perdidas": [round(float(v), 2) for v in s["lost"]],
                "rop": [round(float(v), 2) for v in rop],
                "ss": round(float(p["ss"]), 2),
                "pedidos": ped,
            }
        out["atc"][atc] = {
            "fecha": test["date"].dt.strftime("%Y-%m-%d").tolist(),
            "demanda": [round(float(v), 2) for v in demand],
            "plazo": L, "stock_inicial": round(float(init), 2), "politicas": politicas,
        }
    return out


if __name__ == "__main__":
    datos = exportar()
    (AQUI / "trayectorias.json").write_text(json.dumps(datos, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for a, d in datos["atc"].items():
        print(a, {n: (round(sum(p["perdidas"]), 1), len(p["pedidos"])) for n, p in d["politicas"].items()})
    print("trayectorias.json:", round((AQUI / "trayectorias.json").stat().st_size / 1024), "KB; verificación contra el pipeline: OK")
