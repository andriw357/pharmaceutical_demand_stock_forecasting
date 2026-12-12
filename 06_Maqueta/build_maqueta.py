"""Genera maqueta.html y maqueta_data.json a partir de los resultados del pipeline.

Toda cifra que muestra la maqueta sale de:
  pharmaceutical_demand_stock_forecasting/results/benchmark_metrics.json
  pharmaceutical_demand_stock_forecasting/results/inventory_simulation.json
  pharmaceutical_demand_stock_forecasting/results/forecasts/{ATC}.csv
  06_Maqueta/trayectorias.json  (réplica 0 día a día; la genera export_trayectorias.py)

Uso:  python 06_Maqueta/build_maqueta.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
TFM = AQUI.parent
PKG = TFM / "pharmaceutical_demand_stock_forecasting"
RES = PKG / "results"
sys.path.insert(0, str(TFM))

from pharmaceutical_demand_stock_forecasting.src.config import ATC_METADATA  # noqa: E402

MODELOS = ["MediaHistorica", "Naive", "NaiveEstacional7", "MediaMovil7",
           "RandomForest", "XGBoost", "BiLSTM", "Blending"]
POLITICAS = ["estatica", "dinamica_ma7", "dinamica_ml"]
CAMPOS_SIM = ["safety_stock_units", "mean_reorder_point", "rop_coverage_pct"]


def r(x, d=3):
    return None if x is None else round(float(x), d)


def construir():
    bm = json.loads((RES / "benchmark_metrics.json").read_text(encoding="utf-8"))
    sim = json.loads((RES / "inventory_simulation.json").read_text(encoding="utf-8"))
    orden = bm["targets"]

    datos = {
        "order": orden,
        "meta": {
            "generado": bm["generated_at"],
            "split": bm["categories"][orden[0]]["split"],
            "replicas": sim["config"]["n_replicas"],
            "semilla": sim["config"]["random_seed"],
            "dias_ciclo": sim["config"]["cycle_days"],
            "coste_pedido": sim["config"]["order_fixed_cost_eur"],
            "niveles": sim["config"]["sensitivity_service_levels"],
            "multiplicadores": sim["config"]["penalty_multipliers"],
        },
        "atc": {}, "bench": {}, "series": {}, "sim": {},
    }

    for a in orden:
        m = ATC_METADATA[a]
        datos["atc"][a] = {
            "nombre": m["name_es"], "principios": m["active_ingredients"],
            "plazo": m["lead_time_days"], "plazo_std": m["lead_time_std_days"],
            "coste_unitario": m["unit_cost_eur"], "penalizacion": m["stockout_penalty_eur"],
            "mantenimiento": m["holding_cost_rate"],
        }
        c = bm["categories"][a]
        datos["bench"][a] = {
            "elegido": c["selected_model"],
            "mejor_ref_validacion": c["best_baseline_in_validation"],
            "bloques_ganados": c["test_blocks_won_vs_best_baseline"],
            "pesos": c["blending_weights"],
            "epocas_bilstm": c["bilstm"]["best_epochs"],
            "tweedie": c["xgboost_tweedie"],
            "test": {k: {kk: r(vv) for kk, vv in v.items()} for k, v in c["test"].items()},
            "validacion": {k: {kk: r(vv) for kk, vv in v.items()} for k, v in c["validation"].items()},
        }
        f = pd.read_csv(RES / "forecasts" / f"{a}.csv")
        f = f[f["split"] == "test"].reset_index(drop=True)
        datos["series"][a] = {
            "fecha": f["date"].tolist(),
            "real": [r(v, 2) for v in f["demand"]],
            "ma7": [r(v, 2) for v in f["MediaMovil7"]],
            "ml": [r(v, 2) for v in f[c["selected_model"]]],
        }
        datos["sim"][a] = {}
        for sl, bloque in sim["categories"][a].items():
            pol = {}
            for p in POLITICAS:
                x = bloque["policies"][p]
                d = {k: r(x[k]) for k in CAMPOS_SIM}
                d["dias_rotura"] = r(x["stockout_days"]["mean"], 2)
                d["fill_rate"] = r(x["fill_rate_pct"]["mean"], 2)
                d["coste_total"] = r(x["total_cost_eur"]["mean"], 1)
                d["perdidas"] = {k: r(x["lost_units"][k], 1) for k in ("mean", "p2_5", "p97_5")}
                d["pedidos"] = r(x["n_orders"]["mean"], 1)
                if "cost_saving_vs_static_eur" in x:
                    s = x["cost_saving_vs_static_eur"]
                    d["ahorro"] = {"m": r(s["mean"], 1), "lo": r(s["p2_5"], 1), "hi": r(s["p97_5"], 1)}
                pol[p] = d
            datos["sim"][a][sl] = {
                "plazo": bloque["lead_time_days"],
                "politicas": pol,
                "sensibilidad": {k: {p: r(v, 1) for p, v in vv.items()}
                                 for k, vv in bloque["penalty_sensitivity"].items()},
            }
    datos["tray"] = cargar_trayectorias(datos)
    return datos


def cargar_trayectorias(datos):
    """Réplica 0 día a día (generada por export_trayectorias.py), incrustada como D.tray."""
    ruta = AQUI / "trayectorias.json"
    if not ruta.exists():
        sys.exit("Falta 06_Maqueta/trayectorias.json. Genéralo antes con: "
                 "python 06_Maqueta/export_trayectorias.py")
    t = json.loads(ruta.read_text(encoding="utf-8"))
    for a in datos["order"]:
        if a not in t["atc"]:
            sys.exit(f"trayectorias.json no contiene {a}. Vuelve a ejecutar export_trayectorias.py")
        x = t["atc"][a]
        if x["fecha"] != datos["series"][a]["fecha"]:
            sys.exit(f"Las fechas de trayectorias.json ({a}) no coinciden con el test de forecasts/{a}.csv. "
                     "Vuelve a ejecutar export_trayectorias.py")
        x["fecha"] = [x["fecha"][0], x["fecha"][-1]]  # las fechas diarias ya están en D.series
        for p in POLITICAS:
            if p not in x["politicas"]:
                sys.exit(f"trayectorias.json no contiene la política {p} para {a}")
    return t


def main():
    datos = construir()
    (AQUI / "maqueta_data.json").write_text(
        json.dumps(datos, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    plantilla = (AQUI / "maqueta_template.html").read_text(encoding="utf-8")
    html = plantilla.replace("__DATA__", json.dumps(datos, ensure_ascii=False, separators=(",", ":")))
    (AQUI / "maqueta.html").write_text(html, encoding="utf-8")
    print(f"maqueta.html: {len(html) / 1024:.0f} KB, generado {datos['meta']['generado']}")


if __name__ == "__main__":
    main()
