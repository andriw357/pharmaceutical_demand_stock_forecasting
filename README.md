# Pharmaceutical Demand & Stock Forecasting (TFM)

**Autor:** Andreas Del Villar  
**Máster:** Máster en Aplicaciones de la Inteligencia Artificial en la Sanidad (CEMP)  
**Repositorio:** https://github.com/andriw357/pharmaceutical_demand_stock_forecasting

Este repositorio contiene el código Python reproducible y la maqueta 3D interactiva desarrollados para el Trabajo Fin de Máster: *"Ecosistema en Bucle Cerrado para la Gestión Hospitalaria: Predicción de Demanda Farmacológica, Reposición Dinámica de Stock y Telemetría en Tiempo Real"*.

## Estructura del repositorio

- [`pharmaceutical_demand_stock_forecasting/`](pharmaceutical_demand_stock_forecasting/README.md): Pipeline de preprocesamiento sin fuga de información, benchmark de 8 modelos (referencias simples, Random Forest, XGBoost, BiLSTM en PyTorch y blending), simulación estocástica de reposición por punto de pedido (ROP) y suite de pruebas unitarias.
- [`06_Maqueta/`](06_Maqueta/): Maqueta 3D interactiva (Three.js / WebGL) y scripts de generación (`export_trayectorias.py` y `build_maqueta.py`) que visualizan los resultados reales del benchmark y las trayectorias diarias de la simulación.

## Ejecución rápida

### 1. Pipeline Python y tests

```bash
cd pharmaceutical_demand_stock_forecasting
pip install -r requirements.txt

python -m src.train_evaluate_models
python -m src.inventory_stock_twin
python -m unittest discover -s tests -t .
```

### 2. Maqueta 3D interactiva

Para regenerar los datos de la maqueta desde los resultados del pipeline (desde la raíz del repositorio):

```bash
python 06_Maqueta/export_trayectorias.py
python 06_Maqueta/build_maqueta.py
```

Para visualizarla, abre `06_Maqueta/maqueta.html` en un navegador (o sirve la carpeta con `python -m http.server`).
