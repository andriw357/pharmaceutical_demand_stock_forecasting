"""
Rutas, metadatos ATC y parámetros del proyecto.

Los parámetros logísticos y económicos de ATC_METADATA (plazo de entrega, coste
unitario, tasa anual de almacenamiento, penalización por unidad no servida) son
SUPUESTOS para la simulación. No proceden del dataset ni de una fuente
publicada, por eso la simulación incluye un análisis de sensibilidad.
"""

from pathlib import Path

# Rutas base del proyecto calculadas de forma relativa a este archivo (evita rutas absolutas fijas).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Carpeta con el dataset original (salesdaily.csv)
DATA_DIR = PROJECT_ROOT / "data"
# Carpeta donde se guardan métricas, figuras y previsiones     
RESULTS_DIR = PROJECT_ROOT / "results"



def figures_dir(results_dir: Path = RESULTS_DIR) -> Path:
    """Devuelve la subcarpeta donde se guardan los gráficos."""
    return results_dir / "figures"



def forecasts_dir(results_dir: Path = RESULTS_DIR) -> Path:
    """Devuelve la subcarpeta donde se guardan los CSV con las predicciones diarias."""
    return results_dir / "forecasts"



def forecast_file(atc: str, horizon: int = 1) -> str:
    """Nombre del CSV de previsiones de un ATC (días acumulados)."""
# Para horizonte 1 día se usa "{ATC}.csv" y para el plazo de entrega L se usa "{ATC}_h{L}.csv".
    return f"{atc}.csv" if horizon == 1 else f"{atc}_h{horizon}.csv"



def ensure_output_dirs(results_dir: Path = RESULTS_DIR) -> None:
    """Crea las carpetas de salida."""
    for path in (results_dir, figures_dir(results_dir), forecasts_dir(results_dir)):
        path.mkdir(parents=True, exist_ok=True)



# Ventas diarias de una farmacia comunitaria agregadas por grupo ATC.
# Los principios activos son ejemplos del grupo, no lo que vendió la farmacia.
ATC_METADATA = {
    "M01AB": {
        "code": "M01AB",
        "name_es": "AINE derivados del ácido acético",
        "name_en": "Anti-inflammatory and antirheumatic products, acetic acid derivatives",
        "active_ingredients": ["Diclofenaco", "Aceclofenaco"],
        "lead_time_days": 3,
        "lead_time_std_days": 0.5,
        "unit_cost_eur": 4.50,
        "holding_cost_rate": 0.15,
        "stockout_penalty_eur": 25.0,
    },
    "M01AE": {
        "code": "M01AE",
        "name_es": "AINE derivados del ácido propiónico",
        "name_en": "Anti-inflammatory and antirheumatic products, propionic acid derivatives",
        "active_ingredients": ["Ibuprofeno", "Naproxeno", "Dexketoprofeno"],
        "lead_time_days": 2,
        "lead_time_std_days": 0.3,
        "unit_cost_eur": 3.20,
        "holding_cost_rate": 0.12,
        "stockout_penalty_eur": 18.0,
    },
    "N02BA": {
        "code": "N02BA",
        "name_es": "Analgésicos: ácido salicílico y derivados",
        "name_en": "Analgesics and antipyretics, salicylic acid and derivatives",
        "active_ingredients": ["Ácido acetilsalicílico"],
        "lead_time_days": 3,
        "lead_time_std_days": 0.4,
        "unit_cost_eur": 2.80,
        "holding_cost_rate": 0.10,
        "stockout_penalty_eur": 30.0,
    },
    "N02BE": {
        "code": "N02BE",
        "name_es": "Analgésicos: anilidas",
        "name_en": "Analgesics and antipyretics, anilides",
        "active_ingredients": ["Paracetamol"],
        "lead_time_days": 2,
        "lead_time_std_days": 0.2,
        "unit_cost_eur": 2.10,
        "holding_cost_rate": 0.10,
        "stockout_penalty_eur": 20.0,
    },
    "N05B": {
        "code": "N05B",
        "name_es": "Ansiolíticos",
        "name_en": "Psycholeptics, anxiolytics",
        "active_ingredients": ["Diazepam", "Lorazepam", "Alprazolam"],
        "lead_time_days": 4,
        "lead_time_std_days": 0.6,
        "unit_cost_eur": 5.80,
        "holding_cost_rate": 0.20,
        "stockout_penalty_eur": 45.0,
    },
    "N05C": {
        "code": "N05C",
        "name_es": "Hipnóticos y sedantes",
        "name_en": "Psycholeptics, hypnotics and sedatives",
        "active_ingredients": ["Zolpidem", "Zopiclona"],
        "lead_time_days": 3,
        "lead_time_std_days": 0.5,
        "unit_cost_eur": 6.20,
        "holding_cost_rate": 0.18,
        "stockout_penalty_eur": 35.0,
    },
    "R03": {
        "code": "R03",
        "name_es": "Fármacos para enfermedades obstructivas de las vías respiratorias",
        "name_en": "Drugs for obstructive airway diseases",
        "active_ingredients": ["Salbutamol", "Budesonida", "Ipratropio"],
        "lead_time_days": 3,
        "lead_time_std_days": 0.5,
        "unit_cost_eur": 8.40,
        "holding_cost_rate": 0.15,
        "stockout_penalty_eur": 50.0,
    },
    "R06": {
        "code": "R06",
        "name_es": "Antihistamínicos de uso sistémico",
        "name_en": "Antihistamines for systemic use",
        "active_ingredients": ["Cetirizina", "Loratadina"],
        "lead_time_days": 2,
        "lead_time_std_days": 0.3,
        "unit_cost_eur": 3.90,
        "holding_cost_rate": 0.12,
        "stockout_penalty_eur": 22.0,
    },
}

# Lista completa de los 8 grupos presentes en el dataset.
ALL_ATC_CODES = list(ATC_METADATA.keys())

# 4 grupos evaluados en el benchmark principal del TFM:
# Analgésicos (N02BE), AINE (M01AE), respiratorio estacional (R03) y ansiolíticos (N05B).
BENCHMARK_TARGETS = ["N02BE", "M01AE", "R03", "N05B"]

# Modelos de referencia simples (heurísticas sin entrenamiento ML) para comprobar si la IA aporta valor real.
BASELINES = ["MediaHistorica", "Naive", "NaiveEstacional7", "MediaMovil7"]

# Modelos supervisados de Machine Learning, Deep Learning (BiLSTM) y combinación (Blending).
ML_MODELS = ["RandomForest", "XGBoost", "BiLSTM", "Blending"]
ALL_MODELS = BASELINES + ML_MODELS

# Configuración de variables sobre la serie temporal:
# - lags: ventas de días pasados concretos (1, 2, 3 días atrás y múltiplos semanales hasta 4 semanas).
# - rolling_windows: ventanas móviles (media, desviación, mín, máx) para capturar tendencia y volatilidad reciente.
# - fourier_order / fourier_period_days: pares seno/coseno para modelar estacionalidad anual suave (365,25 días).
FEATURE_CONFIG = {
    "lags": [1, 2, 3, 7, 14, 21, 28],
    "rolling_windows": [3, 7, 14, 28],
    "fourier_order": 3,
    "fourier_period_days": 365.25,
}

# Test = último 20 % de la serie. Validación = el año inmediatamente anterior al test.
# Año completo para que la selección no dependa de una sola estación.
# La partición es estrictamente cronológica para evitar fuga de datos en un futuro.
SPLIT_CONFIG = {
    "test_ratio": 0.20,
    "validation_days": 365,
    "test_blocks": 4,  # Divide el conjunto de test en 4 bloques temporales para verificar estabilidad del error.
}

# Parámetros de los modelos de predicción:
MODEL_CONFIG = {
    "random_forest": {
        "n_estimators": 120,       # Número de árboles del bosque
        "max_depth": 12,           # Profundidad máxima (controla sobreajuste)
        "min_samples_split": 4,    # Mínimo de muestras para dividir un nodo
        "min_samples_leaf": 2,     # Mínimo de muestras en cada hoja final
        "random_state": 42,        # Semilla fija para reproducibilidad
        "n_jobs": -1,              # Usa todos los núcleos de CPU disponibles
    },
    "xgboost": {
        "n_estimators": 140,       # Número de árboles secuenciales (boosting)
        "max_depth": 5,            # Árboles poco profundos, típicos en gradient boosting
        "learning_rate": 0.04,     # Tasa de aprendizaje conservadora
        "subsample": 0.85,         # Fracción de filas usadas en cada árbol (regularización)
        "colsample_bytree": 0.85,  # Fracción de variables usadas en cada árbol
        "random_state": 42,
        "verbosity": 0,
       	# Pérdida Tweedie solo si la serie de entrenamiento tiene muchos ceros (>= 10 % de días sin ventas).
        # Es adecuada para demanda intermitente/asimétrica positiva.
        "tweedie_min_zero_share": 0.10,
        "tweedie_variance_power": 1.3,
    },
    "bilstm": {
        "sequence_length": 14,          # Ventana temporal de entrada: 14 días consecutivos
        "hidden_dim": 64,               # Neuronas ocultas por dirección en la LSTM bidireccional
        "num_layers": 2,                # Capas LSTM apiladas
        "dropout": 0.20,                # Apagado aleatorio de neuronas para evitar sobreajuste
        "learning_rate": 0.003,         # Tasa de aprendizaje del optimizador Adam
        "weight_decay": 1e-5,           # Regularización L2 sobre los pesos
        "batch_size": 32,               # Tamaño de lote en cada paso de gradiente
        "max_epochs": 60,               # Máximo de épocas de entrenamiento
        "early_stopping_patience": 8,   # Detiene el entrenamiento si validación no mejora en 8 épocas
        "seeds": [0, 1, 2],             # Se entrena 3 veces con distintas semillas y se promedia para estabilizar
    },
    "blending_grid_step": 0.1,  	# Paso de búsqueda (0.0, 0.1, ..., 1.0) para los pesos del ensamble
}

# Parámetros del simulador de inventario (regla de reposición de stock):
INVENTORY_CONFIG = {
    "service_level": 0.95,                        	# Nivel de servicio objetivo (95 % sin rotura en plazo de entrega)
    "sensitivity_service_levels": [0.90, 0.95, 0.98],   # Niveles evaluados en el análisis de sensibilidad
    # Días de demanda que se añaden al ROP para fijar el nivel máximo (stock de ciclo).
    "cycle_days": 5,
    "order_fixed_cost_eur": 15.0,                 	# Coste administrativo fijo por cada pedido emitido
    "n_replicas": 50,                             	# Réplicas Monte Carlo para promediar la variabilidad del plazo
    "random_seed": 2024,                          	# Semilla para que todas las políticas compartan los mismos sorteos
    "penalty_multipliers": [0.25, 0.5, 1.0, 2.0], 	# Factores para probar sensibilidad al coste de rotura
}
