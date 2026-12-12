# Previsión de demanda farmacéutica y simulación de reposición de stock

Trabajo de Fin de Máster. Máster en Aplicaciones de la Inteligencia Artificial en la Sanidad (CEMP).
Autor: Andreas Del Villar.

El proyecto compara modelos de previsión de la demanda diaria de 4 grupos ATC y mide si esa
previsión mejora una política de reposición por punto de pedido (ROP) frente a una política
estática y frente a una media móvil.

## 1. Datos y supuestos

- **Fuente:** "Pharma Sales Data" (Milan Zdravković, Kaggle, CC BY-NC 4.0). Son ventas del punto
  de venta de **una farmacia**, agregadas por día y por grupo ATC. No son datos hospitalarios.
- `data/salesdaily.csv`: 2.106 días continuos (2014-01-02 a 2019-10-08), sin huecos ni valores
  negativos. Hay cantidades fraccionarias (por ejemplo, 59,6 % de los días en N02BE), que vienen así en el origen.
  Los demás CSV (horario, semanal y mensual) no se usan.
- **Ventas ≠ demanda.** Cuando la farmacia no tenía stock, la venta registrada es menor que la
  demanda real. El modelo aprende la demanda servida.
- **Parámetros de la simulación supuestos por el autor** (`src/config.py`): plazo de entrega,
  su desviación, coste unitario, tasa de almacenamiento, penalización por unidad no servida
  (18-50 €) y coste por pedido (15 €). No proceden de una fuente. Por eso la sección 4 incluye
  un análisis de sensibilidad y una métrica que no depende de costes.

Grupos evaluados: N02BE (paracetamol), M01AE (ibuprofeno y otros propiónicos), R03
(antiasmáticos; 23 % de días sin venta) y N05B (ansiolíticos).

## 2. Protocolo

| Partición     | Fechas                  | Días  |
| ------------- | ----------------------- | ----- |
| Entrenamiento | 2014-01-30 a 2017-08-18 | 1.297 |
| Validación    | 2017-08-19 a 2018-08-18 | 365   |
| Test          | 2018-08-19 a 2019-10-08 | 416   |

Los primeros 28 días se descartan porque no tienen historia suficiente para calcular los retardos.

1. Cada modelo se ajusta en entrenamiento y predice validación. Con el MAE de validación se
   elige el modelo, los pesos del blending y la época de parada de la LSTM.
2. Se reajusta en entrenamiento + validación con esa configuración.
3. Se evalúa **una sola vez** en test. Todos los modelos se puntúan sobre los mismos 416 días.

**Variables** (44): retardos 1, 2, 3, 7, 14, 21 y 28; media, desviación, mínimo y máximo móviles
de 3, 7, 14 y 28 días; calendario; términos de Fourier anuales; y retardo 1 de los otros 7 ATC.
Todas usan solo información hasta el día t-1. Los tests lo comprueban: alterar y_t no cambia
la fila del día t.

**Modelos**

- Referencias simples: media histórica (la previsión implícita de un Min-Max estático), naive
  (y_{t-1}), naive estacional (y_{t-7}) y media móvil de 7 días.
- Random Forest; XGBoost, con pérdida Tweedie si al menos el 10 % de los días de entrenamiento no tienen venta (solo R03 a 1 día).
- BiLSTM con ventanas de 14 días, parada temprana en validación y media de 3 semillas.
- Blending: combinación convexa de RF, XGBoost y BiLSTM con pesos elegidos en validación
  (rejilla de 0,1). No es stacking.

**Horizontes.** Se evalúan dos horizontes:

- h = 1: demanda del día siguiente.
- h = L: demanda acumulada durante el plazo de entrega (L = 2, 2, 3 y 4 días). Es la que
  necesita el punto de pedido, y para ella se entrena un modelo específico.

**Métricas:** MAE, RMSE, WAPE, R² y MASE (MAE / MAE del naive en entrenamiento, para comparar
series de distinta escala). La versión anterior incluía un "MAPE" con denominador max(y, 1),
que no es un MAPE, y sMAPE. Ambas se han eliminado.

## 3. Resultados de previsión (test)

MAE en test a 1 día (unidades/día). En negrita, el modelo elegido en validación.

| Modelo             | N02BE     | M01AE     | R03       | N05B      |
| ------------------ | ---------:| ---------:| ---------:| ---------:|
| Media histórica    | 12,390    | 1,743     | 5,865     | 3,379     |
| Naive              | 12,255    | 2,194     | 7,958     | 4,323     |
| Naive estacional 7 | 12,261    | 2,174     | 8,039     | 4,458     |
| Media móvil 7      | 9,829     | 1,651     | 6,101     | 3,511     |
| Random Forest      | 9,404     | 1,670     | 5,812     | 3,290     |
| XGBoost            | 9,209     | 1,676     | 5,941     | 3,232     |
| BiLSTM             | 9,149     | **1,643** | 5,666     | 3,196     |
| Blending           | **9,148** | 1,643     | **5,731** | **3,195** |

| ATC   | Mejora del elegido frente a la mejor referencia simple | Bloques de test (4 × 104 días) en que gana | R² del elegido | MASE del elegido |
| ----- | ------------------------------------------------------ | ------------------------------------------ | --------------:| ----------------:|
| N02BE | −6,9 % frente a la media móvil 7                       | 4/4                                        | 0,43           | 0,75             |
| M01AE | −0,5 % frente a la media móvil 7                       | 3/4                                        | 0,12           | 0,73             |
| R03   | −2,3 % frente a la media histórica                     | 3/4                                        | −0,08          | 1,12             |
| N05B  | −5,4 % frente a la media histórica                     | 4/4                                        | 0,07           | 0,60             |

Lectura:

- El ML mejora de forma estable a las referencias simples en **N02BE** y **N05B**.
- En **M01AE** la diferencia con la media móvil (0,5 %) no es relevante.
- En **R03** ningún modelo explica la varianza diaria (R² ≤ 0 en todos). Además, el test es más
  difícil que el entrenamiento (MASE > 1 incluso para el mejor modelo).
- Las diferencias entre RF, XGBoost, BiLSTM y Blending son pequeñas (≤ 3 %, salvo en R03 que llegan al 5 %). No se ha hecho
  un contraste estadístico formal, así que no se debe afirmar que uno sea superior a otro.
- La BiLSTM sobreajusta en pocas épocas: la parada temprana elige entre la 1 y la 4. La versión
  anterior entrenaba 45 épocas fijas, y por eso quedaba la última (MAE 10,88 en N02BE).

A horizonte L (demanda en el plazo de entrega), el Blending mejora a la mejor referencia en
N02BE (−9,4 %), R03 (−3,3 %) y N05B (−2,0 % frente a la media histórica). En M01AE la media
móvil es mejor en test (2,544 frente a 2,613).

Figura: `results/figures/model_benchmark.png`.

## 4. Simulación de inventario

Las tres políticas usan la misma regla y la misma información. Solo cambia la previsión F de la
demanda en el plazo de entrega:

| Política       | F                                                                        |
| -------------- | ------------------------------------------------------------------------ |
| `estatica`     | L × media histórica (Min-Max clásico)                                    |
| `dinamica_ma7` | L × media móvil de 7 días                                                |
| `dinamica_ml`  | modelo de ML a horizonte L elegido en validación (Blending en los 4 ATC) |

Al cierre de cada día: ROP = F + SS. Si la posición de inventario (stock + pedidos pendientes)
es ≤ ROP, se pide hasta ROP + 5 · F/L. La demanda no servida se pierde.

- El stock de seguridad SS es el cuantil del nivel de servicio del error de F en validación
  (cuantil empírico, sin suponer normalidad).
- El plazo real se sortea de una normal(L, σ_L) redondeada. Se usan los mismos sorteos para las
  tres políticas (números aleatorios comunes) y se hacen 50 réplicas.
- Se simulan los 416 días de test con niveles de servicio 0,90, 0,95 y 0,98.

**Métrica principal: cobertura del ROP.** Es el % de días de test en que el ROP cubre la demanda
real de los L días siguientes. Usa los 412-414 días de decisión, según L. El fill rate y los costes, en
cambio, dependen de entre 1 y 20 días con rotura, y varían mucho con un solo episodio.

Resultados con nivel de servicio objetivo 0,95:

| ATC   | Política      | Cobertura ROP | ROP medio | Fill rate | Días con rotura | Ahorro frente a estática [p2,5; p97,5] |
| ----- | ------------- | -------------:| ---------:| ---------:| ---------------:| -------------------------------------- |
| N02BE | estática      | 88,9 %        | 96,8      | 99,16 %   | 6,1             | -                                      |
|       | media móvil 7 | 93,0 %        | 91,3      | 99,86 %   | 1,1             | 1.808 € [1.354; 2.638]                 |
|       | ML            | 92,3 %        | 86,9      | 99,17 %   | 3,1             | 73 € [−123; 889]                       |
| M01AE | estática      | 91,3 %        | 12,9      | 98,78 %   | 5,5             | -                                      |
|       | media móvil 7 | 95,7 %        | 13,6      | 99,70 %   | 2,9             | 270 € [35; 391]                        |
|       | ML            | 93,7 %        | 13,0      | 98,83 %   | 7,5             | 45 € [−143; 199]                       |
| R03   | estática      | 85,0 %        | 41,9      | 96,31 %   | 15,5            | -                                      |
|       | media móvil 7 | 90,8 %        | 45,7      | 97,51 %   | 8,2             | 2.533 € [−469; 4.820]                  |
|       | ML            | 82,3 %        | 37,3      | 93,91 %   | 22,7            | −3.718 € [−6.320; −1.094]              |
| N05B  | estática      | 96,4 %        | 51,5      | 99,61 %   | 2,1             | -                                      |
|       | media móvil 7 | 96,1 %        | 53,3      | 99,37 %   | 4,7             | −370 € [−1.335; 498]                   |
|       | ML            | 96,6 %        | 53,7      | 99,68 %   | 2,5             | 95 € [−286; 840]                       |

Lectura:

- **Cobertura frente a ROP medio** (figura `results/figures/inventory_simulation.png`, con los
  tres niveles de servicio):
  - En N02BE la política ML da la mejor curva: más cobertura con menos ROP. La media móvil va
    segunda y la estática claramente por detrás.
  - En M01AE, ML y media móvil son equivalentes, y ambas mejores que la estática.
  - En R03, con el mismo ROP medio (~44-46 uds), las tres cubren lo mismo (~90 %).
  - En N05B no hay diferencias.
- **Ninguna política alcanza en test la cobertura objetivo del 95 %**, salvo N05B y la media
  móvil en M01AE. Los errores de validación subestiman los de test. Es el caso más claro en R03
  con la política ML: su SS se queda corto, y por eso pierde frente a la estática a pesar de prever mejor.
- **Fill rate y coste a nivel de servicio fijo** favorecen a la media móvil en N02BE, M01AE y
  R03. Pero esas diferencias se deben a pocos episodios de rotura: la política ML en N02BE pierde
  105 unidades en 3 días. Las réplicas solo varían el plazo de entrega, no la demanda, así que
  los intervalos [p2,5; p97,5] no recogen esa fragilidad.
- **Costes.** El coste de almacenamiento es despreciable con estos supuestos (≤ 3,5 % del total).
  El coste total es casi 15 € × número de pedidos + penalización × unidades perdidas, así que el
  "ahorro" escala linealmente con la penalización supuesta. Ejemplos de
  `penalty_sensitivity` en `results/inventory_simulation.json`:
  - Media móvil en N02BE: 464 € con la penalización × 0,25 y 3.600 € con × 2.
  - ML en R03: −785 € con × 0,25 y −7.629 € con × 2.

**Conclusión honesta.**

- Una política dinámica mejora a la estática en N02BE y M01AE.
- Que la previsión sea de ML en vez de una media móvil de 7 días solo aporta una ventaja visible
  en N02BE.
- En R03 el problema dominante es la calibración del stock de seguridad ante un cambio de
  régimen, no la precisión del modelo.
- Las cifras en euros dependen de parámetros supuestos y no deben presentarse como ahorro real.

## 5. Cambios respecto a la versión anterior

Correcciones con efecto en los resultados:

- **Simulación con fuga de información:**
  - La política "IA" de la API usaba como previsión la media móvil de la demanda real *incluyendo el propio día*.
  - La política estática se calculaba con la media y la desviación de *toda* la serie de test.
  - Ahora todas las políticas usan solo datos anteriores a cada decisión y calibran con validación.
- **Políticas asimétricas:** cada una tenía una fórmula de stock de seguridad y un nivel de
  pedido distintos. Ahora solo cambia la previsión.
- **Comparación sobre días distintos:** BiLSTM y Ensemble se evaluaban sobre 402 días y el resto
  sobre 416. Ahora todos se evalúan sobre los mismos 416.
- **Ganador elegido en test.** Ahora se elige en validación.
- **BiLSTM desalineada:** la ventana terminaba en el día anterior al objetivo, así que la red
  no veía la observación más reciente. Además se entrenaba 45 épocas sin parada temprana.
- **Horizonte:** se usaba la previsión a 1 día como tasa para un plazo de 2-4 días. Ahora hay un
  modelo para la demanda acumulada en el plazo.
- **Aleatoriedad:** antes no había semilla ni números aleatorios comunes, y solo 5 semillas.
  Ahora hay semilla fija, números aleatorios comunes y 50 réplicas. Los resultados de `results/`
  se reproducen exactamente.

Afirmaciones retiradas del README anterior:

- "−43,01 % de roturas y 730,86 € de ahorro": era la mejor de 5 semillas, con fuga, y en 3 de
  los 4 ATC la política "IA" empeoraba.
- "0 roturas en UCI", "unidades hospitalarias críticas" y la UCI/urgencias asignadas a cada ATC:
  los datos son de una farmacia.
- "Stacking": era una media con pesos fijos (0,5 / 0,25 / 0,25) elegidos a mano.
- "R² 0,4245, máxima capacidad explicativa": en R03 todos los modelos tienen R² < 0.
- Transformación log1p: estaba implementada pero no se usaba en ningún resultado. Se ha eliminado.

API:

- `/predict/demand` devolvía media de 28 días × (1 + seno/coseno) y le adjuntaba las métricas del ensemble.
- `/telemetry/stock-status` inventaba el stock actual (último consumo × 2,5 + SS × 0,8).
- Ambos endpoints se han sustituido por los de la sección 7.
- CORS `*` con credenciales se cambia a `*` sin credenciales.

## 6. Limitaciones

- Una sola farmacia, un único corte temporal y 416 días de test. No hay validación con origen
  móvil y reentrenamiento; los 4 bloques de test son un sustituto parcial.
- Pocos días con rotura, así que fill rate y costes tienen mucha varianza no capturada por las réplicas.
- Con σ_L < 0,5 el plazo sorteado casi siempre coincide con L, y el SS no incluye la
  variabilidad del plazo.
- El horizonte L es fijo por ATC. Para otro plazo hay que reentrenar.
- No se han ajustado hiperparámetros de RF, XGBoost ni BiLSTM; se usan los de `config.py`.

## 7. Uso

Todo se ejecuta desde la carpeta del proyecto.

```bash
pip install -r requirements.txt

python -m src.train_evaluate_models      # ~1 min en CPU: benchmark h=1 y h=L, results/forecasts/, figura
python -m src.inventory_stock_twin       # simulación (lee results/forecasts/), results/inventory_simulation.json, figura
python -m unittest discover -s tests -t .   # 20 tests, ~7 s; no dependen de results/
```

## 8. Estructura

```
data/                       CSV originales
src/config.py               rutas, metadatos ATC, supuestos, hiperparámetros
src/dataset_preprocessor.py carga, variables sin fuga, partición temporal, ventanas LSTM
src/train_evaluate_models.py referencias, RF, XGBoost, BiLSTM, blending, protocolo de evaluación
src/inventory_stock_twin.py política ROP, simulación con réplicas, sensibilidad
tests/test_pipeline.py      tests (unittest)
results/                    métricas, previsiones por ATC y figuras generadas
```
