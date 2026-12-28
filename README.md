# Reservas IBNR — Automotores Casco (SSN)

Código de la tesina *Análisis comparativo de métodos tradicionales en la proyección
de reservas de siniestros no reportados y modelos de Inteligencia Artificial*.

Compara ocho estimadores de reserva IBNR sobre un triángulo de run-off del ramo
Automotores–Casco, ajustando cada uno **dos veces**: sobre el triángulo nominal y
sobre el triángulo deflactado a moneda constante, con la reserva proyectada
re-inflada a los años calendario en que se va a pagar.

```
python main.py
```

Escribe las tablas en `resultados/` y las figuras en `figures/`.

## De dónde salen los datos

El Anuario Estadístico de la SSN (`ssn_2025_siniestro_casco.xlsx`, Anexo II)
publica exposición, siniestros y frecuencia por hecho generador y por año, pero
**no publica montos ni desarrollo por año de ocurrencia**, y los datos
individuales de siniestros son confidenciales. Un triángulo de run-off no se
puede leer de la fuente oficial: hay que simularlo a partir de ella. Lo que sí
queda auditable es el límite entre lo que viene del dato y lo que es supuesto.

| Componente | Origen |
|---|---|
| Vehículos expuestos a casco | Cuadro 1, `TOTAL − categoría A` (A es RC sin cobertura de casco) |
| Siniestros y frecuencia | Cuadros 2 y 4 |
| Mix por hecho generador | Cuadro 2, año por año |
| Tendencia de severidad | Serie de IPC (`src/data/inflation.py`) |
| Severidad base, dispersión, patrón de pago | **Supuestos** |

Los años 2015–2024 salen del Anuario; los anteriores se retro-extrapolan y quedan
marcados como tales en `calibration_provenance()`.
`ssn_anuario.verify_consistency()` cruza los tres cuadros entre sí: el cociente
`Cuadro 2 / Cuadro 4` reproduce la exposición derivada del Cuadro 1 con un desvío
menor al 0,02%.

La serie de IPC tiene la fuente anotada por año. INDEC estuvo intervenido entre
2007 y 2015, así que ese tramo empalma índices provinciales y alternativos;
los valores de 2007–2016 están marcados como de trabajo y hay que validarlos
contra una fuente citable antes de publicar.
Para usar otra serie, apuntá `IBNR_CPI_CSV` a un CSV con columnas
`anio,variacion_pct`.

## Modelos

| Sección de la tesis | Modelo | Módulo |
|---|---|---|
| 2.1 | Chain Ladder | `traditional/chainladder_model.py` |
| 2.2 | Bornhuetter-Ferguson | `traditional/bf_model.py` |
| 2.3 | Mack Chain Ladder, con MSEP | `traditional/mack_model.py` |
| 2.4 | Bayesian Chain Ladder | `traditional/bayesian_chainladder.py` |
| 3.2 | MLP | `ai/pytorch_mlp.py` |
| 3.3 | GRU / DeepTriangle | `ai/gru_triangle.py` |
| 4.1 | CANN sobre GLM Poisson sobredisperso | `ai/cann.py` |
| 4.2 | Híbrido de credibilidad | `ai/hybrid_models.py` |

## Robustez: múltiples realizaciones

`main.py` evalúa una sola realización del generador (semilla 42). `simulaciones.py`
repite el ejercicio con una cartera simulada distinta por semilla y reporta, por
modelo y unidad de cuenta, el error medio sobre la reserva total, sus percentiles
5 y 95, WMAPE, MAE, RMSE y el porcentaje de realizaciones en que cada modelo
queda primero.

```
python simulaciones.py --seeds 30 --jobs 4                      # Tabla 6.3
python simulaciones.py --seeds 15 --jobs 4 --gen-future 60      # Tabla 6.4
python simulaciones.py --seeds 15 --jobs 4 --gen-future 25      # Tabla 6.4
```

`--gen-future X` hace que el generador use una inflación futura de X % anual
mientras el modelo sigue suponiendo `DEFAULT_FUTURE_INFLATION_PCT` (40 %). Sin
esa opción ambas coinciden, lo que equivale a que el actuario acierte la
inflación futura exacta. `--sin-redes` corre solo CL, BF y Bayesian CL, sin
PyTorch. Salidas: `resultados/simulaciones_resumen*.csv` y
`resultados/simulaciones_detalle*.csv`.


## Estructura

```
main.py                     corrida completa: nominal, moneda constante, sensibilidades
simulaciones.py             múltiples realizaciones y escenarios de inflación futura
src/data/
  ssn_anuario.py            lectura y verificación cruzada de los Cuadros SSN
  inflation.py              serie de IPC, deflactado y re-inflado
  sample_policies.py        generador calibrado a la SSN + ground truth
  transformer.py            triángulo de run-off con corte a fecha de valuación
  features.py               parametrización en log-factor de desarrollo
src/traditional/            Chain Ladder, BF, Mack, Bayesian CL
src/ai/                     MLP, GRU, CANN, híbrido
src/evaluation/
  real_terms.py             ajuste en moneda constante y vuelta a nominal
  sensitivity.py            barridos del ancla y de la inflación futura
  export.py                 tablas numeradas para el documento
src/visualization/          figuras
``
