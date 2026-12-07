
# OlistPredictivo

Predicción de retrasos en entregas logísticas mediante modelos de clasificación y optimización de hiperparámetros.

## Contexto académico

- Institución: INACAP.
- Evaluación: Sumativa, Módulo 2, Unidad 2.
- Unidad: Modelos de Ensamble y Tuning Bayesiano.
- Autor: Felipe Herrera Salazar.
- Año: 2026.

## Objetivo

Desarrollar, optimizar y evaluar modelos predictivos para anticipar retrasos en entregas logísticas, considerando su desempeño estadístico y sus implicaciones operacionales.

## Dataset

Se utilizan los datos procesados durante la Unidad 1 del proyecto OlistAnalytics.

| Conjunto | Registros | Retrasos |
|---|---:|---:|
| Entrenamiento | 64429 | 4387 |
| Validación | 12541 | 537 |
| Prueba | 14471 | 620 |
| Total | 91441 | 5544 |

Se utilizan 46 variables predictoras y una variable objetivo binaria denominada `retraso`.

## Metodología

1. Validación de los conjuntos de datos.
2. Entrenamiento de regresión logística como baseline.
3. Entrenamiento de LightGBM y XGBoost.
4. Evaluación comparativa de modelos.
5. Optimización mediante Optuna.
6. Control de sobreajuste y Early Stopping.
7. Ajuste del umbral mediante F2 Score.
8. Evaluación final sobre el conjunto de prueba.

## Resultados

| Modelo | AP Validación | AP Test |
|---|---:|---:|
| Regresión logística | 0.1077 | 0.0818 |
| LightGBM inicial | 0.0906 | 0.1108 |
| XGBoost inicial | 0.0927 | 0.0995 |
| LightGBM optimizado | 0.1183 | 0.0570 |
| XGBoost optimizado | 0.1173 | 0.0676 |

La optimización mejoró el desempeño sobre validación, pero estas mejoras no se mantuvieron sobre el conjunto independiente de prueba.

El ajuste del umbral permitió incrementar la detección de retrasos, aunque también aumentó la cantidad de falsas alarmas.

### Capacidad de generalización

![Evaluación de generalización](generalizacion_final.png)

## Estructura del proyecto

| Archivo | Función |
|---|---|
| verificar_datos.py | Validación del dataset |
| entrenamiento_baseline.py | Regresión logística |
| entrenamiento_lightgbm.py | LightGBM inicial |
| entrenamiento_xgboost.py | XGBoost inicial |
| evaluacion_comparativa.py | Comparación inicial |
| optimizacion_modelos.py | Optimización mediante Optuna |
| control_sobreajuste.py | Comparación Train/Validation |
| ajuste_umbral.py | Ajuste del umbral |
| graficos_optimizacion.py | Visualización de Optuna |
| evaluacion_final.py | Evaluación sobre test |
| OlistPredictivo.ipynb | Notebook documentado |
| requirements.txt | Dependencias |

El proyecto incluye tablas de resultados y gráficos generados durante las diferentes etapas del desarrollo.

## Instalación

Entorno utilizado: Python 3.14.10.

Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

## Reproducibilidad

Los siguientes archivos deben estar disponibles en la raíz del proyecto:

- olist_train_final.csv
- olist_validation_final.csv
- olist_test_final.csv

Los datasets y modelos serializados no se incluyen en el repositorio Git.

Proyecto de origen:

https://github.com/NewtonCDT/OlistAnalytics

Iniciar JupyterLab:

```bash
python -m jupyterlab
```

Abrir `OlistPredictivo.ipynb`.

Si los modelos optimizados no se encuentran disponibles, establecer `REENTRENAR_OPTUNA = True`.

Ejecutar las celdas en orden.

## Limitaciones

- Desbalance de clases.
- Pérdida de desempeño sobre datos independientes.
- Elevada cantidad de falsas alarmas.
- Ausencia de costos operacionales reales.

Los modelos tienen carácter experimental y no se recomienda su implementación directa en producción sin validaciones adicionales.

## Desarrollo

Felipe Herrera S | Newton Labs | 2026

Proyecto académico desarrollado en el marco del Diplomado
en Inteligencia Artificial Aplicada a Entornos Industriales
y Logísticos Inteligentes.

Durante el desarrollo utilicé herramientas de 
inteligencia artificial como apoyo en correccion,
 mejora del código y análisis de errores.

Los scripts fueron ejecutados localmente 
y sus resultados fueron verificados.
