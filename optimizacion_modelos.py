
import pandas as pd
import numpy as np
import optuna
import joblib
import time

from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Configuracion general
SEMILLA = 42
ENSAYOS = 50
PACIENCIA = 30

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Carga de datos
train = pd.read_csv("olist_train_final.csv")
val = pd.read_csv("olist_validation_final.csv")

X_train = train.drop(columns=["order_id", "retraso"])
y_train = train["retraso"]

X_val = val.drop(columns=["order_id", "retraso"])
y_val = val["retraso"]

# Relacion entre clases
peso_maximo = (y_train == 0).sum() / (y_train == 1).sum()

# Espacio de hiperparametros
def obtener_parametros(trial, algoritmo):

    profundidad = trial.suggest_int("max_depth", 2, 8)

    parametros = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 600, step=50
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.15, log=True
        ),
        "max_depth": profundidad,
        "subsample": trial.suggest_float(
            "subsample", 0.60, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.60, 1.0
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0.0001, 10.0, log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.0001, 10.0, log=True
        ),
        "scale_pos_weight": trial.suggest_float(
            "scale_pos_weight", 1.0, peso_maximo,
            log=True
        )
    }

    if algoritmo == "LightGBM":

        parametros["num_leaves"] = trial.suggest_int(
            "num_leaves",
            4,
            min(128, 2 ** profundidad)
        )

    return parametros


# Entrenamiento con Early Stopping
def entrenar_modelo(algoritmo, parametros):

    if algoritmo == "LightGBM":

        modelo = LGBMClassifier(
            **parametros,
            objective="binary",
            metric="average_precision",
            subsample_freq=1,
            random_state=SEMILLA,
            n_jobs=-1,
            verbosity=-1
        )

        modelo.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                early_stopping(
                    stopping_rounds=PACIENCIA,
                    verbose=False
                ),
                log_evaluation(0)
            ]
        )

        iteraciones = modelo.best_iteration_

    else:

        modelo = XGBClassifier(
            **parametros,
            objective="binary:logistic",
            eval_metric="aucpr",
            early_stopping_rounds=PACIENCIA,
            tree_method="hist",
            random_state=SEMILLA,
            n_jobs=-1,
            verbosity=0
        )

        modelo.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        iteraciones = modelo.best_iteration + 1

    return modelo, iteraciones


# Optimizacion automatizada
def optimizar(algoritmo):

    def objetivo(trial):

        parametros = obtener_parametros(
            trial, algoritmo
        )

        modelo, iteraciones = entrenar_modelo(
            algoritmo, parametros
        )

        probabilidades = modelo.predict_proba(
            X_val
        )[:, 1]

        ap = average_precision_score(
            y_val, probabilidades
        )

        trial.set_user_attr(
            "iteraciones_efectivas",
            int(iteraciones)
        )

        return ap

    estudio = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=SEMILLA
        )
    )

    inicio = time.perf_counter()

    estudio.optimize(
        objetivo,
        n_trials=ENSAYOS,
        show_progress_bar=True
    )

    tiempo = time.perf_counter() - inicio

    return estudio, tiempo


# Evaluacion de las mejores configuraciones
resultados = []
hiperparametros = []

print("=" * 75)
print("OLIST - OPTIMIZACION AUTOMATIZADA CON OPTUNA")
print("=" * 75)

print("Ensayos por modelo:", ENSAYOS)
print("Paciencia Early Stopping:", PACIENCIA)
print(f"Relacion entre clases: {peso_maximo:.4f}")
print("Funcion objetivo: Average Precision")

for algoritmo in ["LightGBM", "XGBoost"]:

    print(f"\nOPTIMIZANDO {algoritmo}")

    estudio, tiempo = optimizar(algoritmo)

    modelo, iteraciones = entrenar_modelo(
        algoritmo,
        estudio.best_params
    )

    probabilidades = modelo.predict_proba(X_val)[:, 1]
    predicciones = (probabilidades >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predicciones
    ).ravel()

    ap = average_precision_score(
        y_val, probabilidades
    )

    resultados.append({
        "Modelo": algoritmo + " optimizado",
        "Accuracy": accuracy_score(y_val, predicciones),
        "Precision": precision_score(
            y_val, predicciones, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predicciones, zero_division=0
        ),
        "F1": f1_score(
            y_val, predicciones, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, probabilidades),
        "Average Precision": ap,
        "Iteraciones efectivas": iteraciones,
        "Tiempo optimizacion": tiempo,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    nombre = algoritmo.lower()

    joblib.dump(
        modelo,
        f"modelo_{nombre}_optimizado.joblib"
    )

    estudio.trials_dataframe().to_csv(
        f"resultados_optuna_{nombre}.csv",
        index=False
    )

    for parametro, valor in estudio.best_params.items():

        hiperparametros.append({
            "Modelo": algoritmo,
            "Hiperparametro": parametro,
            "Valor": valor
        })

    print(f"\nMEJOR CONFIGURACION: {algoritmo}")

    for parametro, valor in estudio.best_params.items():
        print(f"{parametro}: {valor}")

    print("Mejor ensayo:", estudio.best_trial.number)
    print("Iteraciones efectivas:", iteraciones)
    print(f"Average Precision: {ap:.4f}")
    print(f"Tiempo optimizacion: {tiempo:.2f} segundos")


# Guardado de resultados
tabla = pd.DataFrame(resultados)

tabla.to_csv(
    "resultados_optimizacion.csv",
    index=False
)

pd.DataFrame(hiperparametros).to_csv(
    "resultados_hiperparametros.csv",
    index=False
)

# Comparacion antes y despues
iniciales = pd.read_csv("metricas_comparativas.csv")

print("\n" + "=" * 75)
print("COMPARACION ANTES Y DESPUES")
print("=" * 75)

for algoritmo in ["LightGBM", "XGBoost"]:

    ap_inicial = iniciales.loc[
        iniciales["Modelo"] == algoritmo,
        "Average Precision"
    ].iloc[0]

    ap_final = tabla.loc[
        tabla["Modelo"] == algoritmo + " optimizado",
        "Average Precision"
    ].iloc[0]

    mejora = (ap_final / ap_inicial - 1) * 100

    print(f"\n{algoritmo}")
    print(f"AP inicial: {ap_inicial:.4f}")
    print(f"AP optimizada: {ap_final:.4f}")
    print(f"Variacion relativa: {mejora:.2f}%")

print("\nRESULTADOS CONSOLIDADOS")

print(tabla.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nOPTIMIZACION COMPLETADA")
