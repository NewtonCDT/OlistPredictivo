
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Carga de datos
train = pd.read_csv("olist_train_final.csv")
val = pd.read_csv("olist_validation_final.csv")

conjuntos = {
    "Train": train,
    "Validation": val
}

modelos = {
    "Regresion logistica": "modelo_baseline.joblib",
    "LightGBM inicial": "modelo_lightgbm_inicial.joblib",
    "XGBoost inicial": "modelo_xgboost_inicial.joblib",
    "LightGBM optimizado": "modelo_lightgbm_optimizado.joblib",
    "XGBoost optimizado": "modelo_xgboost_optimizado.joblib"
}

resultados = []

# Evaluacion de los modelos
for nombre, archivo in modelos.items():

    modelo = joblib.load(archivo)

    for conjunto, df in conjuntos.items():

        X = df.drop(columns=["order_id", "retraso"])
        y = df["retraso"]

        probabilidades = modelo.predict_proba(X)[:, 1]
        predicciones = (probabilidades >= 0.50).astype(int)

        resultados.append({
            "Modelo": nombre,
            "Conjunto": conjunto,
            "Accuracy": accuracy_score(y, predicciones),
            "Precision": precision_score(
                y, predicciones, zero_division=0
            ),
            "Recall": recall_score(
                y, predicciones, zero_division=0
            ),
            "F1": f1_score(
                y, predicciones, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y, probabilidades),
            "Average Precision": average_precision_score(
                y, probabilidades
            ),
            "Prevalencia": y.mean()
        })

tabla = pd.DataFrame(resultados)

tabla.to_csv(
    "metricas_sobreajuste.csv",
    index=False
)

# Brechas de desempeno
brechas = []

for nombre in modelos:

    datos = tabla[tabla["Modelo"] == nombre]

    t = datos[datos["Conjunto"] == "Train"].iloc[0]
    v = datos[datos["Conjunto"] == "Validation"].iloc[0]

    brechas.append({
        "Modelo": nombre,
        "AP Train": t["Average Precision"],
        "AP Validation": v["Average Precision"],
        "Brecha AP": (
            t["Average Precision"] - v["Average Precision"]
        ),
        "ROC-AUC Train": t["ROC-AUC"],
        "ROC-AUC Validation": v["ROC-AUC"],
        "Brecha ROC-AUC": (
            t["ROC-AUC"] - v["ROC-AUC"]
        ),
        "AP relativa Train": (
            t["Average Precision"] / t["Prevalencia"]
        ),
        "AP relativa Validation": (
            v["Average Precision"] / v["Prevalencia"]
        )
    })

tabla_brechas = pd.DataFrame(brechas)

tabla_brechas.to_csv(
    "resultados_sobreajuste.csv",
    index=False
)

# Comparacion grafica Train / Validation
fig, ejes = plt.subplots(2, 1, figsize=(12, 10))

x = np.arange(len(modelos))
ancho = 0.35

for eje, metrica in zip(
    ejes, ["Average Precision", "ROC-AUC"]
):

    valores_train = tabla[
        tabla["Conjunto"] == "Train"
    ][metrica].to_numpy()

    valores_val = tabla[
        tabla["Conjunto"] == "Validation"
    ][metrica].to_numpy()

    b1 = eje.bar(
        x - ancho / 2,
        valores_train,
        ancho,
        label="Entrenamiento",
        color="#21496b"
    )

    b2 = eje.bar(
        x + ancho / 2,
        valores_val,
        ancho,
        label="Validacion",
        color="#648fae"
    )

    eje.bar_label(b1, fmt="%.4f", padding=3)
    eje.bar_label(b2, fmt="%.4f", padding=3)

    eje.set_xticks(x)
    eje.set_xticklabels(
        list(modelos.keys()),
        rotation=12
    )

    eje.set_title(metrica)
    eje.set_ylim(
        0,
        min(1.10, max(
            valores_train.max(),
            valores_val.max()
        ) * 1.18)
    )
    eje.legend()
    eje.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig("control_sobreajuste.png", dpi=300)
plt.close()

# Resultados
print("=" * 100)
print("OLIST - CONTROL DE SOBREAJUSTE")
print("=" * 100)

print("\nMETRICAS TRAIN / VALIDATION")

print(tabla.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nBRECHAS DE DESEMPENO")

print(tabla_brechas.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nPREVALENCIA POR CONJUNTO")
print(f"Train: {train['retraso'].mean():.4%}")
print(f"Validation: {val['retraso'].mean():.4%}")

print("\nARCHIVOS GENERADOS")
print("metricas_sobreajuste.csv")
print("resultados_sobreajuste.csv")
print("control_sobreajuste.png")

print("\nEVALUACION COMPLETADA")
