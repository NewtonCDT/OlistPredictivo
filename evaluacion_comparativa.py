
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Conjunto de validacion
val = pd.read_csv("olist_validation_final.csv")

X_val = val.drop(columns=["order_id", "retraso"])
y_val = val["retraso"]

# Modelos previamente entrenados
modelos = {
    "Regresion logistica": "modelo_baseline.joblib",
    "LightGBM": "modelo_lightgbm_inicial.joblib",
    "XGBoost": "modelo_xgboost_inicial.joblib"
}

colores = {
    "Regresion logistica": "#21496b",
    "LightGBM": "#398c75",
    "XGBoost": "#d58b32"
}

resultados = []
curvas = {}

for nombre, archivo in modelos.items():

    modelo = joblib.load(archivo)

    probabilidades = modelo.predict_proba(X_val)[:, 1]
    predicciones = (probabilidades >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predicciones
    ).ravel()

    resultados.append({
        "Modelo": nombre,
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
        "Average Precision": average_precision_score(
            y_val, probabilidades
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    curvas[nombre] = probabilidades

# Tabla comparativa
tabla = pd.DataFrame(resultados)

tabla.to_csv(
    "metricas_comparativas.csv",
    index=False
)

# Curvas ROC
plt.figure(figsize=(9, 6))

for nombre, probabilidades in curvas.items():

    fpr, tpr, _ = roc_curve(y_val, probabilidades)
    auc = roc_auc_score(y_val, probabilidades)

    plt.plot(
        fpr, tpr,
        color=colores[nombre],
        linewidth=2,
        label=f"{nombre} (AUC={auc:.4f})"
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Referencia aleatoria"
)

plt.xlabel("Tasa de falsos positivos")
plt.ylabel("Tasa de verdaderos positivos")
plt.title("Curvas ROC - Modelos iniciales")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("curvas_roc.png", dpi=300)
plt.close()

# Curvas Precision-Recall
plt.figure(figsize=(9, 6))

for nombre, probabilidades in curvas.items():

    precision, recall, _ = precision_recall_curve(
        y_val, probabilidades
    )

    ap = average_precision_score(
        y_val, probabilidades
    )

    plt.plot(
        recall, precision,
        color=colores[nombre],
        linewidth=2,
        drawstyle="steps-post",
        label=f"{nombre} (AP={ap:.4f})"
    )

plt.axhline(
    y=y_val.mean(),
    linestyle="--",
    color="gray",
    label=f"Prevalencia ({y_val.mean():.4f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Curvas Precision-Recall - Modelos iniciales")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("curvas_precision_recall.png", dpi=300)
plt.close()

# Matrices de confusion
fig, ejes = plt.subplots(1, 3, figsize=(15, 5))

for eje, (nombre, probabilidades) in zip(
    ejes, curvas.items()
):

    predicciones = (probabilidades >= 0.50).astype(int)

    matriz = confusion_matrix(y_val, predicciones)

    grafico = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=["Sin retraso", "Con retraso"]
    )

    grafico.plot(
        ax=eje,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    eje.set_title(nombre)
    eje.set_xlabel("Clase predicha")
    eje.set_ylabel("Clase real")

fig.suptitle("Matrices de confusion - Umbral 0.50")
plt.tight_layout()
plt.savefig("matrices_confusion.png", dpi=300)
plt.close()

# Comparacion de metricas principales
fig, ejes = plt.subplots(1, 2, figsize=(12, 5))

for eje, metrica in zip(
    ejes, ["ROC-AUC", "Average Precision"]
):

    barras = eje.bar(
        tabla["Modelo"],
        tabla[metrica],
        color=[colores[n] for n in tabla["Modelo"]]
    )

    eje.bar_label(barras, fmt="%.4f", padding=3)
    eje.set_title(metrica)
    eje.set_ylim(0, 1)
    eje.tick_params(axis="x", rotation=15)
    eje.grid(axis="y", alpha=0.2)

    referencia = (
        0.5 if metrica == "ROC-AUC"
        else y_val.mean()
    )

    eje.axhline(
        referencia,
        color="gray",
        linestyle="--"
    )

plt.tight_layout()
plt.savefig("comparacion_modelos.png", dpi=300)
plt.close()

# Resultados consolidados
print("=" * 100)
print("OLIST - EVALUACION COMPARATIVA")
print("=" * 100)

print(tabla.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nREFERENCIA ALEATORIA")
print(f"ROC-AUC: {0.5:.4f}")
print(f"Average Precision: {y_val.mean():.4f}")

mejor = tabla.loc[
    tabla["Average Precision"].idxmax()
]

print("\nMEJOR MODELO INICIAL SEGUN AP")
print("Modelo:", mejor["Modelo"])
print(f"Average Precision: {mejor['Average Precision']:.4f}")

print("\nARCHIVOS GENERADOS")
print("metricas_comparativas.csv")
print("curvas_roc.png")
print("curvas_precision_recall.png")
print("matrices_confusion.png")
print("comparacion_modelos.png")

print("\nEVALUACION COMPLETADA")
