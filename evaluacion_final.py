
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

# Carga del conjunto de prueba
test = pd.read_csv("olist_test_final.csv")

X_test = test.drop(columns=["order_id", "retraso"])
y_test = test["retraso"]

# Umbrales seleccionados previamente en validacion
tabla_umbrales = pd.read_csv("resultados_umbrales.csv")

umbrales = dict(zip(
    tabla_umbrales["Modelo"],
    tabla_umbrales["Umbral"]
))

modelos = {
    "Regresion logistica": "modelo_baseline.joblib",
    "LightGBM inicial": "modelo_lightgbm_inicial.joblib",
    "XGBoost inicial": "modelo_xgboost_inicial.joblib",
    "LightGBM optimizado": "modelo_lightgbm_optimizado.joblib",
    "XGBoost optimizado": "modelo_xgboost_optimizado.joblib"
}

resultados = []
curvas = {}
matrices = {}

# Evaluacion final
for nombre, archivo in modelos.items():

    modelo = joblib.load(archivo)

    probabilidades = modelo.predict_proba(
        X_test
    )[:, 1]

    umbral = umbrales.get(nombre, 0.50)

    predicciones = (
        probabilidades >= umbral
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predicciones
    ).ravel()

    resultados.append({
        "Modelo": nombre,
        "Umbral": umbral,
        "Accuracy": accuracy_score(y_test, predicciones),
        "Precision": precision_score(
            y_test, predicciones, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predicciones, zero_division=0
        ),
        "F1": f1_score(
            y_test, predicciones, zero_division=0
        ),
        "F2": fbeta_score(
            y_test, predicciones,
            beta=2, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilidades
        ),
        "Average Precision": average_precision_score(
            y_test, probabilidades
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Alertas": fp + tp,
        "Tasa alertas": (fp + tp) / len(y_test)
    })

    curvas[nombre] = probabilidades
    matrices[nombre] = confusion_matrix(
        y_test, predicciones
    )

tabla = pd.DataFrame(resultados)

tabla.to_csv(
    "metricas_evaluacion_final.csv",
    index=False
)

# Comparacion Validation / Test
validacion = pd.read_csv("metricas_sobreajuste.csv")

validacion = validacion[
    validacion["Conjunto"] == "Validation"
]

comparacion = validacion[
    ["Modelo", "Average Precision", "ROC-AUC"]
].merge(
    tabla[["Modelo", "Average Precision", "ROC-AUC"]],
    on="Modelo",
    suffixes=(" Validation", " Test")
)

comparacion["Brecha AP"] = (
    comparacion["Average Precision Validation"]
    - comparacion["Average Precision Test"]
)

comparacion["Brecha ROC-AUC"] = (
    comparacion["ROC-AUC Validation"]
    - comparacion["ROC-AUC Test"]
)

comparacion.to_csv(
    "resultados_generalizacion.csv",
    index=False
)

# Curvas ROC y Precision-Recall
fig, ejes = plt.subplots(1, 2, figsize=(14, 6))

for nombre, probabilidades in curvas.items():

    fpr, tpr, _ = roc_curve(
        y_test, probabilidades
    )

    roc = roc_auc_score(
        y_test, probabilidades
    )

    precision, recall, _ = precision_recall_curve(
        y_test, probabilidades
    )

    ap = average_precision_score(
        y_test, probabilidades
    )

    ejes[0].plot(
        fpr, tpr,
        label=f"{nombre} ({roc:.4f})"
    )

    ejes[1].plot(
        recall, precision,
        label=f"{nombre} ({ap:.4f})"
    )

ejes[0].plot(
    [0, 1], [0, 1],
    "--", color="gray",
    label="Referencia aleatoria"
)

ejes[1].axhline(
    y_test.mean(),
    linestyle="--",
    color="gray",
    label="Prevalencia"
)

ejes[0].set_title("Curvas ROC - Test")
ejes[0].set_xlabel("Tasa de falsos positivos")
ejes[0].set_ylabel("Tasa de verdaderos positivos")

ejes[1].set_title("Curvas Precision-Recall - Test")
ejes[1].set_xlabel("Recall")
ejes[1].set_ylabel("Precision")

for eje in ejes:
    eje.legend(fontsize=8)
    eje.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("curvas_evaluacion_final.png", dpi=300)
plt.close()

# Matrices de confusion de los modelos candidatos
candidatos = [
    "Regresion logistica",
    "LightGBM optimizado",
    "XGBoost optimizado"
]

fig, ejes = plt.subplots(1, 3, figsize=(15, 5))

for eje, nombre in zip(ejes, candidatos):

    grafico = ConfusionMatrixDisplay(
        confusion_matrix=matrices[nombre],
        display_labels=["Sin retraso", "Con retraso"]
    )

    grafico.plot(
        ax=eje,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    eje.set_title(
        f"{nombre}\nUmbral: {umbrales[nombre]:.4f}"
    )

    eje.set_xlabel("Clase predicha")
    eje.set_ylabel("Clase real")

fig.suptitle("Matrices de confusion - Evaluacion final")
plt.tight_layout()
plt.savefig("matrices_evaluacion_final.png", dpi=300)
plt.close()

# Comparacion grafica de generalizacion
fig, ejes = plt.subplots(2, 1, figsize=(12, 10))

x = np.arange(len(comparacion))
ancho = 0.35

for eje, metrica in zip(
    ejes, ["Average Precision", "ROC-AUC"]
):

    b1 = eje.bar(
        x - ancho / 2,
        comparacion[metrica + " Validation"],
        ancho,
        label="Validacion",
        color="#21496b"
    )

    b2 = eje.bar(
        x + ancho / 2,
        comparacion[metrica + " Test"],
        ancho,
        label="Prueba",
        color="#648fae"
    )

    eje.bar_label(b1, fmt="%.4f", padding=3)
    eje.bar_label(b2, fmt="%.4f", padding=3)

    eje.set_xticks(x)
    eje.set_xticklabels(
        comparacion["Modelo"],
        rotation=12
    )

    eje.set_title(metrica)
    eje.legend()
    eje.grid(axis="y", alpha=0.2)
    eje.set_ylim(
        0,
        max(
            comparacion[metrica + " Validation"].max(),
            comparacion[metrica + " Test"].max()
        ) * 1.20
    )

plt.tight_layout()
plt.savefig("generalizacion_final.png", dpi=300)
plt.close()

# Resultados consolidados
print("=" * 100)
print("OLIST - EVALUACION FINAL SOBRE TEST")
print("=" * 100)

print("Registros:", len(test))
print("Predictores:", X_test.shape[1])
print("Retrasos reales:", int(y_test.sum()))
print(f"Prevalencia: {y_test.mean():.4%}")

print("\nMETRICAS FINALES")

columnas = [
    "Modelo", "Umbral", "Accuracy",
    "Precision", "Recall", "F1", "F2",
    "ROC-AUC", "Average Precision"
]

print(tabla[columnas].to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nGENERALIZACION VALIDATION / TEST")

print(comparacion.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nIMPACTO OPERACIONAL EN TEST")

for nombre in candidatos:

    fila = tabla[
        tabla["Modelo"] == nombre
    ].iloc[0]

    print(f"\nModelo: {nombre}")
    print(f"Umbral: {fila['Umbral']:.6f}")
    print(f"Verdaderos negativos: {fila['TN']}")
    print(f"Falsas alarmas: {fila['FP']}")
    print(f"Retrasos no detectados: {fila['FN']}")
    print(f"Retrasos detectados: {fila['TP']}")
    print(f"Total alertas: {fila['Alertas']}")
    print(f"Tasa de alertas: {fila['Tasa alertas']:.2%}")

print("\nMODELOS SELECCIONADOS PREVIAMENTE")
print("Criterio predictivo: LightGBM optimizado")
print("Criterio operacional: Regresion logistica")

print("\nARCHIVOS GENERADOS")
print("metricas_evaluacion_final.csv")
print("resultados_generalizacion.csv")
print("curvas_evaluacion_final.png")
print("matrices_evaluacion_final.png")
print("generalizacion_final.png")

print("\nEVALUACION FINAL COMPLETADA")
