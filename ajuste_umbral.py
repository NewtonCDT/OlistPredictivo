
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix
)

# Carga del conjunto de validacion
val = pd.read_csv("olist_validation_final.csv")

X_val = val.drop(columns=["order_id", "retraso"])
y_val = val["retraso"]

modelos = {
    "Regresion logistica": "modelo_baseline.joblib",
    "LightGBM optimizado": "modelo_lightgbm_optimizado.joblib",
    "XGBoost optimizado": "modelo_xgboost_optimizado.joblib"
}

resultados = []
umbrales_seleccionados = []
curvas = {}

# Funcion de evaluacion
def evaluar(nombre, probabilidades, umbral, escenario):

    predicciones = (
        probabilidades >= umbral
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predicciones
    ).ravel()

    return {
        "Modelo": nombre,
        "Escenario": escenario,
        "Umbral": umbral,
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
        "F2": fbeta_score(
            y_val, predicciones,
            beta=2, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y_val, probabilidades
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Alertas": fp + tp,
        "Tasa alertas": (fp + tp) / len(y_val)
    }


# Busqueda del mejor umbral
for nombre, archivo in modelos.items():

    modelo = joblib.load(archivo)

    probabilidades = modelo.predict_proba(
        X_val
    )[:, 1]

    precision, recall, umbrales = precision_recall_curve(
        y_val, probabilidades
    )

    precision = precision[:-1]
    recall = recall[:-1]

    denominador = 4 * precision + recall

    f2 = np.divide(
        5 * precision * recall,
        denominador,
        out=np.zeros_like(denominador),
        where=denominador != 0
    )

    indice = np.argmax(f2)

    mejor_umbral = float(umbrales[indice])

    resultados.append(
        evaluar(
            nombre,
            probabilidades,
            0.50,
            "Inicial"
        )
    )

    resultados.append(
        evaluar(
            nombre,
            probabilidades,
            mejor_umbral,
            "Ajustado"
        )
    )

    umbrales_seleccionados.append({
        "Modelo": nombre,
        "Umbral": mejor_umbral,
        "F2": f2[indice]
    })

    curvas[nombre] = (
        umbrales, precision, recall, f2,
        mejor_umbral
    )


# Guardado de resultados
tabla = pd.DataFrame(resultados)

tabla.to_csv(
    "resultados_ajuste_umbral.csv",
    index=False
)

pd.DataFrame(umbrales_seleccionados).to_csv(
    "resultados_umbrales.csv",
    index=False
)

# Graficos de optimizacion del umbral
fig, ejes = plt.subplots(
    3, 1,
    figsize=(10, 12)
)

for eje, (nombre, datos) in zip(
    ejes, curvas.items()
):

    umbrales, precision, recall, f2, mejor = datos

    eje.plot(
        umbrales, precision,
        label="Precision",
        color="#648fae"
    )

    eje.plot(
        umbrales, recall,
        label="Recall",
        color="#398c75"
    )

    eje.plot(
        umbrales, f2,
        label="F2 Score",
        color="#d58b32",
        linewidth=2
    )

    eje.axvline(
        mejor,
        color="#21496b",
        linestyle="--",
        label=f"Umbral seleccionado: {mejor:.4f}"
    )

    eje.set_title(nombre)
    eje.set_xlabel("Umbral de clasificacion")
    eje.set_ylabel("Metrica")
    eje.set_xlim(0, 1)
    eje.set_ylim(0, 1.05)
    eje.legend()
    eje.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("ajuste_umbral.png", dpi=300)
plt.close()

# Resultados
print("=" * 100)
print("OLIST - AJUSTE DEL UMBRAL DE CLASIFICACION")
print("=" * 100)

print("Criterio de seleccion: maximizar F2 Score")
print("Conjunto utilizado: Validacion")

print("\nCOMPARACION ANTES Y DESPUES")

columnas = [
    "Modelo", "Escenario", "Umbral",
    "Accuracy", "Precision", "Recall",
    "F1", "F2", "TN", "FP", "FN", "TP"
]

print(tabla[columnas].to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nIMPACTO OPERACIONAL")

ajustados = tabla[
    tabla["Escenario"] == "Ajustado"
]

for _, fila in ajustados.iterrows():

    print(f"\nModelo: {fila['Modelo']}")
    print(f"Umbral: {fila['Umbral']:.6f}")
    print(f"Retrasos detectados: {fila['TP']}")
    print(f"Retrasos no detectados: {fila['FN']}")
    print(f"Falsas alarmas: {fila['FP']}")
    print(f"Total alertas: {fila['Alertas']}")
    print(f"Tasa de alertas: {fila['Tasa alertas']:.2%}")
    print(f"F2 Score: {fila['F2']:.4f}")

print("\nARCHIVOS GENERADOS")
print("resultados_ajuste_umbral.csv")
print("resultados_umbrales.csv")
print("ajuste_umbral.png")

print("\nAJUSTE COMPLETADO")
