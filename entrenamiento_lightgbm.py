
import pandas as pd
import joblib
import time

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# Carga de datos
train = pd.read_csv("olist_train_final.csv")
val = pd.read_csv("olist_validation_final.csv")

X_train = train.drop(columns=["order_id", "retraso"])
y_train = train["retraso"]

X_val = val.drop(columns=["order_id", "retraso"])
y_val = val["retraso"]

# Configuracion inicial de LightGBM
modelo = LGBMClassifier(
    objective="binary",
    n_estimators=100,
    learning_rate=0.10,
    max_depth=5,
    num_leaves=31,
    class_weight=None,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

# Entrenamiento
inicio = time.perf_counter()

modelo.fit(X_train, y_train)

tiempo = time.perf_counter() - inicio

# Predicciones sobre validacion
probabilidades = modelo.predict_proba(X_val)[:, 1]
predicciones = (probabilidades >= 0.50).astype(int)

# Evaluacion
metricas = {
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
    )
}

tn, fp, fn, tp = confusion_matrix(
    y_val, predicciones
).ravel()

# Resultados
print("=" * 60)
print("OLIST - LIGHTGBM INICIAL")
print("=" * 60)

print("Modelo: LightGBM")
print("Predictores:", X_train.shape[1])
print("Registros entrenamiento:", len(X_train))
print("Registros validacion:", len(X_val))
print("Numero de arboles:", modelo.n_estimators)
print("Learning rate:", modelo.learning_rate)
print("Profundidad maxima:", modelo.max_depth)
print("Numero maximo de hojas:", modelo.num_leaves)
print("Umbral: 0.50")
print(f"Tiempo entrenamiento: {tiempo:.4f} segundos")

print("\nMETRICAS DE VALIDACION")

for nombre, valor in metricas.items():
    print(f"{nombre}: {valor:.4f}")

print("\nMATRIZ DE CONFUSION")
print("Verdaderos negativos:", tn)
print("Falsos positivos:", fp)
print("Falsos negativos:", fn)
print("Verdaderos positivos:", tp)

# Guardado del modelo
joblib.dump(modelo, "modelo_lightgbm_inicial.joblib")

print("\nModelo guardado correctamente")