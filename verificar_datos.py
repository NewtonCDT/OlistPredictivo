
import pandas as pd
import numpy as np
import sys

archivos = {
    "Entrenamiento": "olist_train_final.csv",
    "Validacion": "olist_validation_final.csv",
    "Prueba": "olist_test_final.csv"
}

conjuntos = {}

print("=" * 60)
print("OLIST - VALIDACION DEL DATASET")
print("=" * 60)
print("Python:", sys.version.split()[0])

for nombre, archivo in archivos.items():

    df = pd.read_csv(archivo)
    conjuntos[nombre] = df

    X = df.drop(columns=["order_id", "retraso"])
    y = df["retraso"]

    nulos = df.isna().sum().sum()
    duplicados = df["order_id"].duplicated().sum()
    no_finitos = (~np.isfinite(X.to_numpy())).sum()

    print(f"\nCONJUNTO: {nombre}")
    print(f"Registros: {len(df)}")
    print(f"Predictores: {X.shape[1]}")
    print(f"Valores nulos: {nulos}")
    print(f"ID duplicados: {duplicados}")
    print(f"Valores no finitos: {no_finitos}")
    print(f"Sin retraso: {(y == 0).sum()}")
    print(f"Con retraso: {(y == 1).sum()}")
    print(f"Tasa de retraso: {y.mean():.2%}")

    assert nulos == 0
    assert duplicados == 0
    assert no_finitos == 0
    assert X.shape[1] == 46
    assert set(y.unique()) == {0, 1}

train = set(conjuntos["Entrenamiento"]["order_id"])
val = set(conjuntos["Validacion"]["order_id"])
test = set(conjuntos["Prueba"]["order_id"])

print("\n" + "=" * 60)
print("INDEPENDENCIA DE LOS CONJUNTOS")
print("=" * 60)

print("Train / Validation:", len(train & val))
print("Train / Test:", len(train & test))
print("Validation / Test:", len(val & test))

assert not train & val
assert not train & test
assert not val & test

columnas = conjuntos["Entrenamiento"].columns.tolist()

assert all(
    df.columns.tolist() == columnas
    for df in conjuntos.values()
)

print("\nVALIDACION COMPLETADA SIN ERRORES")