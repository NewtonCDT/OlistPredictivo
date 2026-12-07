
import pandas as pd
import matplotlib.pyplot as plt

# Historial de ensayos
archivos = {
    "LightGBM": "resultados_optuna_lightgbm.csv",
    "XGBoost": "resultados_optuna_xgboost.csv"
}

colores = {
    "LightGBM": "#21496b",
    "XGBoost": "#398c75"
}

# Grafico 1: historial de optimizacion
fig, ejes = plt.subplots(2, 1, figsize=(10, 8))

for eje, (modelo, archivo) in zip(
    ejes, archivos.items()
):

    datos = pd.read_csv(archivo)

    datos = datos[
        datos["state"] == "COMPLETE"
    ].sort_values("number")

    mejor_acumulado = datos["value"].cummax()

    eje.scatter(
        datos["number"],
        datos["value"],
        color="#94a3b8",
        alpha=0.7,
        label="Ensayos individuales"
    )

    eje.plot(
        datos["number"],
        mejor_acumulado,
        color=colores[modelo],
        linewidth=2,
        label="Mejor resultado acumulado"
    )

    mejor = datos.loc[datos["value"].idxmax()]

    eje.scatter(
        mejor["number"],
        mejor["value"],
        color="#d58b32",
        s=90,
        zorder=5,
        label=f"Mejor AP: {mejor['value']:.4f}"
    )

    eje.set_title(f"Optuna - {modelo}")
    eje.set_xlabel("Numero de ensayo")
    eje.set_ylabel("Average Precision")
    eje.legend()
    eje.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("historial_optuna.png", dpi=300)
plt.close()

# Grafico 2: comparacion antes y despues
iniciales = pd.read_csv("metricas_comparativas.csv")
optimizados = pd.read_csv("resultados_optimizacion.csv")

fig, eje = plt.subplots(figsize=(9, 6))

for i, modelo in enumerate(archivos):

    antes = iniciales.loc[
        iniciales["Modelo"] == modelo,
        "Average Precision"
    ].iloc[0]

    despues = optimizados.loc[
        optimizados["Modelo"] == modelo + " optimizado",
        "Average Precision"
    ].iloc[0]

    mejora = (despues / antes - 1) * 100

    b1 = eje.bar(
        i - 0.18,
        antes,
        width=0.36,
        color="#94a3b8",
        label="Inicial" if i == 0 else None
    )

    b2 = eje.bar(
        i + 0.18,
        despues,
        width=0.36,
        color="#21496b",
        label="Optimizado" if i == 0 else None
    )

    eje.bar_label(b1, fmt="%.4f", padding=3)
    eje.bar_label(b2, fmt="%.4f", padding=3)

    eje.text(
        i,
        max(antes, despues) + 0.015,
        f"+{mejora:.2f}%",
        ha="center",
        fontweight="bold"
    )

baseline = iniciales.loc[
    iniciales["Modelo"] == "Regresion logistica",
    "Average Precision"
].iloc[0]

eje.axhline(
    baseline,
    color="#d58b32",
    linestyle="--",
    label=f"Baseline: {baseline:.4f}"
)

eje.set_xticks([0, 1])
eje.set_xticklabels(["LightGBM", "XGBoost"])
eje.set_ylabel("Average Precision")
eje.set_title("Impacto de la optimizacion mediante Optuna")
eje.set_ylim(0, 0.16)
eje.legend()
eje.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig("comparacion_optimizacion.png", dpi=300)
plt.close()

print("=" * 60)
print("OLIST - GRAFICOS DE OPTIMIZACION")
print("=" * 60)

print("Archivos generados:")
print("historial_optuna.png")
print("comparacion_optimizacion.png")

print("\nPROCESO COMPLETADO")
