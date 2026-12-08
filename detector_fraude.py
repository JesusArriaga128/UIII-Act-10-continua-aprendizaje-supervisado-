import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

## Jesus Arriaga 0019
# Ejercicio No 5: Fraude en reclamaciones de seguros médicos

# 1. Crear carpeta de datos y rutas
base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
carpeta_datos = os.path.join(base_dir, "datos-0019")
os.makedirs(carpeta_datos, exist_ok=True)

ruta_csv_entrada = os.path.join(carpeta_datos, "fraude_seguro.csv")
ruta_csv_salida = os.path.join(carpeta_datos, "resultados_fraude_selftraining.csv")

# 2. Cargar el diccionario de datos del Ejercicio No 5
datos_fraude_seguro = {
    "Poliza_ID": [f"SEG-{i:03d}" for i in range(1, 13)],
    "Reclamos_Anuales": [1, 0, 8, 10, 1, 1, 0, 2, 9, 11, 7, 9],
    "Monto_Reclamado_USD": [300, 150, 12000, 15000, 250, 400, 100, 350, 13500, 14500, 11000, 16000],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Válido, 1=Fraude, -1=Sin etiquetar
}

df = pd.DataFrame(datos_fraude_seguro)
df.to_csv(ruta_csv_entrada, index=False, encoding="utf-8")

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({-1: "Sin Etiquetar (-1)", 0: "Válido (0)", 1: "Fraude (1)"}))

# 3. Separar características (X) y etiquetas semisupervisadas (y), y escalar
X = df[["Reclamos_Anuales", "Monto_Reclamado_USD"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 4. Definir el algoritmo base y convertirlo en semisupervisado
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# threshold=0.80 exige 80% de seguridad para auto-etiquetar las pólizas sin etiqueta
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.80,
    verbose=True
)

# 5. Entrenar combinando las 4 pólizas etiquetadas y las 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# 6. Obtener las etiquetas finales aprendidas y guardar resultados
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Válido", 1: "FRAUDE DETECTADO"})

df.to_csv(ruta_csv_salida, index=False, encoding="utf-8")

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())

print("\nTabla completa de resultados:")
print(df.to_string(index=False))

print("\nPólizas descubiertas automáticamente como fraude:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 1)])

# 7. Visualización comparativa
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Datos iniciales
sns.scatterplot(
    data=df, x="Reclamos_Anuales", y="Monto_Reclamado_USD",
    hue="Etiqueta", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=120, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris)")
axes[0].set_xlabel("Reclamos Anuales")
axes[0].set_ylabel("Monto Reclamado ($ USD)")

# Gráfica 2: Resultado tras el aprendizaje semisupervisado
sns.scatterplot(
    data=df, x="Reclamos_Anuales", y="Monto_Reclamado_USD",
    hue="Estado_Final", palette={"Válido": "dodgerblue", "FRAUDE DETECTADO": "crimson"},
    s=120, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Reclamos Anuales")
axes[1].set_ylabel("Monto Reclamado ($ USD)")

plt.tight_layout()
plt.show()

print("programa realizado por Jesus Arriaga 0019")