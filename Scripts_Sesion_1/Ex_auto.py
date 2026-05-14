import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================================================
# DATASET
# =========================================================

data = {
    "Vehículo": [
        "Auto deportivo",
        "Auto deportivo",
        "Auto deportivo",
        "Camioneta",
        "Camioneta",
        "Camioneta"
    ],
    "Velocidad máxima (km/h)": [250, 245, 248, 180, 182, 181],
    "Aceleración (0-100 km/h en segundos)": [4.0, 4.2, 4.1, 10.0, 9.8, 9.9]
}

df = pd.DataFrame(data)

print("Dataset original:")
print(df)

# =========================================================
# VARIABLES NUMÉRICAS
# =========================================================

X = df[[
    "Velocidad máxima (km/h)",
    "Aceleración (0-100 km/h en segundos)"
]]

# =========================================================
# ESTANDARIZACIÓN
# =========================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================================================
# PCA A 1 COMPONENTE
# =========================================================

pca = PCA(n_components=1)
X_pca = pca.fit_transform(X_scaled)

df["Componente Principal 1"] = X_pca

print("\nDataset con PCA:")
print(df)

print("\nVarianza explicada:")
print(pca.explained_variance_ratio_)

# =========================================================
# GRÁFICA EN 1 DIMENSIÓN
# =========================================================

plt.figure(figsize=(10, 3))

for vehiculo in df["Vehículo"].unique():
    subset = df[df["Vehículo"] == vehiculo]

    plt.scatter(
        subset["Componente Principal 1"],
        np.zeros(len(subset)),
        label=vehiculo,
        s=100
    )

plt.axhline(0, color="gray", linewidth=0.5)
plt.title("Representación de vehículos usando PCA")
plt.xlabel("Componente Principal 1")
plt.yticks([])
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()