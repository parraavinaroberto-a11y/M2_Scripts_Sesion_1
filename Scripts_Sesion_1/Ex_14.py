import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# PUNTO Y MATRIZ DE ESCALADO
# =========================================================

point = np.array([1.0, 2.0])

S = np.array([
    [2, 0],
    [0, 2]
])

# =========================================================
# APLICAR ESCALADO
# =========================================================

scaled_point = S @ point

print("Punto original:", point)
print("Punto escalado:", scaled_point)

# =========================================================
# VISUALIZACIÓN
# =========================================================

fig, ax = plt.subplots(figsize=(5, 5))

# Punto original
ax.quiver(
    0, 0,
    point[0], point[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="blue",
    label="Original"
)

# Punto escalado
ax.quiver(
    0, 0,
    scaled_point[0], scaled_point[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="red",
    label="Escalado x2"
)

# Configuración gráfica
ax.set_xlim(-0.5, 5)
ax.set_ylim(-0.5, 5)

ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)

ax.grid(True)

ax.set_aspect("equal")

ax.set_title("Transformación de Escalado")

ax.legend()

plt.show()