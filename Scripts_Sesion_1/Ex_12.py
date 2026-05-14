import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# PUNTO Y ÁNGULO DE ROTACIÓN
# =========================================================

point = np.array([1.0, 0.0])

theta = np.deg2rad(45)

# =========================================================
# MATRIZ DE ROTACIÓN 2D
# =========================================================

R = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta),  np.cos(theta)]
])

# =========================================================
# APLICACIÓN AL PUNTO
# =========================================================

rotated_point = R @ point

print("Punto original:", point)
print("Punto rotado:", rotated_point)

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

# Punto rotado
ax.quiver(
    0, 0,
    rotated_point[0], rotated_point[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="red",
    label="Rotado 45°"
)

# Configuración gráfica
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(-0.5, 1.5)

ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)

ax.grid(True)

ax.set_aspect("equal")

ax.set_title("Rotación 2D")

ax.legend()

plt.show()