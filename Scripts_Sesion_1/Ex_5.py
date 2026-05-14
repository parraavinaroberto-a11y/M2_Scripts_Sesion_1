import numpy as np
import matplotlib.pyplot as plt

# Definición de vectores
v = np.array([3, 1])
w = np.array([1, 2])

# Crear figura con 2 subgráficas
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# =========================================================
# SUMA: Regla del paralelogramo
# =========================================================
ax = axes[0]

# Vector v
ax.quiver(
    0, 0, v[0], v[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:blue",
    label=r"$\mathbf{v}$"
)

# Vector w
ax.quiver(
    0, 0, w[0], w[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:orange",
    label=r"$\mathbf{w}$"
)

# w desplazado a la punta de v
ax.quiver(
    v[0], v[1], w[0], w[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:orange",
    alpha=0.4,
    linewidth=1
)

# v desplazado a la punta de w
ax.quiver(
    w[0], w[1], v[0], v[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:blue",
    alpha=0.4,
    linewidth=1
)

# Vector suma
suma = v + w

ax.quiver(
    0, 0, suma[0], suma[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:green",
    label=r"$\mathbf{v}+\mathbf{w}$"
)

# Configuración gráfica
ax.set_xlim(-1, 5)
ax.set_ylim(-1, 5)
ax.set_aspect("equal")

ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)

ax.grid(True)
ax.set_title("Suma: Regla del Paralelogramo")
ax.legend(loc="upper left")

# =========================================================
# RESTA: v - w
# =========================================================
ax = axes[1]

# Vector v
ax.quiver(
    0, 0, v[0], v[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:blue",
    label=r"$\mathbf{v}$"
)

# Vector w
ax.quiver(
    0, 0, w[0], w[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:orange",
    label=r"$\mathbf{w}$"
)

# Vector resta
resta = v - w

ax.quiver(
    w[0], w[1], resta[0], resta[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:red",
    label=r"$\mathbf{v}-\mathbf{w}$"
)

# Configuración gráfica
ax.set_xlim(-1, 5)
ax.set_ylim(-1, 5)
ax.set_aspect("equal")

ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)

ax.grid(True)
ax.set_title("Resta: Método Tip-to-Tail")
ax.legend(loc="upper left")

# Mostrar figura
plt.tight_layout()
plt.show()