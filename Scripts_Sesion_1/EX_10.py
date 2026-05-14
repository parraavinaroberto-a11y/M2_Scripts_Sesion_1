import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# MATRICES BASE
# =========================================================

d = np.array([
    [5, 10],
    [15, 20]
])

e = np.array([
    [1, 0],
    [0, 1]
])

# =========================================================
# INVERSA
# =========================================================

d_inv = np.linalg.inv(d)

# =========================================================
# OPERACIONES
# =========================================================

operaciones = [
    ("d", d),
    ("e", e),
    ("d + e", d + e),
    ("d - e", d - e),
    ("d @ e", d @ e),
    ("d⁻¹", d_inv)
]

# =========================================================
# CREAR FIGURA
# =========================================================

fig, axes = plt.subplots(
    1,
    len(operaciones),
    figsize=(2.5 * len(operaciones), 3)
)

# =========================================================
# ESCALA GLOBAL DE COLORES
# =========================================================

vmax = max(np.abs(M).max() for _, M in operaciones)

# =========================================================
# GRAFICAR MATRICES
# =========================================================

for ax, (titulo, M) in zip(axes, operaciones):

    img = ax.imshow(
        M,
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax
    )

    # Mostrar valores dentro de la matriz
    for (i, j), valor in np.ndenumerate(M):

        ax.text(
            j,
            i,
            f"{valor:.2g}",
            ha="center",
            va="center",
            fontsize=11,
            color="black"
        )

    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_title(titulo)

# =========================================================
# TÍTULO GENERAL
# =========================================================

fig.suptitle(
    "Operaciones con Matrices - Mapas de Color",
    fontsize=14,
    y=1.05
)

# =========================================================
# BARRA DE COLOR
# =========================================================

cbar = fig.colorbar(
    img,
    ax=axes,
    shrink=0.7
)

cbar.set_label("Magnitud")

# =========================================================
# AJUSTES FINALES
# =========================================================

plt.tight_layout()

plt.show()