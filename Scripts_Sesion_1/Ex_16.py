import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# APLICAR MATRIZ A UNA CUADRÍCULA 2D
# =========================================================

def aplicar_a_grid(M, lim=2, n=11):
    """
    Crea una cuadrícula 2D y la transforma con la matriz M.
    """
    xs = np.linspace(-lim, lim, n)
    ys = np.linspace(-lim, lim, n)

    grid_x, grid_y = np.meshgrid(xs, ys)

    grid_orig = np.stack(
        [grid_x.ravel(), grid_y.ravel()]
    )

    grid_trans = M @ grid_orig

    return grid_orig, grid_trans, n


# =========================================================
# FUNCIÓN PARA PINTAR LA CUADRÍCULA
# =========================================================

def pintar(ax, grid, n, titulo, color):
    pts = grid.reshape(2, n, n)

    for i in range(n):
        ax.plot(
            pts[0, i, :],
            pts[1, i, :],
            color=color,
            alpha=0.5,
            linewidth=0.7
        )

        ax.plot(
            pts[0, :, i],
            pts[1, :, i],
            color=color,
            alpha=0.5,
            linewidth=0.7
        )

    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect("equal")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)

    ax.set_title(titulo)


# =========================================================
# MATRICES DE TRANSFORMACIÓN
# =========================================================

matrices = {
    "Escalado x2": np.array([
        [2, 0],
        [0, 2]
    ]),

    "Estirado en X": np.array([
        [2, 0],
        [0, 1]
    ]),

    "Rotación 45°": np.array([
        [np.cos(np.pi / 4), -np.sin(np.pi / 4)],
        [np.sin(np.pi / 4),  np.cos(np.pi / 4)]
    ]),

    "Cizalla (shear)": np.array([
        [1, 1],
        [0, 1]
    ])
}

# =========================================================
# VISUALIZACIÓN
# =========================================================

fig, axes = plt.subplots(
    1,
    len(matrices),
    figsize=(4 * len(matrices), 4)
)

for ax, (nombre, M) in zip(axes, matrices.items()):
    orig, trans, n = aplicar_a_grid(M)

    pintar(
        ax,
        orig,
        n,
        f"{nombre}\nOriginal en gris",
        color="gray"
    )

    pintar(
        ax,
        trans,
        n,
        f"{nombre}\nOriginal en gris, transformada en azul",
        color="tab:blue"
    )

plt.tight_layout()
plt.show()