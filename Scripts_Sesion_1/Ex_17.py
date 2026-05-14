import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# MATRIZ A
# =========================================================

A_demo = np.array([
    [2.0, 1.0],
    [1.0, 3.0]
])

# Eigenvalores y eigenvectores
eigvals, eigvecs = np.linalg.eig(A_demo)

# =========================================================
# CÍRCULO UNITARIO
# =========================================================

theta = np.linspace(0, 2 * np.pi, 60)

circle = np.stack([
    np.cos(theta),
    np.sin(theta)
])

# Aplicamos A al círculo
circle_transformed = A_demo @ circle

# =========================================================
# GRÁFICAS
# =========================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# ---------------------------------------------------------
# Antes de aplicar A
# ---------------------------------------------------------

ax = axes[0]

ax.plot(
    circle[0],
    circle[1],
    color="gray",
    linewidth=1,
    label="Círculo unitario"
)

for j, color in zip(range(2), ["tab:red", "tab:green"]):
    v = eigvecs[:, j]
    ax.quiver(
        0, 0,
        v[0], v[1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color=color,
        label=f"Autovector v{j+1}"
    )

ax.set_xlim(-3, 4)
ax.set_ylim(-3, 4)
ax.set_aspect("equal")

ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)

ax.grid(True)
ax.set_title("Antes de aplicar A")
ax.legend(fontsize=9)

# ---------------------------------------------------------
# Después de aplicar A
# ---------------------------------------------------------

ax = axes[1]

ax.plot(
    circle_transformed[0],
    circle_transformed[1],
    color="gray",
    linewidth=1,
    label="A · círculo (elipse)"
)

for j, color in zip(range(2), ["tab:red", "tab:green"]):
    v = eigvecs[:, j]
    lambda_j = eigvals[j].real

    ax.quiver(
        0, 0,
        lambda_j * v[0],
        lambda_j * v[1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color=color,
        label=f"A·v{j+1} = λ{j+1}v{j+1}  (λ={lambda_j:.2f})"
    )

ax.set_xlim(-3, 4)
ax.set_ylim(-3, 4)
ax.set_aspect("equal")

ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)

ax.grid(True)
ax.set_title("Después de aplicar A")
ax.legend(fontsize=9)

plt.tight_layout()
plt.show()