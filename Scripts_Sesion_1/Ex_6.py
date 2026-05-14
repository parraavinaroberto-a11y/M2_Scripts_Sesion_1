import numpy as np
import matplotlib.pyplot as plt

pares = [
    (np.array([3, 0]), np.array([2, 0]), "Mismos sentido"),
    (np.array([3, 0]), np.array([1, 2]), "Ángulo intermedio"),
    (np.array([3, 0]), np.array([0, 2]), "Perpendiculares"),
    (np.array([3, 0]), np.array([-2, 1]), "Sentidos opuestos"),
]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, (u, v, titulo) in zip(axes, pares):
    dot = float(np.dot(u, v))
    cos_theta = dot / (np.linalg.norm(u) * np.linalg.norm(v))
    theta_deg = np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))

    ax.quiver(0, 0, u[0], u[1],
              angles="xy", scale_units="xy", scale=1,
              color="tab:blue", label=r"$\mathbf{a}$")

    ax.quiver(0, 0, v[0], v[1],
              angles="xy", scale_units="xy", scale=1,
              color="tab:orange", label=r"$\mathbf{b}$")

    ax.set_xlim(-3, 4)
    ax.set_ylim(-2, 3)
    ax.set_aspect("equal")

    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)

    ax.grid(True)
    ax.set_title(
        fr"{titulo}" + "\n" +
        fr"$\mathbf{{a}}\cdot\mathbf{{b}}={dot:.1f}$  "
        fr"$(\theta={theta_deg:.0f}^\circ)$"
    )

    ax.legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.show()