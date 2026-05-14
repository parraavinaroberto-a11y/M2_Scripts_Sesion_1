import numpy as np
import matplotlib.pyplot as plt

v = np.array([3, 1])
w = np.array([1, 2])

fig, ax = plt.subplots(figsize=(6, 6))

ax.quiver(0, 0, v[0], v[1],
          angles="xy", scale_units="xy", scale=1,
          color="tab:blue", label=r"$\mathbf{v}$")

ax.quiver(0, 0, w[0], w[1],
          angles="xy", scale_units="xy", scale=1,
          color="tab:orange", label=r"$\mathbf{w}$")

ax.set_xlim(-2, 5)
ax.set_ylim(-2, 5)
ax.set_aspect("equal")

ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)

ax.legend()
ax.set_title("Suma y resta de vectores en el plano")

plt.show()