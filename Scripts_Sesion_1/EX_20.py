from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# CARGAR IMAGEN
# =========================================================

DATA_DIR = Path("M2_Mate") / "110-algebra-lineal"
IMG_PATH = DATA_DIR / "image-sample.png"

image = plt.imread(IMG_PATH)

# Si viene RGB/RGBA -> convertir a escala de grises
if image.ndim == 3:
    image = image[:, :, 0]

# =========================================================
# DESCOMPOSICIÓN SVD
# =========================================================

U_img, S_img, Vt_img = np.linalg.svd(
    image,
    full_matrices=False
)

print(
    f"La imagen tiene "
    f"{image.shape[0]} x {image.shape[1]} pixeles "
    f"y {len(S_img)} valores singulares."
)

# =========================================================
# FUNCIÓN DE RECONSTRUCCIÓN
# =========================================================

def reconstruir(k):
    """
    Reconstruye la imagen usando
    solo los k valores singulares mayores.
    """
    return (
        U_img[:, :k]
        @ np.diag(S_img[:k])
        @ Vt_img[:k, :]
    )

# =========================================================
# DIFERENTES NIVELES DE COMPRESIÓN
# =========================================================

ks = [5, 20, 50, len(S_img)]

fig, axes = plt.subplots(
    1,
    len(ks),
    figsize=(15, 4)
)

for ax, k in zip(axes, ks):

    img_k = reconstruir(k)

    ax.imshow(img_k, cmap="gray")

    energia = (
        (S_img[:k] ** 2).sum()
        / (S_img ** 2).sum()
    )

    ax.set_title(
        f"k = {k}\n"
        f"Energía retenida: {energia:.1%}"
    )

    ax.axis("off")

plt.tight_layout()

plt.show()