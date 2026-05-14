import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import affine_transform, rotate
import cv2
from pathlib import Path

# =========================================================
# CARGAR IMAGEN EN ESCALA DE GRISES
# =========================================================

DATA_DIR = Path("M2_Mate") / "110-algebra-lineal"
IMG_PATH = DATA_DIR / "image-sample.png"

image = plt.imread(IMG_PATH)

# Si viene en RGB/RGBA, tomar un canal para escala de grises
if image.ndim == 3:
    image = image[:, :, 0]

# =========================================================
# MATRIZ DE ROTACIÓN EN COORDENADAS HOMOGÉNEAS
# =========================================================

theta = np.deg2rad(45)

R3 = np.array([
    [np.cos(theta), -np.sin(theta), 0],
    [np.sin(theta),  np.cos(theta), 0],
    [0,              0,             1]
])

# =========================================================
# ROTACIÓN MANUAL CON SCIPY AFFINE_TRANSFORM
# =========================================================

original_center = np.array(image.shape[:2])[::-1] / 2.0 - 0.5
rotated_center = original_center @ R3[:2, :2].T
offset = original_center - rotated_center

rotated_affine = affine_transform(
    image,
    R3[:2, :2],
    offset=offset,
    order=1,
    mode="constant"
)

# =========================================================
# ROTACIÓN CON SCIPY.NDIMAGE.ROTATE
# =========================================================

rotated_scipy = rotate(
    image,
    angle=-45,
    reshape=False,
    order=1,
    mode="constant"
)

# =========================================================
# ROTACIÓN CON OPENCV
# =========================================================

h, w = image.shape

cv_matrix = cv2.getRotationMatrix2D(
    (w / 2, h / 2),
    45,
    1.0
)

rotated_cv = cv2.warpAffine(
    image,
    cv_matrix,
    (w, h)
)

# =========================================================
# MOSTRAR RESULTADOS
# =========================================================

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, img, title in zip(
    axes,
    [rotated_affine, rotated_scipy, rotated_cv],
    ["scipy.affine_transform (manual)", "scipy.ndimage.rotate", "cv2.warpAffine"]
):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()