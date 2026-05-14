from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
import cv2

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
# DIMENSIONES Y FACTOR DE ESCALADO
# =========================================================

height, width = image.shape[:2]

scale_factor = 2

# =========================================================
# MATRIZ DE ESCALADO
# =========================================================

scaling_matrix = np.array(
    [
        [scale_factor, 0, 0],
        [0, scale_factor, 0]
    ],
    dtype=np.float32
)

# =========================================================
# ESCALADO CON OPENCV
# =========================================================

scaled_cv2 = cv2.warpAffine(
    image,
    scaling_matrix,
    (
        int(width * scale_factor),
        int(height * scale_factor)
    )
)

# =========================================================
# ESCALADO CON SCIPY
# =========================================================

scaled_zoom = zoom(
    image,
    scale_factor
)

# =========================================================
# VISUALIZACIÓN
# =========================================================

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

# Imagen original
axes[0].imshow(image, cmap="gray")
axes[0].set_title(f"Original {image.shape}")

# OpenCV
axes[1].imshow(scaled_cv2, cmap="gray")
axes[1].set_title(f"cv2.warpAffine {scaled_cv2.shape}")

# SciPy
axes[2].imshow(scaled_zoom, cmap="gray")
axes[2].set_title(f"scipy.ndimage.zoom {scaled_zoom.shape}")

# Ocultar ejes
for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()