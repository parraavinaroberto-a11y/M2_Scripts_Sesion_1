from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# =========================================================
# RUTA DE LA IMAGEN
# =========================================================

DATA_DIR = Path("M2_Mate") / "110-algebra-lineal"
IMG_PATH = DATA_DIR / "image-exercise.png"

# =========================================================
# CARGAR IMAGEN EN COLOR
# =========================================================

img = Image.open(IMG_PATH).convert("RGB")

# Convertir imagen a matriz NumPy
img_np = np.array(img)

print("Forma de la imagen:", img_np.shape)
print("Tipo de datos:", img_np.dtype)

# =========================================================
# SEPARAR CANALES RGB
# =========================================================

R = img_np[:, :, 0]
G = img_np[:, :, 1]
B = img_np[:, :, 2]

# =========================================================
# CONVERSIÓN A ESCALA DE GRISES
# Grayscale = 0.299R + 0.587G + 0.114B
# =========================================================

grayscale = (
    0.299 * R +
    0.587 * G +
    0.114 * B
)

grayscale = grayscale.astype(np.uint8)

# =========================================================
# INVERSIÓN DE COLORES
# Inverted = 255 - Grayscale
# =========================================================

inverted = 255 - grayscale

# =========================================================
# GUARDAR IMÁGENES
# =========================================================

gray_output = DATA_DIR / "imagen_grises.png"
invert_output = DATA_DIR / "imagen_invertida.png"

Image.fromarray(grayscale).save(gray_output)
Image.fromarray(inverted).save(invert_output)

print("\nImagen en escala de grises guardada en:")
print(gray_output)

print("\nImagen invertida guardada en:")
print(invert_output)

# =========================================================
# MOSTRAR RESULTADOS
# =========================================================

plt.figure(figsize=(15, 5))

# Imagen original
plt.subplot(1, 3, 1)
plt.imshow(img_np)
plt.title("Imagen Original")
plt.axis("off")

# Imagen en escala de grises
plt.subplot(1, 3, 2)
plt.imshow(grayscale, cmap="gray")
plt.title("Escala de Grises")
plt.axis("off")

# Imagen invertida
plt.subplot(1, 3, 3)
plt.imshow(inverted, cmap="gray")
plt.title("Colores Invertidos")
plt.axis("off")

plt.tight_layout()
plt.show()