from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Ruta correcta desde donde estás ejecutando Python
IMG_PATH = Path("M2_Mate") / "110-algebra-lineal" / "image-exercise.png"

try:
    img = Image.open(IMG_PATH).convert("RGB")
except FileNotFoundError:
    print(f"ERROR: No se encontró la imagen -> {IMG_PATH}")
    raise SystemExit

img_np = np.array(img)

R = img_np[:, :, 0]
G = img_np[:, :, 1]
B = img_np[:, :, 2]

grayscale = 0.299 * R + 0.587 * G + 0.114 * B
grayscale = grayscale.astype(np.uint8)

inverted = 255 - grayscale

gray_path = Path("M2_Mate") / "110-algebra-lineal" / "imagen_grises.png"
invert_path = Path("M2_Mate") / "110-algebra-lineal" / "imagen_invertida.png"

Image.fromarray(grayscale).save(gray_path)
Image.fromarray(inverted).save(invert_path)

print(f"Imagen en grises guardada: {gray_path}")
print(f"Imagen invertida guardada: {invert_path}")

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img_np)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(grayscale, cmap="gray")
plt.title("Escala de Grises")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(inverted, cmap="gray")
plt.title("Colores Invertidos")
plt.axis("off")

plt.tight_layout()
plt.show()