from pathlib import Path
import matplotlib.pyplot as plt

# =========================================================
# RUTA DE IMÁGENES
# =========================================================

DATA_DIR = Path("M2_Mate") / "110-algebra-lineal"

gray_image_path = DATA_DIR / "image-sample.png"
rgb_image_path = DATA_DIR / "image-sample.png"

# =========================================================
# CARGAR IMAGEN EN ESCALA DE GRISES
# =========================================================

image = plt.imread(gray_image_path)[:, :, 0]

print("Forma de la matriz:", image.shape)
print("Tipo de datos:", image.dtype)
print(f"Rango de valores: [{image.min():.3f}, {image.max():.3f}]")

plt.figure(figsize=(4, 4))
plt.imshow(image, cmap="gray")
plt.title("Imagen en escala de grises")
plt.axis("off")
plt.show()

# =========================================================
# CARGAR IMAGEN A COLOR Y SEPARAR CANALES RGB
# =========================================================

image_rgb = plt.imread(rgb_image_path)

red_channel = image_rgb[:, :, 0]
green_channel = image_rgb[:, :, 1]
blue_channel = image_rgb[:, :, 2]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, channel, cmap, title in zip(
    axes,
    [red_channel, green_channel, blue_channel],
    ["Reds", "Greens", "Blues"],
    ["Canal R", "Canal G", "Canal B"]
):
    ax.imshow(channel, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()