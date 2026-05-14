from pathlib import Path

# Manipulacion de Datos
import numpy as np

# Transformacion de Datos
from scipy.ndimage import affine_transform, rotate, zoom
import cv2

# Manipulación de Imagenes
from PIL import Image

# Normalizacion de Datos
from sklearn.preprocessing import StandardScaler

# Visualización
import matplotlib.pyplot as plt

# Reproducibilidad y estilo
np.random.seed(42)
plt.rcParams["figure.figsize"] = (8, 6)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

DATA_DIR = Path.cwd()
TOL = 1e-9