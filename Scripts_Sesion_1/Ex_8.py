import numpy as np

# Tolerancia numérica
TOL = 1e-9

# Definición de matrices
d = np.array([[5, 10],
              [15, 20]])

e = np.array([[1, 0],
              [0, 1]])

# Mostrar matrices
print("d =\n", d)
print("e =\n", e)

# Operaciones básicas
print("\nSuma:\n", np.add(d, e))
print("\nResta:\n", np.subtract(d, e))
print("\nMultiplicación por escalar:\n", np.multiply(d, 5))

# Multiplicación matricial
print("\nMultiplicación de matrices:\n", d @ e)

# Determinante
print("\nDeterminante:", np.linalg.det(d))

# Inversa
d_inv = np.linalg.inv(d)

print("\nInversa de una matriz:\n", d_inv)

# Verificación identidad
producto_identidad = d @ d_inv

print("\nPrueba de la inversa:\n",
      np.round(producto_identidad, 10))

print("\n¿Es la identidad?:",
      np.allclose(producto_identidad,
                  np.eye(2),
                  atol=TOL))

# Producto de Kronecker
print("\nProducto Kronecker:\n", np.kron(d, e))