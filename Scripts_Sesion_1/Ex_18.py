import numpy as np

# =========================================================
# MATRIZ A Y VECTOR B
# =========================================================

A = np.array([
    [2, 3, 1],
    [4, 1, 2],
    [3, 2, 3]
], dtype=float)

B = np.array([1, 2, 3], dtype=float)

# =========================================================
# RESOLUCIÓN MEDIANTE LA INVERSA
# =========================================================

X = np.linalg.inv(A) @ B

print("El resultado de X es:\n", X)

# Verificación A·X = B
print("\nVerificando A·X = B:\n")
print(np.round(A @ X, 10))

# =========================================================
# RESOLUCIÓN NUMÉRICA MÁS ESTABLE
# =========================================================

X_solve = np.linalg.solve(A, B)

print("\nEl resultado de X usando solve es:\n", X_solve)