import numpy as np

# =========================================================
# MATRIZ A
# =========================================================

A = np.array([
    [3.0, 1.0, 1.0],
    [-1.0, 3.0, 1.0]
], dtype=float)

# =========================================================
# DESCOMPOSICIÓN SVD
# A = U * S * Vᵀ
# =========================================================

U, S, Vt = np.linalg.svd(
    A,
    full_matrices=False
)

# =========================================================
# MOSTRAR RESULTADOS
# =========================================================

print("U =\n", np.round(U, 4))

print("\nValores singulares S =")
print(np.round(S, 4))

print("\nVᵀ =\n", np.round(Vt, 4))

# =========================================================
# RECONSTRUCCIÓN DE A
# =========================================================

A_reconstruida = U @ np.diag(S) @ Vt

print("\nA reconstruida =\n")
print(np.round(A_reconstruida, 4))

# =========================================================
# VERIFICACIÓN
# =========================================================

TOL = 1e-9

print(
    "\n¿Se recupera A correctamente?",
    np.allclose(A, A_reconstruida, atol=TOL)
)