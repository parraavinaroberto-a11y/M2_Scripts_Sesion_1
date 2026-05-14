import numpy as np

# =========================================================
# MATRIZ DE RESERVAS
# Filas = agentes de viaje
# Columnas = rutas
# =========================================================

M = np.array([
    [7, 4, 6],
    [5, 9, 3],
    [4, 6, 8]
])

# =========================================================
# VECTOR DE PRECIOS / COMISIONES
# =========================================================

p = np.array([
    [70],
    [180],
    [65]
])

# =========================================================
# MOSTRAR MATRIZ
# =========================================================

print("Matriz de reservas M:")
print(M)

print("\nVector de precios p:")
print(p)

# =========================================================
# 1. TOTAL DE BOLETOS POR RUTA
# =========================================================

total_por_ruta = np.sum(M, axis=0)

print("\n1) Total de boletos reservados por ruta:")
print("Ruta Ciudad A -> B:", total_por_ruta[0])
print("Ruta Ciudad A -> C:", total_por_ruta[1])
print("Ruta Ciudad A -> D:", total_por_ruta[2])

# =========================================================
# 2. AGENTE CON MÁS BOLETOS
# =========================================================

total_por_agente = np.sum(M, axis=1)

agente_max = np.argmax(total_por_agente) + 1

print("\n2) Total de boletos por agente:")
for i, total in enumerate(total_por_agente, start=1):
    print(f"Agente {i}: {total} boletos")

print(f"\nEl agente con más boletos es el Agente {agente_max}")

# =========================================================
# 3. COMISIÓN TOTAL POR AGENTE
# =========================================================

comisiones = M @ p

print("\n3) Comisión total por agente:")

for i, valor in enumerate(comisiones.flatten(), start=1):
    print(f"Agente {i}: ${valor}")

# =========================================================
# RESULTADO FINAL
# =========================================================

print("\nMatriz de comisiones:")
print(comisiones)