import numpy as np

# Datos históricos
# Juego 1: Acción
horas_j1 = 2000
ventas_j1 = 500_000

# Juego 2: Aventura
horas_j2 = 1500
ventas_j2 = 300_000

# Factores por género
alpha = 1.0   # Acción
gamma = 0.8   # Aventura

# Calcular coeficiente base usando el juego de acción
# ventas = beta * horas * factor_genero
beta = ventas_j1 / (horas_j1 * alpha)

print("Coeficiente base beta:", beta)

# Validación con juego de aventura
ventas_j2_estimadas = beta * horas_j2 * gamma
print("Ventas estimadas Juego 2:", ventas_j2_estimadas)

# Nuevos juegos
horas_j3 = 2500  # Acción
horas_j4 = 1800  # Aventura

# Predicción de ventas
ventas_j3 = beta * horas_j3 * alpha
ventas_j4 = beta * horas_j4 * gamma

print("\nPredicción de ventas:")
print(f"Juego 3 - Acción: {ventas_j3:,.0f} unidades")
print(f"Juego 4 - Aventura: {ventas_j4:,.0f} unidades")