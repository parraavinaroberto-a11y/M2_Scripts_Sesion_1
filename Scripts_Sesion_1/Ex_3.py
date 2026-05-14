import numpy as np

a = np.array([1, 2, 3])
b = np.array([5, 6, 8])

print("Suma:                 ", a + b)
print("Resta:                ", a - b)
print("Multiplicación escalar:", 4 * a)
print("Norma (de a):         ", np.linalg.norm(a))
print("Producto escalar:     ", np.dot(a, b))
print("Producto vectorial:   ", np.cross(a, b))