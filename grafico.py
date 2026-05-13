#AULA PRATICA NEURONIOS ARTIFICIAIS
######NOME:LUCAS ANTUNIS######
# Neuronio + Sigmoid + Gráficos
import numpy as np
import matplotlib.pyplot as plt

x = np.array([0.5, 0.8, 0.2])
w = np.array([0.4, 0.7, 0.2])
b = 0.1

#Soma ponderada
z = np.dot(x, w) + b

#Sigmoid
def sigmoid(u):
    return 1 / (1 + np.exp(-u))

y = sigmoid(z)

print(f"soma (z) = {z:.4f}")
print(f"saída (y) = sigma (z) = {y:.4f}")

# Plot da sigmoid com o ponto (z, sigma(z))
xs = np.linspace(-10, 10, 400)
ys = sigmoid(xs)

plt.figure(figsize=(8, 5))
plt.plot(xs, ys, linewidth=2)

# ponto destacado
plt.scatter([z], [y], color='red', zorder=5)

# anotação do ponto
plt.annotate(
    f"z={z:.3f}\nσ(z)={y:.3f}",
    xy=(z, y),
    xytext=(z + 1, y - 0.2),
    arrowprops=dict(arrowstyle="->")
)

plt.title("Função Sigmoide e ponto de ativação")
plt.xlabel("z (soma ponderada)")
plt.ylabel("σ(z)")
plt.grid(True)

plt.show()