import numpy as np
import matplotlib.pyplot as plt

# Funkcja ReLU
def relu(x):
    return np.maximum(0, x)

# Dane wejściowe
x = np.linspace(-10, 10, 400)
y = relu(x)

# Tworzenie wykresu
plt.figure(figsize=(8, 5))
plt.plot(x, y, label=r"ReLU$(x) = \max(0, x)$", color='blue')
plt.title("Wykres funkcji aktywacji ReLU")
plt.xlabel("x")
plt.ylabel("ReLU(x)")
plt.grid(True)
plt.axhline(0, color='black', linewidth=0.7)
plt.axvline(0, color='black', linewidth=0.7)
plt.legend(loc="upper left")
plt.tight_layout()

# Zapis i wyświetlenie wykresu
plt.savefig("relu_function.png")
plt.show()