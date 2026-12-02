import numpy as np
import matplotlib.pyplot as plt

def discrete_logistic_map(r, P0, n):
    P = np.zeros(n)
    P[0] = P0
    for i in range(1, n):
        P[i] = r * P[i-1] * (1 - P[i-1])
    return P

def plot_discrete_logistic_map(r, P0, n):
    P = discrete_logistic_map(r, P0, n)
    t = np.arange(n)

    plt.figure(figsize=(10, 6))
    plt.plot(t, P, label=f'r={r}, P0={P0}')
    plt.title('Discrete Logistic Map')
    plt.xlabel('Time Steps')
    plt.ylabel('Population')
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    r = 3.5  # Growth rate
    P0 = 0.1  # Initial population
    n = 100  # Number of time steps

    plot_discrete_logistic_map(r, P0, n)

