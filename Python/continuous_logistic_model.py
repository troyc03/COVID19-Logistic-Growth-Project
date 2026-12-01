import numpy as np
import matplotlib.pyplot as plt

def logistic_curve(t, K, P0, r):
    return K / (1 + ((K - P0) / P0) * np.exp(-r * t))

def plot_logistic_curve(K, P0, r, t_max):
    t = np.linspace(0, t_max, 100)
    P = logistic_curve(t, K, P0, r)

    plt.figure(figsize=(10, 6))
    plt.plot(t, P, label=f'K={K}, P0={P0}, r={r}')
    plt.title('Logistic Growth Curve')
    plt.xlabel('Time')
    plt.ylabel('Population')
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    K = 500  # Carrying capacity
    P0 = 10   # Initial population
    r = 0.1   # Growth rate
    t_max = 100  # Time duration

    plot_logistic_curve(K, P0, r, t_max)