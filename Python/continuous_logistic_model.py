import numpy as np
import matplotlib.pyplot as plt
<<<<<<< HEAD
from scipy.integrate import odeint

def continuous_logistic_model(P, t, r, K):
    P0 = P[0]
    dPdt = r * P0 * (1 - P0 / K)
    return dPdt

def simulate_continuous_logistic_model(P0, r, K, t):
    t = np.linspace(0, t, num=100)
    P = odeint(continuous_logistic_model, P0, t, args=(r, K))
    return t, P.flatten()

sol = simulate_continuous_logistic_model(P0=1, r=0.1, K=500, t=50)
sol = np.array(sol)

plt.plot(sol[0], sol[1], label='Continuous Logistic Growth P(t)')
plt.xlabel('Time')
plt.ylabel('Population')
plt.title('Continuous Logistic Growth Model')
plt.legend()
plt.show()
=======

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
>>>>>>> ae496c0ae9aee9d653fa887bf6a0af5400fe2901
