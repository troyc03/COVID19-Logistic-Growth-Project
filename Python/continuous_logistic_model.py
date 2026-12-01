import numpy as np
import matplotlib.pyplot as plt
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
