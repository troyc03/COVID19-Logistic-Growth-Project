import numpy as np
from scipy.optimize import minimize
from continuous_logistic_model import logistic_curve
from discrete_logistic_model import discrete_logistic_map
import pandas as pd

class ParameterEstimator:
    """
    A class for estimating parameters of continuous 
    and discrete logistic models using gradient descent optimization.
    """

    def __init__(self, model_type='continuous'):
        self.model_type = model_type

    def objective_function(self, params, t, P_actual):
        if self.model_type == 'continuous':
            K, P0, r = params
            P_predicted = logistic_curve(t, K, P0, r)
        elif self.model_type == 'discrete':
            r, P0 = params
            n = len(t)
            P_predicted = discrete_logistic_map(r, P0, n)
        else:
            raise ValueError("Invalid model type. Choose 'continuous' or 'discrete'.")

        mse = np.mean((P_actual - P_predicted) ** 2)
        return mse

    def estimate_parameters(self, t, P_actual, initial_guess):
        result = minimize(self.objective_function, initial_guess, args=(t, P_actual), method='BFGS')
        return result

def main():
    # Generate synthetic data for continuous and discrete models
    np.random.seed(42)
    t_continuous = np.linspace(0, 10, 100)
    K_true, P0_true, r_true = 100, 10, 0.5
    P_continuous = logistic_curve(t_continuous, K_true, P0_true, r_true) + np.random.normal(0, 5, size=t_continuous.shape)
    P_discrete = discrete_logistic_map(r_true, P0_true / K_true, len(t_continuous)) * K_true + np.random.normal(0, 5, size=t_continuous.shape)

    # Estimate parameters for continuous model
    continuous_estimator = ParameterEstimator(model_type='continuous')
    initial_guess_continuous = [80, 5, 0.3]
    result_continuous = continuous_estimator.estimate_parameters(t_continuous, P_continuous, initial_guess_continuous)
    print("Estimated parameters for continuous model:", result_continuous.x)

    # Estimate parameters for discrete model
    discrete_estimator = ParameterEstimator(model_type='discrete')
    initial_guess_discrete = [0.3, 0.1]
    result_discrete = discrete_estimator.estimate_parameters(t_continuous, P_discrete
, initial_guess_discrete)
    print("Estimated parameters for discrete model:", result_discrete.x)

# Save data to CSV for further analysis
    data = {
        't_continuous': t_continuous,
        'P_continuous': P_continuous,
        'P_discrete': P_discrete
    }
    df = pd.DataFrame(data)
    df.to_csv('/home/troy/Downloads/COVID19-Logistic-Growth-Project/Python/results/synthetic_logistic_data.csv', index=False)
if __name__ == "__main__":
    main()