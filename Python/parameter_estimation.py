import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

def logistic_curve(t, K, r, C0):
    """Closed-form logistic growth trajectory."""
    return K / (1.0 + ((K - C0) / C0) * np.exp(-r * t))


def linearize_logistic_growth(C_cumulative):
    """
    Linearize the logistic ODE before fitting.

    Dividing dC/dt = r*C*(1 - C/K) by C gives the linear relation
        dC/dt / C = r - (r/K)*C.

    Returns
    -------
    C_t : ndarray
        Cumulative case counts used as observations of the predictor.
    growth_rate : ndarray
        Discretized relative growth rates dC/dt / C_t.
    """
    C = np.asarray(C_cumulative, dtype=float)
    if C.ndim != 1 or C.size < 3:
        raise ValueError("C_cumulative must be a 1D array with at least 3 observations.")
    if not np.all(np.isfinite(C)):
        raise ValueError("C_cumulative must contain only finite values.")
    if np.any(C <= 0):
        raise ValueError("C_cumulative must be strictly positive.")

    C_t = C[:-1]
    dC = np.diff(C)
    relative_growth = dC / C_t
    return C_t, relative_growth


def fit_ridge_logistic_growth(C_cumulative, alpha=1.0, refine_nonlinear=True):
    """
    Estimates logistic growth parameters (r, K, C0) using standardized Ridge
    regression on the discretized ODE, with optional nonlinear L2 refinement.

    Parameters
    ----------
    C_cumulative : array-like
        1D array of cumulative cases for a single wave (must be strictly > 0).
    alpha : float
        L2 regularization strength (lambda).
    refine_nonlinear : bool
        If True, refines (K, r, C0) against the integrated curve using L-BFGS-B
        penalized toward the ridge estimates.
    """
    C = np.asarray(C_cumulative, dtype=float)
    if C.ndim != 1 or C.size < 3:
        raise ValueError("C_cumulative must be a 1D array with at least 3 observations.")
    if not np.all(np.isfinite(C)):
        raise ValueError("C_cumulative must contain only finite values.")
    if np.any(C <= 0):
        raise ValueError("C_cumulative must be strictly positive.")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite non-negative value.")

    t = np.arange(len(C), dtype=float)

    # 1. Linearize the ODE before fitting:
    # (C[t+1]-C[t])/C[t] = r - (r/K)*C[t].
    C_curr, relative_growth = linearize_logistic_growth(C)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(C_curr.reshape(-1, 1))
    ridge = Ridge(alpha=alpha, fit_intercept=True)
    ridge.fit(X_scaled, relative_growth)

    slope_scaled = float(ridge.coef_[0])
    intercept_scaled = float(ridge.intercept_)
    slope = slope_scaled / float(scaler.scale_[0])
    r_ridge = intercept_scaled - slope * float(scaler.mean_[0])

    # Guard against a non-negative slope during very early exponential growth.
    if slope >= -1e-12 or r_ridge <= 0:
        K_ridge = C[-1] * 2.0  # Fallback upper bound if inflection not yet reached
    else:
        K_ridge = -r_ridge / slope

    C0_init = C[0]

    if not refine_nonlinear:
        return {"r": r_ridge, "K": K_ridge, "C0": C0_init}

    # 2. Optional Nonlinear L2-Regularized Refinement on integrated C(t)
    # Normalizing by C[-1] keeps optimization gradients well-conditioned
    scale_C = C[-1]
    C_norm = C / scale_C
    K_prior_norm = K_ridge / scale_C
    C0_prior_norm = C0_init / scale_C

    def objective(params):
        K_n, r_val, C0_n = params
        pred = logistic_curve(t, K_n, r_val, C0_n)
        mse = np.mean((C_norm - pred) ** 2)
        # Weak L2 anchor toward Ridge estimates to prevent K blow-up
        reg = 1e-4 * alpha * ((K_n - K_prior_norm) ** 2 + (r_val - r_ridge) ** 2)
        return mse + reg

    bounds = [
        (C_norm[-1] * 1.001, C_norm[-1] * 20.0),  # K must exceed current cumulative cases
        (1e-5, 2.0),                              # Positive growth rate r
        (1e-8, C_norm[-1]),                       # Initial cases C0
    ]

    res = minimize(
        objective,
        x0=[max(K_prior_norm, C_norm[-1] * 1.05), max(r_ridge, 0.05), C0_prior_norm],
        method="L-BFGS-B",
        bounds=bounds,
    )

    K_opt, r_opt, C0_opt = res.x
    return {
        "r": float(r_opt),
        "K": float(K_opt * scale_C),
        "C0": float(C0_opt * scale_C),
        "r_ridge_init": float(r_ridge),
        "K_ridge_init": float(K_ridge),
    }


def forecast_cases(params, current_length, horizon_days=14):
    """Generates cumulative and daily new case forecasts for `horizon_days` ahead."""
    t_future = np.arange(current_length, current_length + horizon_days, dtype=float)
    cum_forecast = logistic_curve(t_future, params["K"], params["r"], params["C0"])

    # Prepend last observed cumulative value to compute daily new cases cleanly
    last_cum = logistic_curve(current_length - 1, params["K"], params["r"], params["C0"])
    daily_forecast = np.diff(np.concatenate([[last_cum], cum_forecast]))
    return cum_forecast, daily_forecast


# --- Example Usage with Synthetic US Wave Data ---
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    t_obs = np.arange(45)
    # True parameters: K = 5,000,000 cases, r = 0.14/day, C0 = 15,000
    C_true = logistic_curve(t_obs, K=5_000_000, r=0.14, C0=15_000)
    # Add realistic reporting noise and enforce monotonic cumulative sum
    daily_noisy = np.maximum(0, np.diff(C_true, prepend=15_000) + rng.normal(0, 8_000, size=len(t_obs)))
    C_observed = np.cumsum(daily_noisy)

    # Fit model
    params = fit_ridge_logistic_growth(C_observed, alpha=0.5, refine_nonlinear=True)
    print(f"Estimated r: {params['r']:.4f} | Estimated K: {params['K']:,.0f}")

    # Forecast next 14 days
    cum_pred, daily_pred = forecast_cases(params, len(C_observed), horizon_days=14)
    for day, (c_val, d_val) in enumerate(zip(cum_pred, daily_pred), start=1):
        print(f"Day +{day:02d}: Cumulative = {c_val:,.0f} | New Cases = {d_val:,.0f}")

    # Compute R² score for model fit
    C_predicted = logistic_curve(t_obs, params["K"], params["r"], params["C0"])
    r2 = r2_score(C_observed, C_predicted)
    print(r2)