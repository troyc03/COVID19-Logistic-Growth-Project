<<<<<<< HEAD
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
=======
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

START_DATE = "2021-07-04"
END_DATE = "2021-11-07"
TEST_WEEKS = 4
N_DRAWS = 3000


def richards_cumulative(t, L, r, t_mid, nu):
    """Generalized logistic (Richards) cumulative curve."""
    t = np.asarray(t, float)
    z = np.clip(-r * (t - t_mid), -50, 50)
    return L * (1.0 + nu * np.exp(z)) ** (-1.0 / nu)

def richards_incidence(t, L, r, t_mid, nu):
    """Derivative of Richards curve (weekly new cases)."""
    t = np.asarray(t, float)
    z = np.clip(-r * (t - t_mid), -50, 50)
    exp_z = np.exp(z)
    return L * r * exp_z * (1.0 + nu * exp_z) ** (-1.0 / nu - 1.0)

def fit_richards_incidence(t, y_inc):
    """Fit directly to weekly incidence rather than cumulative sums."""
    t, y_inc = np.asarray(t, float), np.asarray(y_inc, float)
    if len(t) < 6:
        raise ValueError("Need at least 6 weekly observations.")

    L0 = max(float(y_inc.sum()), 1.0) * 1.25
    tm0 = float(t[np.argmax(y_inc)])

    p0 = [L0, 0.4, tm0, 0.5]
    bounds = (
        [y_inc.sum() * 0.5, 1e-4, float(t.min()), 0.01],
        [L0 * 10, 5.0, float(t.max() + 5), 5.0],
    )
    return curve_fit(richards_incidence, t, y_inc, p0=p0, bounds=bounds, maxfev=100_000)

def confidence_band(t_grid, popt, pcov, func, n=N_DRAWS, seed=123):
    """Approximate 95% parameter-confidence band for a given Richards curve function."""
    if pcov is None or not np.all(np.isfinite(pcov)):
        return None, None
    try:
        samples = np.random.default_rng(seed).multivariate_normal(popt, pcov, size=n, check_valid="ignore")
    except (ValueError, np.linalg.LinAlgError):
        return None, None

    # Keep valid positive parameters (L > 0, r > 0, nu > 0)
    samples = samples[(samples[:, 0] > 0) & (samples[:, 1] > 0) & (samples[:, 3] > 0)]
    if len(samples) == 0:
        return None, None

    curves = np.array([func(t_grid, *p) for p in samples])
    return np.percentile(curves, [2.5, 97.5], axis=0)


def load_wave_data(data_path):
    df = pd.read_csv(data_path, parse_dates=["week_ending"]).sort_values("week_ending")
    if "cases_reported" in df:
        df = df[df["cases_reported"].astype(str).str.lower().isin(["true", "1"])]

    wave = df[df["week_ending"].between(START_DATE, END_DATE)].copy()
    if len(wave) < 6:
        raise ValueError("Date interval must contain at least 6 weekly observations.")

    wave["new_cases"] = pd.to_numeric(wave["new_cases"], errors="coerce").fillna(0).clip(lower=0)
    wave["wave_cumulative"] = wave["new_cases"].cumsum()

    t = np.arange(len(wave), dtype=float)
    inc = wave["new_cases"].to_numpy(float)
    cumulative = wave["wave_cumulative"].to_numpy(float)
    return wave, t, inc, cumulative

def main():
    relative_data_path = Path("data") / "processed" / "us_covid_clean.csv"
    if "__file__" in globals():
        data_path = Path(__file__).resolve().parents[1] / relative_data_path
    else:
        search_roots = (Path.cwd(), *Path.cwd().parents)
        data_path = next(
            (root / relative_data_path for root in search_roots
             if (root / relative_data_path).is_file()),
            Path.cwd() / relative_data_path,
        )
    wave, t, inc, cum = load_wave_data(data_path)

    split = len(t) - min(TEST_WEEKS, max(1, len(t) // 5))
    params, cov = fit_richards_incidence(t[:split], inc[:split])
    L, r, t_mid, nu = params

    # Predictions
    pred_inc_train = richards_incidence(t[:split], *params)
    pred_inc_test = richards_incidence(t[split:], *params)
    pred_inc_all = richards_incidence(t, *params)
    pred_cum_all = richards_cumulative(t, *params)

    print(f"Window:                  {wave['week_ending'].min().date()} to {wave['week_ending'].max().date()}")
    print(f"Fitted wave L:           {L:,.0f} cases")
    print(f"Growth rate r:           {r:.4f} / week")
    print(f"Peak time t_mid:         {t_mid:.2f} weeks from start")
    print(f"Asymmetry nu:            {nu:.3f}")
    print("-" * 45)
    print(f"Weekly Train RMSE:       {mean_squared_error(inc[:split], pred_inc_train)**0.5:,.0f}")
    print(f"Weekly Test RMSE:        {mean_squared_error(inc[split:], pred_inc_test)**0.5:,.0f}")
    print(f"Weekly Test MAE:         {mean_absolute_error(inc[split:], pred_inc_test):,.0f}")
    print(f"Weekly Test R2 (0-1):    {r2_score(inc[split:], pred_inc_test):.3f}")
    print(f"Full-Wave Weekly R2:     {r2_score(inc, pred_inc_all):.3f}")
    print(f"Full-Wave Cumulative R2: {r2_score(cum, pred_cum_all):.3f}")

    # Plotting
    tf = np.linspace(0, len(t) - 1, 500)
    lo_inc, hi_inc = confidence_band(tf, params, cov, richards_incidence)
    lo_cum, hi_cum = confidence_band(tf, params, cov, richards_cumulative)

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # 1. Weekly Incidence Fit
    axes[0].scatter(t[:split], inc[:split], color="tab:blue", label="Train weekly")
    axes[0].scatter(t[split:], inc[split:], color="tab:red", label="Holdout weekly")
    axes[0].plot(tf, richards_incidence(tf, *params), "k-", label="Richards incidence fit")
    if lo_inc is not None:
        axes[0].fill_between(tf, lo_inc, hi_inc, color="limegreen", alpha=0.3, label="95% CI")
    axes[0].axvline(t_mid, color="gray", ls="--", label=f"Peak: week {t_mid:.1f}")
    axes[0].axvline(t[split], color="tab:green", ls=":", label="Forecast start")
    axes[0].set(title="Weekly Incidence: Asymmetric Richards Fit", ylabel="Weekly cases")

    # 2. Implied Cumulative Cases
    axes[1].plot(t[:split], cum[:split], "o", color="tab:blue", label="Train cumulative")
    axes[1].plot(t[split:], cum[split:], "o", color="tab:red", label="Holdout cumulative")
    axes[1].plot(tf, richards_cumulative(tf, *params), "k--", label="Implied cumulative curve")
    if lo_cum is not None:
        axes[1].fill_between(tf, lo_cum, hi_cum, color="limegreen", alpha=0.3, label="95% CI")
    axes[1].axvline(t[split], color="gray", ls=":", label="Forecast start")
    axes[1].set(title="Implied Cumulative Cases", ylabel="Cumulative cases")

    # 3. Weekly Residuals
    axes[2].axhline(0, color="black", lw=1)
    axes[2].plot(t, inc - pred_inc_all, "o-", color="tab:purple")
    axes[2].axvline(t[split], color="gray", ls=":", label="Forecast start")
    axes[2].set(title="Weekly Incidence Residuals", xlabel="Weeks from wave start", ylabel="Residual")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
>>>>>>> ae496c0ae9aee9d653fa887bf6a0af5400fe2901
