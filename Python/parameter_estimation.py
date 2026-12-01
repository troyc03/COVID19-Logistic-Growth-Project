"""Fit a single COVID wave with logistic growth and plot cumulative/incidence.

Run from the repository root: python Python/parameter_estimation.py
Edit START_DATE/END_DATE to isolate one wave with a rise and plateau.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import expit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

START_DATE = "2021-07-04"
END_DATE = "2021-11-07"
TEST_WEEKS = 4

def cumulative_logistic(t, L, r, t_mid):
    """Cumulative cases accumulated during a selected wave."""
    return L * expit(r * (np.asarray(t, dtype=float) - t_mid))

def logistic_incidence(t, L, r, t_mid):
    """Derivative of cumulative logistic; incidence per time unit."""
    z = expit(r * (np.asarray(t, dtype=float) - t_mid))
    return L * r * z * (1.0 - z)

def fit_logistic(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 6 or np.any(np.diff(y) < 0):
        raise ValueError("Need at least 6 points and nondecreasing cumulative wave cases.")
    L0 = max(float(y[-1] - y[0]), float(y.max()), 1.0) * 1.2
    tm0 = float(t[np.argmin(np.abs(y - (y[0] + 0.5*(y[-1]-y[0]))))])
    return curve_fit(
        cumulative_logistic, t, y, p0=[L0, 0.15, tm0],
        bounds=([1e-6, 1e-5, t.min()-len(t)],
                [max(L0*100, y.max()*100), 5.0, t.max()+len(t)]),
        maxfev=50000)

def parameter_draws(popt, pcov, n=2000, seed=123):
    """Approximate parameter draws; resulting band is not a prediction interval."""
    if not np.all(np.isfinite(pcov)):
        return None
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(popt, pcov, size=n, check_valid="ignore")
    draws = draws[(draws[:, 0] > 0) & (draws[:, 1] > 0)]
    return draws if len(draws) else None

def main():
    data_path = Path(__file__).resolve().parents[1] / "data/processed/us_covid_clean.csv"
    df = pd.read_csv(data_path, parse_dates=["week_ending"]).sort_values("week_ending")
    df = df[df.cases_reported.astype(str).str.lower().isin(["true", "1"])].copy()
    wave = df[df.week_ending.between(START_DATE, END_DATE)].copy()
    if len(wave) < 6:
        raise ValueError("Select a date interval containing at least 6 reported weeks.")
    wave["new_cases"] = pd.to_numeric(wave.new_cases, errors="coerce").fillna(0).clip(lower=0)
    wave["wave_cumulative"] = wave.new_cases.cumsum()
    t = np.arange(len(wave), dtype=float)
    C = wave.wave_cumulative.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(wave.week_ending, wave.new_cases, "o-", color="tab:red")
    ax.set(title="Weekly new cases in selected interval", xlabel="Week ending", ylabel="New cases")
    ax.grid(True); plt.xticks(rotation=30); plt.tight_layout(); plt.show()

    n_test = min(TEST_WEEKS, max(1, len(t)//5))
    split = len(t) - n_test
    params, covariance = fit_logistic(t[:split], C[:split])
    L, r, t_mid = params
    train_pred = cumulative_logistic(t[:split], *params)
    test_pred = cumulative_logistic(t[split:], *params)
    print(f"Window: {wave.week_ending.min().date()} through {wave.week_ending.max().date()}")
    print(f"Estimated wave size L: {L:,.0f} cases")
    print(f"Growth rate r: {r:.4f} per week")
    print(f"Midpoint: {t_mid:.2f} weeks after window start")
    print(f"Training RMSE: {mean_squared_error(C[:split], train_pred)**0.5:,.0f}")
    print(f"Testing RMSE: {mean_squared_error(C[split:], test_pred)**0.5:,.0f}")
    print(f"Testing MAE: {mean_absolute_error(C[split:], test_pred):,.0f}")
    print(f"Testing R²: {r2_score(C[split:], test_pred):.3f}")

    tf = np.linspace(0, len(t)-1, 400)
    fitted = cumulative_logistic(tf, *params)
    draws = parameter_draws(params, covariance)
    if draws is not None:
        sample_curves = np.array([cumulative_logistic(tf, *p) for p in draws])
        lower, upper = np.percentile(sample_curves, [2.5, 97.5], axis=0)
    else:
        lower = upper = None

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t[:split], C[:split], "o", label="Training observations")
    ax.plot(t[split:], C[split:], "s", label="Testing observations")
    ax.plot(tf, fitted, "k--", label="Logistic fit")
    if lower is not None:
        ax.fill_between(tf, lower, upper, color="limegreen", alpha=.25,
                        label="Approx. 95% parameter band")
    ax.set(title="Cumulative cases: logistic fit", xlabel="Time (weeks)",
           ylabel="Cumulative cases within selected wave")
    ax.grid(True); ax.legend(); plt.tight_layout(); plt.show()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(t, wave.new_cases, color="tab:red", label="Observed weekly cases")
    ax.plot(tf, logistic_incidence(tf, *params), "k-",
            label="Logistic derivative (smooth incidence)")
    ax.axvline(t_mid, color="gray", linestyle=":", label=f"Peak at week {t_mid:.1f}")
    ax.set(title="Weekly incidence with logistic derivative", xlabel="Time (weeks)", ylabel="Weekly cases")
    ax.grid(True); ax.legend(); plt.tight_layout(); plt.show()

    residuals = C - cumulative_logistic(t, *params)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axhline(0, color="k", linewidth=1); ax.plot(t, residuals, "o-")
    ax.set(title="Cumulative model residuals", xlabel="Time (weeks)", ylabel="Observed - fitted cases")
    ax.grid(True); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
