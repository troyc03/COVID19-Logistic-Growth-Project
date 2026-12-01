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
    cum = wave["wave_cumulative"].to_numpy(float)
    return wave, t, inc, cum


def main():
    data_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "us_covid_clean.csv"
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

    # Save fitted parameters and confidence intervals to CSV
    from numpy import cov

    params, cov = fit_richards_incidence(t, inc)
    output_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "richards_fit_results.csv"
    results_df = pd.DataFrame({
            "parameter": ["L", "r", "t_mid", "nu"],
            "estimate": params,
            "lower_ci": [p - 1.96 * np.sqrt(cov[i, i]) for i, p in enumerate(params)],
            "upper_ci": [p + 1.96 * np.sqrt(cov[i, i]) for i, p in enumerate(params)],
        })
    results_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
