"""
U.S. COVID-19 single-wave logistic analysis using the repository's weekly dataset.

CSV expected: week_ending,total_cases,new_cases (extra columns are fine).
Model: C(t) = B + L / (1 + exp(-k (t - t0))), with t measured in weeks.
Choose one wave; do not fit a single sigmoid to the full multi-wave pandemic.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import t as student_t

PARAM_NAMES = ("B", "k", "L", "t0")


def wave_logistic(t, B, k, L, t0):
    """Cumulative count: baseline + logistic increment over one wave."""
    t = np.asarray(t, dtype=float)
    z = np.clip(-k * (t - t0), -700, 700)
    return B + L / (1.0 + np.exp(z))


def wave_derivative(t, k, L, t0):
    """Derivative in cases/week when t is measured in weeks."""
    t = np.asarray(t, dtype=float)
    z = np.clip(-k * (t - t0), -700, 700)
    e = np.exp(z)
    return k * L * e / (1.0 + e) ** 2


def fit_wave(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if t.ndim != 1 or y.ndim != 1 or t.size != y.size or t.size < 5:
        raise ValueError("Need at least 5 paired 1-D weekly observations.")
    if not np.isfinite(t).all() or not np.isfinite(y).all():
        raise ValueError("Data contain non-finite values.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Time values must be strictly increasing.")
    if y[-1] <= y[0]:
        raise ValueError("Selected interval has no cumulative growth.")

    baseline0 = max(float(y[0]), 0.0)
    increment0 = max(float(y[-1] - y[0]) * 1.2, 1.0)
    midpoint = baseline0 + (y[-1] - baseline0) / 2
    t0_guess = float(t[np.argmin(np.abs(y - midpoint))])
    span = max(float(np.ptp(t)), 1.0)
    p0 = [baseline0, 0.3, increment0, t0_guess]
    lower = [max(0.0, baseline0 - max(1.0, baseline0 * .05)),
             1e-5, 1e-3, t.min() - 5*span]
    upper = [max(y[-1]*1.2, baseline0+1), 5.0,
             max(y[-1]*100, increment0*100), t.max()+5*span]

    params, cov = curve_fit(wave_logistic, t, y, p0=p0,
                            bounds=(lower, upper), maxfev=200000)
    fitted = wave_logistic(t, *params)
    residuals = y - fitted
    df = len(y) - len(params)
    sse = float(np.sum(residuals**2))
    sst = float(np.sum((y-y.mean())**2))
    r2 = 1.0 - sse/sst if sst > 0 else np.nan
    residual_sd = float(np.sqrt(sse/df))
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    crit = student_t.ppf(0.975, df)
    ci = {name: (float(v-crit*s), float(v+crit*s))
          for name, v, s in zip(PARAM_NAMES, params, se)}
    return dict(params=params, covariance=cov, se=dict(zip(PARAM_NAMES, se)),
                ci=ci, r2=r2, residual_sd=residual_sd, df=df,
                fitted=fitted, residuals=residuals)


def band(t, params, cov, residual_sd, df, prediction=True):
    """Approximate 95% delta-method confidence or prediction band."""
    t = np.asarray(t, float)
    B, k, L, t0 = params
    yhat = wave_logistic(t, *params)
    s = (yhat-B)/L
    q = s*(1-s)
    jac = np.column_stack([np.ones_like(t), L*q*(t-t0), s, -L*k*q])
    variance = np.maximum(np.einsum("ij,jk,ik->i", jac, cov, jac), 0.0)
    if prediction:
        variance += residual_sd**2
    h = student_t.ppf(.975, df)*np.sqrt(variance)
    return yhat-h, yhat+h


def run(csv_path, wave_start, wave_end, fit_end, forecast_weeks, outdir,
        end_threshold_week=1.0, prediction_band=True):
    data = pd.read_csv(csv_path)
    required = {"week_ending", "total_cases", "new_cases"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
    data["week_ending"] = pd.to_datetime(data["week_ending"], errors="coerce")
    data["total_cases"] = pd.to_numeric(data["total_cases"], errors="coerce")
    data["new_cases"] = pd.to_numeric(data["new_cases"], errors="coerce")
    data = (data.dropna(subset=["week_ending", "total_cases"])
            .sort_values("week_ending").drop_duplicates("week_ending")
            .reset_index(drop=True))
    start, end, cutoff = map(pd.Timestamp, (wave_start, wave_end, fit_end))
    wave = data[(data.week_ending >= start) & (data.week_ending <= end)].copy()
    train = wave[wave.week_ending <= cutoff].copy()
    if len(train) < 5:
        raise ValueError("Fit interval has fewer than 5 weekly observations.")
    if train.week_ending.iloc[-1] < cutoff:
        print("Note: fitting through actual last available date",
              train.week_ending.iloc[-1].date())

    origin = train.week_ending.iloc[0]
    train["t_week"] = (train.week_ending-origin).dt.days/7.0
    t, y = train.t_week.to_numpy(), train.total_cases.to_numpy()
    fit = fit_wave(t, y)
    B, k, L, t0 = fit["params"]
    fit_cutoff = train.week_ending.iloc[-1]

    future_end = max(wave.week_ending.max(), fit_cutoff) + pd.Timedelta(weeks=forecast_weeks)
    dates_grid = pd.date_range(origin, future_end, freq="7D")
    grid_t = (dates_grid-origin).days/7.0
    curve = wave_logistic(grid_t, *fit["params"])
    lo, hi = band(grid_t, fit["params"], fit["covariance"],
                   fit["residual_sd"], fit["df"], prediction=prediction_band)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig1, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(train.week_ending, train.total_cases, label="Fit observations", zorder=3)
    after_fit = wave[wave.week_ending > fit_cutoff]
    if not after_fit.empty:
        ax.scatter(after_fit.week_ending, after_fit.total_cases,
                   label="Observed after fit cutoff", zorder=3)
    forecast_mask = dates_grid > fit_cutoff
    ax.scatter(dates_grid[forecast_mask], curve[forecast_mask], s=16,
               label="Model extrapolation", zorder=3)
    ax.plot(dates_grid, curve, "--", label="Wave logistic fit")
    ax.fill_between(dates_grid, lo, hi, alpha=.22,
                   label="95% prediction band" if prediction_band
                   else "95% mean confidence band")
    ax.axvline(fit_cutoff, linestyle=":", color="red", label="Fit/forecast cutoff")
    ax.set_title("United States COVID-19 cumulative cases: selected wave")
    ax.set_xlabel("Week ending")
    ax.set_ylabel("Cumulative reported cases")
    ax.grid(alpha=.25)
    ax.legend()
    fig1.tight_layout()
    fig1.savefig(outdir/"us_wave_cumulative_fit.png", dpi=180)

    observed = wave.dropna(subset=["new_cases"])
    derivative = wave_derivative(grid_t, k, L, t0)
    peak_date = origin + pd.Timedelta(weeks=float(t0))
    end_date = None
    if end_threshold_week > 0:
        search = t0 + np.linspace(0, max(1000, 30/k), 100000)
        crossing = np.flatnonzero(wave_derivative(search, k, L, t0)
                                  <= end_threshold_week)
        if crossing.size:
            end_date = origin + pd.Timedelta(weeks=float(search[crossing[0]]))

    fig2, ax2 = plt.subplots(figsize=(11, 6))
    ax2.scatter(observed.week_ending, observed.new_cases, color="red", s=24,
                label="Reported weekly new cases", zorder=3)
    ax2.plot(dates_grid, derivative, color="black",
             label="Logistic derivative (cases/week)")
    ax2.axvline(fit_cutoff, color="red", linestyle="--", label="Fit/forecast cutoff")
    ax2.axvline(peak_date, color="gray", linestyle=":", label="Modeled peak")
    if end_date is not None:
        ax2.axvline(end_date, color="green",
                    label=f"Modeled end (≤{end_threshold_week:g}/week)")
    ax2.set_title("United States COVID-19 weekly new cases: selected wave")
    ax2.set_xlabel("Week ending")
    ax2.set_ylabel("Reported cases per week")
    ax2.grid(alpha=.25)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(outdir/"us_wave_weekly_cases_fit.png", dpi=180)

    print("\nSingle-wave logistic fit (time unit: weeks)")
    print("="*75)
    for name, value in zip(PARAM_NAMES, fit["params"]):
        print(f"{name:>3} = {value:.6g} | SE={fit['se'][name]:.6g} | 95% CI={fit['ci'][name]}")
    print(f"R^2 = {fit['r2']:.6f}")
    print(f"Fit cutoff = {fit_cutoff.date()}")
    print(f"Model peak week/date = {t0:.3f} / {peak_date.date()}")
    if end_date is not None:
        print(f"Model end threshold crossing = {end_date.date()}")
    print("Figures saved:", outdir.resolve())
    plt.show()
    return fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="weekly U.S. cleaned CSV")
    parser.add_argument("--wave-start", required=True)
    parser.add_argument("--wave-end", required=True)
    parser.add_argument("--fit-end", required=True, help="Last date used for fitting")
    parser.add_argument("--forecast-weeks", type=int, default=8)
    parser.add_argument("--outdir", default="figures")
    parser.add_argument("--end-threshold-week", type=float, default=1.0,
                        help="Weekly-case threshold for estimated wave-end marker")
    parser.add_argument("--mean-band", action="store_true",
                        help="Use mean-response confidence band instead of prediction band")
    args = parser.parse_args()
    run(args.csv, args.wave_start, args.wave_end, args.fit_end,
        args.forecast_weeks, args.outdir, args.end_threshold_week,
        prediction_band=not args.mean_band)


if __name__ == "__main__":
    main()
