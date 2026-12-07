"""Evaluate the main-branch Richards model against a naive persistence forecast.

The selected-wave model and split reproduce notebooks/logistic_model_fitting.ipynb
from main snapshot 3506bc0693cfe1599672aa9fb31e32fcd7de1519. The forecast target
is weekly NEW reported cases (incidence), not cumulative cases. An additional
rolling-origin experiment tests the planned 1-, 2-, and 4-week horizons on the
last four reported weeks of each retrospective wave. That experiment is separate
from the selected-wave result in the existing final report.

Run from the repository root: python Python/model_evaluation.py
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HORIZONS = (1, 2, 4)


def evaluate_predictions(actual, predicted):
    """Return MAE, MSE, RMSE, MAPE and R² for matched observations."""
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or y.size == 0:
        raise ValueError("Expected equal, nonempty, one-dimensional arrays.")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("All observations and predictions must be finite.")
    errors = y - p
    mse = float(np.mean(errors ** 2))
    denominator = float(np.sum((y - y.mean()) ** 2))
    nonzero = y != 0
    return {"MAE": float(np.mean(np.abs(errors))), "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "MAPE_percent": float(np.mean(np.abs(errors[nonzero] / y[nonzero])) * 100)
            if nonzero.any() else np.nan,
            "R2": float(1 - np.sum(errors ** 2) / denominator)
            if len(y) > 1 and denominator > 0 else np.nan}


def naive_baseline(last_observed, horizon):
    """Predict the last available incidence value at every future step."""
    if not np.isfinite(last_observed) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("Need a finite last observation and positive integer horizon.")
    return np.full(horizon, float(last_observed))


def richards_incidence(t, L, r, t_mid, nu):
    """Derivative of Richards cumulative curve, as in the main notebook."""
    t = np.asarray(t, float)
    z = np.clip(-r * (t - t_mid), -50, 50)
    exp_z = np.exp(z)
    return L * r * exp_z * (1.0 + nu * exp_z) ** (-1.0 / nu - 1.0)


def fit_richards_incidence(t, y_inc):
    """Reproduce the model notebook's fitting procedure, on training data only."""
    t, y_inc = np.asarray(t, float), np.asarray(y_inc, float)
    if len(t) < 6:
        raise ValueError("Need at least six training observations.")
    L0 = max(float(y_inc.sum()), 1.0) * 1.25
    tm0 = float(t[np.argmax(y_inc)])
    p0 = [L0, 0.4, tm0, 0.5]
    bounds = ([y_inc.sum() * 0.5, 1e-4, float(t.min()), 0.01],
              [L0 * 10, 5.0, float(t.max() + 5), 5.0])
    return curve_fit(richards_incidence, t, y_inc, p0=p0, bounds=bounds,
                     maxfev=100_000)


def load_reported_data(path):
    """Use real, chronological, case-reported observations only."""
    data = pd.read_csv(path, parse_dates=["week_ending"]).sort_values("week_ending")
    if data.week_ending.duplicated().any():
        raise ValueError("Duplicate observation dates.")
    data = data.loc[data.cases_reported.astype(str).str.lower().isin(["true", "1"])].copy()
    data["new_cases"] = pd.to_numeric(data.new_cases, errors="raise")
    if not np.isfinite(data.new_cases).all() or (data.new_cases < 0).any():
        raise ValueError("Resolve missing or negative case observations before fitting.")
    return data


def predictions_for_origin(wave, origin, targets):
    """Fit once at a forecast origin; evaluate only later observed target dates."""
    wave = wave.reset_index(drop=True)
    y = wave.new_cases.to_numpy(float)
    t = np.arange(len(y), dtype=float)
    if any(target <= origin for target in targets):
        raise ValueError("Forecast targets must follow the training cutoff.")
    params, _ = fit_richards_incidence(t[:origin + 1], y[:origin + 1])
    records = []
    for target in targets:
        horizon = target - origin
        origin_date = wave.week_ending.iloc[origin]
        target_date = wave.week_ending.iloc[target]
        if (target_date - origin_date).days != 7 * horizon:
            raise ValueError("Forecast dates are not consecutive weekly observations.")
        records.append({"wave": int(wave.wave.iloc[0]),
                        "origin_date": origin_date.date(), "target_date": target_date.date(),
                        "horizon_weeks": horizon, "training_weeks": origin + 1,
                        "actual": y[target],
                        "richards_prediction": float(richards_incidence(t[target], *params)),
                        "baseline_prediction": naive_baseline(y[origin], horizon)[-1]})
    return records


def compare_models(predictions):
    """Both models are evaluated against the identical observed targets."""
    return pd.DataFrame([{"model": name, "n": len(predictions),
                          **evaluate_predictions(predictions.actual, predictions[column])}
                         for name, column in [("Richards", "richards_prediction"),
                                              ("Naive persistence", "baseline_prediction")]])


def selected_wave_comparison(data):
    """Reproduce main's exact date interval and actual three-week holdout."""
    wave = data.loc[data.week_ending.between("2021-07-04", "2021-11-07")].copy()
    if wave.wave.nunique() != 1 or len(wave) != 19:
        raise ValueError("Expected the original 19-week selected wave; review changed data.")
    split = len(wave) - min(4, max(1, len(wave) // 5))
    predictions = pd.DataFrame(predictions_for_origin(wave, split - 1, range(split, len(wave))))
    return predictions, compare_models(predictions)


def rolling_comparison(data):
    """Supplemental experiment with matched targets across 1/2/4-week horizons.

    The last four reported weeks of each retrospectively defined wave are the
    targets. Refit at each origin using observations only through that origin.
    The known wave labels are retrospective; this is not a live wave detector.
    """
    records = []
    for _, wave in data.groupby("wave", sort=True):
        wave = wave.sort_values("week_ending").reset_index(drop=True)
        for target in range(len(wave) - 4, len(wave)):
            for horizon in HORIZONS:
                records.extend(predictions_for_origin(wave, target - horizon, [target]))
    predictions = pd.DataFrame(records)
    metrics = []
    for horizon, group in predictions.groupby("horizon_weeks"):
        pooled = compare_models(group).assign(scope="pooled", wave="all", horizon_weeks=horizon)
        metrics.append(pooled)
        for wave_id, wave in group.groupby("wave"):
            metrics.append(compare_models(wave).assign(scope="wave", wave=wave_id, horizon_weeks=horizon))
    return predictions, pd.concat(metrics, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    data = load_reported_data(args.root / "data/processed/us_covid_all_waves.csv")
    out = args.root / "results"
    out.mkdir(exist_ok=True)
    predictions, metrics = selected_wave_comparison(data)
    predictions.to_csv(out / "selected_wave_forecast_comparison.csv", index=False)
    metrics.to_csv(out / "model_metrics.csv", index=False)
    print("Selected-wave holdout (weekly incidence):\n", metrics.to_string(index=False))
    predictions, metrics = rolling_comparison(data)
    predictions.to_csv(out / "rolling_incidence_predictions.csv", index=False)
    metrics.to_csv(out / "rolling_incidence_metrics.csv", index=False)
    print("\nSupplemental rolling-origin evaluation:\n", metrics.loc[metrics.scope == "pooled"].to_string(index=False))


if __name__ == "__main__":
    main()
