# Modeling and Forecasting COVID-19 Dynamics in the United States Using Logistic Growth Models

## Project Information

**Course:** CPSC 375 – Introduction to Data Science  
**Institution:** California State University, Fullerton  
**Semester:** Fall 2026  
**Team:** Troy Chin, Mohammed Khalaf, and Daniel Jobo

## Project Overview

This project investigates historical COVID-19 dynamics in the United States using exploratory data analysis, mathematical modeling, statistical analysis, and forecasting.

The project examines discrete and continuous logistic growth models and applies a generalized logistic (Richards) model to a selected COVID-19 wave. Forecasting performance is evaluated against a naive persistence baseline using chronological training and testing observations.

The objective is to understand both the usefulness and limitations of logistic growth models when applied to real-world epidemiological data.

## Research Objectives

- Import, clean, and validate historical COVID-19 data.
- Analyze weekly reported cases and deaths.
- Identify distinct epidemic waves.
- Compare wave duration, peak intensity, and reported case totals.
- Examine deaths per reported case across epidemic waves.
- Explore discrete and continuous logistic growth models.
- Estimate model parameters using nonlinear least squares.
- Compare forecasting performance against a naive baseline.
- Discuss model limitations and reporting uncertainty.

## Data Source

The project uses historical COVID-19 data from Our World in Data (OWID), based on World Health Organization reporting.

Source: https://ourworldindata.org/coronavirus

The cleaned United States dataset contains:

- 237 weekly observations.
- Dates from January 26, 2020, through August 4, 2024.
- 173 weeks with reported case observations.
- 64 weeks after case reporting stopped.
- Six identified epidemic waves.

Case reporting ended on May 14, 2023. Subsequent frozen cumulative case counts are not interpreted as evidence of zero new infections.

For the deaths-per-case analysis, the project follows the check-in report's stricter cutoff of May 1, 2023, producing 171 comparable weekly observations.

## Mathematical Background

### Discrete Logistic Growth Model

The discrete logistic recurrence is:

$$
P_{n+1}=P_n+rP_n\left(1-\frac{P_n}{K}\right)
$$

Where:

- $P_n$ is the population at time step $n$.
- $r$ is the growth parameter.
- $K$ is the carrying capacity.

The equilibrium points are $P^*=0$ and $P^*=K$.

For positive growth rates, the carrying-capacity equilibrium is locally asymptotically stable when $0<r<2$.

### Continuous Logistic Growth Model

The continuous logistic differential equation is:

$$
\frac{dP}{dt}=rP\left(1-\frac{P}{K}\right)
$$

Its analytical solution is:

$$
P(t)=\frac{K}{1+Ae^{-rt}}
$$

Where:

$$
A=\frac{K-P_0}{P_0}
$$

The equilibrium points are $P^*=0$ and $P^*=K$.

For positive growth rates, the zero equilibrium is unstable and the carrying-capacity equilibrium is asymptotically stable.

The maximum growth rate occurs at $P=K/2$.

### Discrete and Continuous Model Comparison

| Characteristic | Discrete Model | Continuous Model |
|---|---|---|
| Formulation | Difference equation | Differential equation |
| Time | Discrete | Continuous |
| Solution | Iteration | Analytical or numerical |
| Equilibria | Fixed points | Equilibrium solutions |
| Application | Growth simulations | Epidemic-wave modeling |

The discrete recurrence can be interpreted as an explicit Euler discretization of the continuous differential equation with a unit time step.

### Richards Logistic Model

The implemented forecasting notebook uses the generalized logistic model:

$$
C(t)=L\left(1+\nu e^{-r(t-t_m)}\right)^{-1/\nu}
$$

Where:

- $L$ is the estimated upper asymptote.
- $r$ is the estimated growth rate.
- $t_m$ is the peak-time parameter.
- $\nu$ controls the shape and asymmetry of the curve.

The derivative of this curve is fitted directly to weekly reported case incidence.

The fitted upper asymptote is a mathematical model parameter, not a biological limit on the number of possible infections.

## Repository Structure

```text
COVID19-Logistic-Growth-Project/
├── README.md
├── README-completion-notes.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── total_cases.csv
│   ├── total_deaths.csv
│   └── processed/
│       ├── us_covid_clean.csv
│       ├── us_covid_waves.csv
│       ├── us_covid_all_waves.csv
│       ├── fitted_parameters.csv
│       └── waves/
├── notebooks/
│   ├── data_cleaning.ipynb
│   ├── exploratory_data_analysis.ipynb
│   ├── wave_analysis.ipynb
│   ├── deaths_per_case.ipynb
│   └── logistic_model_fitting.ipynb
├── Python/
│   ├── continuous_logistic_model.py
│   ├── discrete_logistic_model.py
│   ├── parameter_estimation.py
│   └── model_evaluation.py
├── figures/
│   └── fig4_deaths_per_case.png
├── results/
│   ├── logistic_model_parameters.csv
│   ├── table2_wave_summary.csv
│   ├── weekly_deaths_per_case.csv
│   ├── model_metrics.csv
│   └── selected_wave_forecast_comparison.csv
└── reports/
    ├── checkin_report.md
    ├── checkin_report.pdf
    └── CPSC_375___Final_Report.pdf
```

## Running the Project in Google Colab

All five notebooks were tested in Google Colab on December 6, 2026.

Open each notebook using the links below, connect to a Python runtime, and select **Runtime > Run all**.

The notebooks include their required setup instructions. Repository cloning and additional dependency installation are handled in the applicable setup cells.

### Recommended Notebook Order

| Step | Notebook | Purpose |
|---|---|---|
| 1 | [Data Cleaning](https://colab.research.google.com/github/troyc03/COVID19-Logistic-Growth-Project/blob/main/notebooks/data_cleaning.ipynb) | Import, validate, and clean the dataset |
| 2 | [Exploratory Data Analysis](https://colab.research.google.com/github/troyc03/COVID19-Logistic-Growth-Project/blob/main/notebooks/exploratory_data_analysis.ipynb) | Examine historical cases and deaths |
| 3 | [Wave Analysis](https://colab.research.google.com/github/troyc03/COVID19-Logistic-Growth-Project/blob/main/notebooks/wave_analysis.ipynb) | Identify waves and prepare wave datasets |
| 4 | [Deaths per Case](https://colab.research.google.com/github/troyc03/COVID19-Logistic-Growth-Project/blob/main/notebooks/deaths_per_case.ipynb) | Compare reported deaths per case |
| 5 | [Logistic Model Fitting](https://colab.research.google.com/github/troyc03/COVID19-Logistic-Growth-Project/blob/main/notebooks/logistic_model_fitting.ipynb) | Fit and evaluate the Richards model |

The processed datasets are included in the repository, allowing notebooks to access previously generated data.

Files generated in a Colab runtime are temporary unless downloaded or explicitly saved.

## Local Installation

Clone the repository:

```bash
git clone https://github.com/troyc03/COVID19-Logistic-Growth-Project.git
cd COVID19-Logistic-Growth-Project
```

Create and activate a virtual environment on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

For local notebook execution, skip the Colab-specific cloning and directory-change setup cells.

Run the wave analysis notebook with the working directory set to `notebooks/` so its relative export paths resolve correctly.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming and analysis |
| NumPy | Numerical calculations |
| Pandas | Data manipulation and cleaning |
| SciPy | Optimization and peak detection |
| Matplotlib | Statistical visualizations |
| Lets-Plot | Exploratory visualizations |
| Scikit-learn | Evaluation metrics |
| Jupyter Notebook | Interactive analysis |
| Google Colab | Reproducible notebook execution |
| GitHub | Version control and collaboration |

## Methodology

### 1. Data Preparation

Raw cumulative case and death datasets are converted into a tidy weekly format. The United States observations are extracted, and weekly new cases and deaths are calculated.

Reporting flags distinguish available case observations from weeks after reporting stopped.

### 2. Exploratory Data Analysis

Historical case and death trends are visualized to understand the timing, intensity, and progression of COVID-19 waves.

### 3. Wave Identification

A centered four-week rolling average is used to smooth weekly reported case counts.

Peaks and intervening valleys identify six epidemic waves. The final combined wave dataset assigns each week to exactly one wave.

The original standalone wave summary uses inclusive boundary intervals. Table 2 uses the corrected non-overlapping assignments from the combined dataset to avoid counting boundary weeks twice.

### 4. Deaths-per-Case Analysis

Weekly reported deaths are divided by weekly reported cases for eligible observations before May 2023.

Wave-level ratios are calculated using total reported deaths divided by total reported cases over the same eligible weeks.

The results are presented through box plots and summary statistics.

### 5. Logistic Model Fitting

The Richards model is fitted to weekly reported case incidence for Wave 3, covering July 4 through November 7, 2021.

The selected wave contains 19 observations:

- 16 chronological training observations.
- 3 chronological holdout observations.

The model parameters are estimated using nonlinear least squares.

### 6. Forecast Evaluation

The naive persistence baseline predicts that future weekly case counts will equal the last observed training value.

Both models are evaluated against the same holdout observations.

The supplemental evaluation module also supports rolling-origin forecasts at one-, two-, and four-week horizons. These experiments are separate from the selected-wave results reported below.

## Results

### Deaths per Reported Case

| Wave | Eligible Weeks | Deaths per 100 Reported Cases |
|---|---:|---:|
| 1 | 34 | 3.049 |
| 2 | 41 | 1.501 |
| 3 | 19 | 1.179 |
| 4 | 21 | 0.677 |
| 5 | 30 | 0.492 |
| 6 | 26 | 0.905 |

Wave 1 had the highest case-weighted ratio, while Wave 5 had the lowest.

Wave 6 includes only its eligible reporting period for this comparison.

### Figure 4: Weekly Deaths per Reported Case

![Deaths per reported case by wave](figures/fig4_deaths_per_case.png)

Full numerical results are available in:

- [Table 2 wave summary](results/table2_wave_summary.csv)
- [Weekly deaths-per-case data](results/weekly_deaths_per_case.csv)

### Model Evaluation Metrics

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Richards | 145,658 | 160,202 | -404.757 |
| Naive persistence | 67,257 | 67,726 | -71.517 |

Both models were evaluated on three holdout observations.

The naive baseline achieved lower prediction errors than the Richards model on this selected holdout period.

Although the Richards model describes the overall historical wave well, its strong historical fit does not guarantee accurate forecasts.

The small holdout sample and limited variation among observed holdout values contribute to unstable R² estimates.

Full results:

- [Table 4 model metrics](results/model_metrics.csv)
- [Actual and predicted case counts](results/selected_wave_forecast_comparison.csv)

## Reproducing the Model Evaluation

From the repository root, run:

```bash
python Python/model_evaluation.py
```

The evaluation script regenerates the selected-wave comparison and model metrics.

It also generates supplementary rolling-origin prediction and metric CSV files for additional analysis.

## Limitations

- Reported cases depend on testing and surveillance availability.
- Changes in vaccination, variants, behavior, and treatment can affect epidemic trends.
- Weekly deaths and cases may represent different groups of individuals because of reporting delays.
- Deaths per reported case is not an individual infection-fatality estimate.
- Retrospective wave boundaries are not equivalent to real-time wave detection.
- A single logistic curve cannot adequately describe the entire multi-wave pandemic.
- Strong historical model fit does not guarantee reliable future forecasting.
- The selected three-week holdout is too small to support broad conclusions about forecasting performance.

## Project Verification

All five notebooks were successfully executed in Google Colab.

The deaths-per-case notebook reproduced the expected wave statistics and intermediate CSV outputs.

The logistic model fitting notebook reproduced the selected-wave MAE, RMSE, and R² values.

The repository contains the source datasets, processed data, analysis notebooks, Python modules, visualizations, and model evaluation results.

## References

1. Our World in Data. Coronavirus Pandemic (COVID-19). https://ourworldindata.org/coronavirus
2. World Health Organization. COVID-19 Dashboard. https://data.who.int/dashboards/covid19
3. Verhulst, P. F. (1838). Notice sur la loi que la population suit dans son accroissement.
4. SciPy Documentation. https://docs.scipy.org/doc/scipy/
5. Pandas Documentation. https://pandas.pydata.org/docs/
6. Scikit-learn Documentation. https://scikit-learn.org/stable/

## Academic Purpose

This project was developed for CPSC 375 at California State University, Fullerton.

The analysis is intended for educational and research purposes and is not a clinical or operational public-health forecasting service.
