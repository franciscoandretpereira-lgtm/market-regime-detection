# Market Regime Detection & Volatility Dynamics

## 1. Overview

This project investigates the application of machine learning and statistical volatility models to financial market regime detection.

Using daily historical data from the SPDR S&P 500 ETF (SPY), the objective is to identify distinct market regimes, analyse their statistical and financial characteristics, and investigate whether regime information can improve the understanding and prediction of future market risk.

The project combines unsupervised machine learning techniques with traditional econometric volatility models.

## 2. Research Questions

The research focuses on the following questions:

1. Can unsupervised machine learning identify distinct market regimes from financial time-series data?
2. How many regimes provide the most meaningful representation of market behaviour?
3. How persistent are the identified regimes, and how frequently do transitions occur?
4. Do different regimes exhibit significantly different return distributions, volatility and downside risk?
5. Does incorporating conditional volatility estimates from GARCH models improve regime identification?
6. Do identified regimes provide useful information about future volatility and market risk?

## 3. Methodology

The research will be developed through the following stages:

### Data Collection & Exploratory Analysis
- Historical daily SPY prices.
- Logarithmic return calculation.
- Statistical analysis of return distributions.
- Investigation of volatility clustering and extreme observations.

### Feature Engineering
Construction of financial features, including:
- Historical returns and momentum.
- Rolling realised volatility.
- Downside volatility.
- Rolling maximum drawdown.
- Rolling skewness and kurtosis.

### Volatility Modelling
- GARCH(1,1) with Student-t innovations.
- Estimation of conditional volatility.
- Investigation of the relationship between conditional volatility and market regimes.

### Market Regime Detection
Comparison of three unsupervised learning approaches:
- K-Means Clustering.
- Gaussian Mixture Models (GMM).
- Hidden Markov Models (HMM).

### Model Integration & Evaluation
- Integration of GARCH conditional volatility into regime detection.
- Regime transition and persistence analysis.
- Statistical and financial comparison of identified regimes.
- Out-of-sample evaluation of future volatility information.

## 4. Data

The project uses daily historical SPY price data.

| Parameter | Description |
|---|---|
| Asset | SPY |
| Frequency | Daily |
| Initial period | 2000–2026 |
| Price data | Adjusted closing prices |
| Return calculation | Logarithmic returns |

The dataset will be processed using Python, with appropriate safeguards against missing data, look-ahead bias and information leakage.

## 5. Technology Stack

- Python
- NumPy
- Pandas
- Matplotlib / Seaborn
- Scikit-learn
- Statsmodels
- ARCH
- hmmlearn

## 6. Project Structure

```text
market-regime-research/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│
├── tests/
│
├── README.md
└── requirements.txt
```

## 7. Research Standards

The project aims to follow rigorous quantitative research practices:

- Chronological training, validation and test splits.
- Prevention of look-ahead bias and data leakage.
- Consistent feature scaling and preprocessing.
- Out-of-sample evaluation.
- Comparison against simple statistical baselines.
- Documentation of assumptions, limitations and unsuccessful experiments.


## 8. Current Status

The project is currently in the **Market Regime Detection phase**.

### Completed
- Historical SPY data collection and exploratory data analysis.
- Financial feature engineering, including rolling volatility, downside risk and drawdown measures.
- GARCH(1,1) modelling with Student-t innovations.
- AR(1)-GARCH modelling and residual diagnostics.
- Initial investigation of volatility persistence and model adequacy.

### In Progress
- K-Means market regime identification.
- Gaussian Mixture Model (GMM) implementation.
- Model comparison and regime interpretation.

### Planned
- Hidden Markov Models (HMM).
- Integration of conditional volatility estimates into regime detection.
- Regime transition and persistence analysis.
- Out-of-sample evaluation and robustness testing.

The project is actively being developed, with an emphasis on statistical rigour, reproducibility and practical quantitative research.

## 9. Disclaimer

This project is for educational and quantitative research purposes only. It does not constitute investment advice or a recommendation to trade any financial instrument.
