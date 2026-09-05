# Electricity consumption forecasting with Prophet

Forecasting 20 years of hourly electricity consumption from the PJM Interconnection grid (eastern US, 25,000 to 60,000 MW), with nested daily, weekly and annual seasonalities plus calendar effects.

![Forecast vs reality, March 2017](docs/prophet-forecast.png)

## Highlights

- **MAPE of 9.7% on the one-year test set** (RMSE about 4,100 MW for an average consumption of 31,000 MW), below the 10% threshold considered excellent in energy forecasting.
- Full exploratory analysis and decomposition into trend, weekly, yearly and daily components.
- **Controlled comparison with and without US holidays**: the gain turns out to be marginal (MAPE 9.70% to 9.63%), measured and documented honestly, with identified improvements (weather as external regressor, gradient boosting).

## Repository layout

| File | Role |
|---|---|
| `energy_prediction_portfolio.ipynb` | The full analysis, from EDA to evaluation |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook energy_prediction_portfolio.ipynb
```

The PJM hourly consumption dataset is publicly available on Kaggle (PJM Hourly Energy Consumption).

## Gallery

| | |
|---|---|
| ![20 years of data](docs/prophet-histo.png) | ![Learned components](docs/prophet-saison.png) |

Part of my [portfolio](https://ugo-roccamatisi.github.io).
