# Electricity consumption forecasting with Prophet

Forecasting hourly electricity consumption on the PJM East grid (eastern US, 14,500 to 62,000 MW) from more than 16 years of data (2002 to 2018), with nested daily, weekly and annual seasonalities plus calendar effects.

![Forecast vs reality, March 2017](docs/prophet-forecast.png)

## Highlights

- **MAPE of 9.7% on the test period** (January 2016 to August 2018, 22,679 hours never seen in training), with an RMSE of about 4,100 MW for an average consumption of 31,000 MW.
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
| ![2002 to 2018: training data and forecast](docs/prophet-histo.png) | ![Learned components](docs/prophet-saison.png) |

Part of my [portfolio](https://ugo-roccamatisi.github.io).
