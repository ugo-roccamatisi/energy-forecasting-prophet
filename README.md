# Electricity consumption forecasting with Prophet

Is Prophet a good forecaster of electricity demand? This project forecasts the hourly consumption of the PJM East grid (eastern US, 2002 to 2018), first with Prophet alone, then against simple baselines, to find out what its error really means and where it comes from.

**Article (in French, 5 pages): [report/article_electricity.pdf](report/article_electricity.pdf)**

![Average working day in January and July, observed and forecast](docs/daily-profiles.png)

## Results

**Years ahead.** Only the calendar is known. Training up to 1 January 2016, test up to August 2018.

| Method | Mean error (MAPE) | RMSE (MW) |
|---|---|---|
| Last year repeated | 11.67% | 4,981 |
| Prophet, default settings | 9.70% | 4,081 |
| LightGBM | 9.46% | 3,946 |
| Table of averages (hour, day type, season) | 9.25% | 3,830 |
| Linear regression | 8.89% | 3,783 |
| **Prophet, holidays and seasonal daily profiles** | **8.39%** | **3,642** |

- **With default settings, Prophet does no better than a table of averages.** It uses the same daily shape all year, while demand has two peaks in winter and a single one in summer.
- **One change fixes it**: a daily profile per season brings the error from 9.70% to 8.39%.
- **The lead over a linear regression is not significant.** Over 2012 to 2017, forecast year by year, the two are level (8.0% and 8.1%). In 2011, Prophet's trend goes wrong (10.4% against 6.4%).

**Day ahead.** The previous days are known, and the next 24 hours are forecast at midnight.

| Method | Mean error (MAPE) |
|---|---|
| Same hour, day before | 7.03% |
| Prophet with seasonal profiles, corrected by its error of the day before | 6.09% |
| LightGBM | 3.63% |
| **Linear regression on the previous days** | **3.57%** |

No weather data is used, which is the main limit of the study.

![Day-ahead forecasts: a week in July 2017 and error by hour](docs/day-ahead.png)

## Repository layout

| File | Role |
|---|---|
| `energy_prediction_portfolio.ipynb` | The original analysis with Prophet, from exploration to evaluation |
| `load_forecast_study.py` | The comparison behind the article |
| `report/article_electricity.pdf` | The article (in French) |

## Run it

```bash
pip install -r requirements.txt
python load_forecast_study.py            # the two tables above, about 10 minutes
python load_forecast_study.py --years    # each year from 2011 to 2017 as well
```

The data is not included. Download `PJME_hourly.csv` from [Hourly Energy Consumption on Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) and place it at the root of the repository.

Part of my [portfolio](https://ugo-roccamatisi.github.io).
