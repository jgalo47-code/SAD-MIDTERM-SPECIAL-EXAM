# Smart Mobility Demand Prediction and Decision Support System

A Streamlit dashboard that predicts hourly bicycle rentals and turns the prediction into an operational recommendation.

## Setup and run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
On first run the app downloads `hour.csv` from UCI into `data/`. Offline: download the ZIP below and copy `hour.csv` into `data/`.

## Dataset
- UCI Bike Sharing Dataset, hourly file `hour.csv`: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- Direct ZIP: https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip
- Citation: Fanaee-T, H. and Gama, J. (2013). License: CC BY 4.0.

## 1. Problem analysis and requirements
**Problem and objective.** The city transportation office decides bicycle availability from historical summaries and manual estimates, which causes shortages in busy periods and idle bicycles in quiet ones. The system aims to estimate hourly rental demand and recommend an action so staff can plan ahead.

| Stakeholder | Information need |
|---|---|
| Operations manager | Expected demand for a given hour, to set bicycle availability |
| Rebalancing / maintenance staff | Which hours are high or low demand, to schedule moves and servicing |
| City transportation planner | Seasonal and weather patterns, for fleet planning |
| Commuters (indirect) | Bicycles available at busy hours |

**Functional requirements**
1. The system shall load `hour.csv` and display summary statistics and charts.
2. The system shall accept season, month, hour, weekday, weather, temperature, humidity and wind speed.
3. The system shall predict the hourly rental count with a trained model and never show a negative value.
4. The system shall compare models using MAE, MSE, RMSE and R².
5. The system shall classify the prediction as Low, Moderate or High demand and show the thresholds.
6. The system shall show the data source, target and features.

**Non-functional requirements**
- Usability: a user can get a prediction from one form without writing code.
- Performance: after the first training run, a prediction appears within about 2 seconds.
- Reliability: the same inputs give the same output (fixed random seed).
- Maintainability: preprocessing, training and interface are in separate files.

| Input | Process | Output |
|---|---|---|
| Date, time and weather conditions | Scaling, encoding, trained regression model | Predicted rentals, demand level, recommendation |

## 2. Features and algorithms
- **Target:** `cnt`
- **Features:** `season, mnth, hr, weekday, weathersit, yr, holiday, workingday, temp, hum, windspeed`
- **Excluded:** `instant` (identifier), `casual` and `registered` (they add up to `cnt`, which is leakage), `dteday` (ordering only), `atemp` (nearly duplicates `temp`)
- **Algorithms:** Linear Regression (baseline), Decision Tree, Random Forest
- **Split:** chronological 80/20; preprocessing is fitted on the training data only
- **Assumptions:** weather values are forecasts known before the hour; temperature, humidity and wind are scaled by 41, 100 and 67; `workingday` is derived from weekday and holiday

## 3. Results, findings and test cases
<!-- RESULTS -->
Run `python documentation/build_evidence.py` to fill this section from the trained models.
<!-- /RESULTS -->

## 4. SAD diagrams
![Use case](documentation/use_case.png)
![Context diagram](documentation/context.png)
![Architecture](documentation/architecture.png)

## 5. Limitations and future work
- The data covers only 2011 and 2012 in one city (Washington, D.C.), so current or local demand may differ.
- It predicts the system-wide total, not demand per station, and does not know about events or road closures.
- **Future improvement:** retrain on recent station-level data and connect a live weather forecast.

## Screenshots
See `documentation/screenshots/`.

## References
Streamlit, scikit-learn, pandas and Matplotlib official documentation.
