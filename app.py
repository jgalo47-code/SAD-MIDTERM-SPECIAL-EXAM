"""Smart Mobility Demand Prediction and Decision Support System.  Run: streamlit run app.py"""
import calendar

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_preprocessing import (EXCLUDED, FEATURES, PAGE_URL, SEASONS, TARGET, WEATHER,
                                    WEEKDAYS, ZIP_URL, chronological_split, load_data, make_input)
from src.model_training import demand_thresholds, predict_count, recommend, train_and_evaluate

st.set_page_config(page_title="Smart Mobility Demand", page_icon="🚲", layout="wide")


@st.cache_data(show_spinner="Loading hour.csv...")
def get_data():
    return load_data()


@st.cache_resource(show_spinner="Training models...")
def get_models():
    return train_and_evaluate(get_data())


def bar_chart(series, title, xlabel):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar([str(i) for i in series.index], series.values, color="#2E7D8C")
    ax.set(title=title, xlabel=xlabel, ylabel="Average rentals per hour")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


try:
    df = get_data()
except Exception as error:
    st.error(f"Could not load the dataset: {error}\n\nDownload {ZIP_URL} and put hour.csv in the data/ folder.")
    st.stop()

models, metrics, predictions = get_models()
low, high = demand_thresholds(df)
best = metrics.iloc[0]["Model"]

st.title("Smart Mobility Demand Prediction and Decision Support System")
page = st.sidebar.radio("Navigate", ["Overview", "Predict Demand", "Model Evaluation", "About / Data Source"])

if page == "Overview":
    a, b, c, d = st.columns(4)
    a.metric("Hourly records", f"{len(df):,}")
    b.metric("Average rentals per hour", f"{df[TARGET].mean():.1f}")
    c.metric("Peak hourly rentals", f"{df[TARGET].max():,}")
    d.metric("Years covered", f"{df.dteday.min():%Y}–{df.dteday.max():%Y}")

    by_hour = df.groupby("hr")[TARGET].mean()
    by_season = df.groupby("season")[TARGET].mean().rename(index=SEASONS)
    by_weather = df.groupby("weathersit")[TARGET].mean()
    left, right = st.columns(2)
    with left:
        bar_chart(by_hour, "Average rentals by hour", "Hour of day")
        bar_chart(by_weather, "Average rentals by weather situation", "Weather code (see About)")
    with right:
        bar_chart(by_season, "Average rentals by season", "Season")
        st.subheader("Findings for management")
        st.markdown(
            f"1. **Time of day matters.** Average demand peaks at {by_hour.idxmax():02d}:00 "
            f"({by_hour.max():.0f} per hour) and is lowest at {by_hour.idxmin():02d}:00 ({by_hour.min():.0f}). "
            "Redistribute bicycles before the peak.\n"
            f"2. **Season matters.** {by_season.idxmax()} averages {by_season.max():.0f} rentals per hour against "
            f"{by_season.min():.0f} in {by_season.idxmin()}. Plan fleet size and maintenance by season.")

    with st.expander("Data inspection: columns, data types and missing values"):
        st.write(f"{df.shape[0]:,} records and {df.shape[1]} columns")
        st.dataframe(pd.DataFrame({"Data type": df.dtypes.astype(str), "Missing values": df.isna().sum()}))
        st.dataframe(df.head(10))

elif page == "Predict Demand":
    st.subheader("Enter the conditions for one hour")
    with st.form("predict"):
        a, b, c = st.columns(3)
        model_name = a.selectbox("Model", list(metrics["Model"]), help="Listed from lowest test RMSE")
        year = a.selectbox("Year pattern", [2012, 2011], help="The data covers only 2011 and 2012")
        season = a.selectbox("Season", list(SEASONS), index=2, format_func=SEASONS.get)
        month = a.selectbox("Month", range(1, 13), index=6, format_func=lambda m: calendar.month_name[m])
        hour = b.slider("Hour of day", 0, 23, 17)
        weekday = b.selectbox("Weekday", range(7), index=3, format_func=lambda i: WEEKDAYS[i])
        holiday = b.checkbox("Public holiday")
        weather = b.selectbox("Weather situation", list(WEATHER), format_func=WEATHER.get)
        temp_c = c.slider("Temperature (°C)", 0.0, 41.0, 24.0, 0.5)
        humidity = c.slider("Humidity (%)", 0, 100, 60)
        wind = c.slider("Wind speed (dataset units)", 0.0, 67.0, 12.0, 0.5)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        typical = df.loc[df.mnth == month, "season"].unique()
        if season not in typical:
            st.warning("This season and month do not occur together in the data, so treat the result with caution.")
        row = make_input(year, month, hour, weekday, holiday, season, weather, temp_c, humidity, wind)
        count = predict_count(models[model_name], row)
        level, advice = recommend(count, low, high)
        error = metrics.set_index("Model").loc[model_name, "MAE"]
        st.metric("Predicted rentals in this hour", f"{count:,} bicycles")
        {"LOW": st.info, "MODERATE": st.warning, "HIGH": st.error}[level](f"**{level} demand.** {advice}")
        st.caption(f"{model_name}. Typical test error (MAE): about {error:.0f} bicycles. "
                   f"Thresholds: Low ≤ {low}, Moderate {low + 1}–{high}, High > {high}. They are the 33rd and 67th "
                   "percentiles of training data, not official operational standards.")

elif page == "Model Evaluation":
    train, test = chronological_split(df)
    st.write(f"**Chronological 80/20 split.** Training: {len(train):,} records "
             f"({train.dteday.min():%d %b %Y} to {train.dteday.max():%d %b %Y}). Testing: {len(test):,} records "
             f"({test.dteday.min():%d %b %Y} to {test.dteday.max():%d %b %Y}).")
    st.dataframe(metrics.style.format({"MAE": "{:.2f}", "MSE": "{:,.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}"}),
                 hide_index=True)
    top = metrics.iloc[0]
    st.success(f"**{best}** has the lowest test RMSE ({top.RMSE:.1f} bicycles), with MAE {top.MAE:.1f} and "
               f"R² {top.R2:.3f}. It is selected because it had the smallest errors on later, unseen hours. "
               "These scores do not prove the system is operationally effective; that needs a field trial.")
    chosen = st.selectbox("Actual vs predicted for", list(metrics["Model"]))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(test[TARGET].values[-168:], label="Actual")
    ax.plot(predictions[chosen][-168:], label="Predicted")
    ax.set(title="Last 168 hourly records of the test period", xlabel="Record", ylabel="Rentals")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

else:
    st.subheader("Data source")
    st.markdown(f"UCI Machine Learning Repository, [Bike Sharing Dataset]({PAGE_URL}), file `hour.csv` "
                "(Fanaee-T, H. and Gama, J., 2013). License: CC BY 4.0.")
    st.markdown(f"**Target:** `{TARGET}` (total rentals per hour)")
    st.markdown("**Model features:** " + ", ".join(f"`{f}`" for f in FEATURES))
    st.markdown("**Excluded:** " + "; ".join(f"`{k}` ({v})" for k, v in EXCLUDED.items()))
    st.markdown("**Weather codes:** " + "; ".join(f"{k} = {v}" for k, v in WEATHER.items()))
    st.markdown("**Assumptions:** temperature is divided by 41, humidity by 100 and wind speed by 67, as in the "
                "dataset's Readme.txt. Weather values entered in the form are treated as forecasts available "
                "before the hour. Season code 1 is labelled Winter because it begins in late December.")
