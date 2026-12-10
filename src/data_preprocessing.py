"""Load, validate and split the UCI Bike Sharing hourly data."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "hour.csv"
PAGE_URL = "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset"
ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

TARGET = "cnt"
CATEGORICAL = ["season", "mnth", "hr", "weekday", "weathersit"]
NUMERIC = ["yr", "holiday", "workingday", "temp", "hum", "windspeed"]
FEATURES = CATEGORICAL + NUMERIC
EXCLUDED = {
    "instant": "record identifier",
    "casual": "part of cnt (target leakage)",
    "registered": "part of cnt (target leakage)",
    "dteday": "used only to order records by time",
    "atemp": "nearly duplicates temp",
}

# Scaling used in hour.csv, as described in the Readme.txt shipped with the dataset
TEMP_MAX, HUM_MAX, WIND_MAX = 41.0, 100.0, 67.0

# Season codes follow the dates in the data (code 1 starts in late December)
SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER = {1: "Clear / partly cloudy", 2: "Mist / cloudy",
           3: "Light rain or snow", 4: "Heavy rain, ice or fog"}
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


def load_data() -> pd.DataFrame:
    """Read data/hour.csv; download it from the official UCI ZIP if it is missing."""
    if not DATA_PATH.exists():
        with urllib.request.urlopen(ZIP_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        DATA_PATH.parent.mkdir(exist_ok=True)
        DATA_PATH.write_bytes(archive.read("hour.csv"))
    df = pd.read_csv(DATA_PATH, parse_dates=["dteday"])
    missing = set(FEATURES + [TARGET, "dteday"]) - set(df.columns)
    if missing:
        raise ValueError(f"hour.csv is missing columns: {sorted(missing)}")
    return df.sort_values(["dteday", "hr"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, train_share: float = 0.8):
    """Earlier 80% trains the models; the later 20% tests them. No shuffling."""
    cut = int(len(df) * train_share)
    return df.iloc[:cut], df.iloc[cut:]


def make_input(year, month, hour, weekday, holiday, season, weather,
               temp_c, humidity, wind) -> pd.DataFrame:
    """Turn form values (real units) into one row with the model's feature scale."""
    workingday = int(weekday not in (0, 6) and not holiday)
    row = {
        "season": season, "mnth": month, "hr": hour, "weekday": weekday,
        "weathersit": weather, "yr": year - 2011, "holiday": int(holiday),
        "workingday": workingday, "temp": temp_c / TEMP_MAX,
        "hum": humidity / HUM_MAX, "windspeed": wind / WIND_MAX,
    }
    return pd.DataFrame([row])[FEATURES]
