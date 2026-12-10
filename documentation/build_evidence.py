"""Run the test cases on the real trained models; write test_cases.pdf and the README results."""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_preprocessing import load_data, make_input  # noqa: E402
from src.model_training import demand_thresholds, predict_count, recommend, train_and_evaluate  # noqa: E402

df = load_data()
models, table, _ = train_and_evaluate(df)
low, high = demand_thresholds(df)
best = table.iloc[0]["Model"]
model = models[best]


def run(**changes):
    values = dict(year=2012, month=7, hour=17, weekday=3, holiday=False, season=3,
                  weather=1, temp_c=24, humidity=60, wind=12)
    values.update(changes)
    count = predict_count(model, make_input(**values))
    return count, recommend(count, low, high)[0]


peak, night = run(), run(hour=3)
edge = run(month=1, season=1, hour=0, weather=4, temp_c=0, humidity=100, wind=67)
cases = [
    ("TC1 Valid input", "July, Wed 17:00, clear, 24 °C", "Whole number >= 0 with a demand level",
     f"{peak[0]} bikes, {peak[1]}", peak[0] >= 0),
    ("TC2 Boundary input", "00:00, heavy weather, 0 °C, 100% humidity, wind 67", "No error; count not negative",
     f"{edge[0]} bikes, {edge[1]}", edge[0] >= 0),
    ("TC3 Model output", "Same as TC1 but 03:00", "Lower than the 17:00 prediction",
     f"{night[0]} vs {peak[0]} bikes", night[0] < peak[0]),
    ("TC4 Reproducibility", "TC1 entered twice", "Identical result", f"{run()[0]} and {run()[0]}", run() == peak),
]
rows = [[c[0], c[1], c[2], c[3], "PASS" if c[4] else "FAIL"] for c in cases]
head = ["Test case", "Input", "Expected result", "Actual result", "Status"]

import textwrap  # noqa: E402
fig, ax = plt.subplots(figsize=(11.7, 5))
ax.axis("off")
ax.set_title(f"Test Cases (model: {best})", weight="bold")
cells = [[textwrap.fill(str(v), 24) for v in row] for row in rows]
t = ax.table(cellText=cells, colLabels=head, colWidths=[.18, .27, .27, .2, .08], loc="center", cellLoc="left")
t.auto_set_font_size(False)
t.set_fontsize(9)
t.scale(1, 3.2)
fig.savefig(ROOT / "documentation" / "test_cases.pdf", bbox_inches="tight")


def md_table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in body])


metric_rows = [[r.Model, f"{r.MAE:.2f}", f"{r.MSE:,.2f}", f"{r.RMSE:.2f}", f"{r.R2:.3f}"] for r in table.itertuples()]
by_hour = df.groupby("hr").cnt.mean()
by_season = df.groupby("season").cnt.mean()
names = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
top = table.iloc[0]
results = f"""{md_table(["Model", "MAE", "MSE", "RMSE", "R²"], metric_rows)}

**Best model: {best}.** It has the lowest test RMSE ({top.RMSE:.1f} bicycles), with MAE {top.MAE:.1f} and R² {top.R2:.3f} on later, unseen hours. These scores alone do not show that the system is operationally effective; a field trial is needed.

**Findings**
1. Average demand peaks at {by_hour.idxmax():02d}:00 ({by_hour.max():.0f} rentals) and is lowest at {by_hour.idxmin():02d}:00 ({by_hour.min():.0f}), so bicycles should be redistributed before the peak.
2. {names[by_season.idxmax()]} has the highest average ({by_season.max():.0f} per hour) and {names[by_season.idxmin()]} the lowest ({by_season.min():.0f}), so fleet size and maintenance should follow the season.

**Demand thresholds** (33rd and 67th percentiles of training data; not official standards): Low ≤ {low}, Moderate {low + 1}–{high}, High > {high}.

### Test cases

{md_table(head, rows)}"""

readme = ROOT / "README.md"
text = re.sub(r"(<!-- RESULTS -->).*?(<!-- /RESULTS -->)", lambda m: f"{m[1]}\n{results}\n{m[2]}",
              readme.read_text(encoding="utf-8"), flags=re.S)
readme.write_text(text, encoding="utf-8")
print(results)
