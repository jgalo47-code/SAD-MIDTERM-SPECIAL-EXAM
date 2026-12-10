"""Create the use case, context and architecture diagrams."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Ellipse, Rectangle

OUT = Path(__file__).parent


def canvas(title):
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set(xlim=(0, 110), ylim=(0, 70))
    ax.axis("off")
    ax.set_title(title, weight="bold")
    return fig, ax


def box(ax, x, y, w, h, text, color="white"):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=color, ec="black"))
    ax.text(x, y, text, ha="center", va="center", fontsize=9)


def actor(ax, x, y, name):
    ax.add_patch(Circle((x, y + 5), 1.5, fill=False))
    for xs, ys in [([x, x], [y + 3.5, y - 1]), ([x - 3, x + 3], [y + 2, y + 2]),
                   ([x, x - 2.5], [y - 1, y - 5]), ([x, x + 2.5], [y - 1, y - 5])]:
        ax.plot(xs, ys, "k", lw=1)
    ax.text(x, y - 6, name, ha="center", va="top", fontsize=9)


def arrow(ax, a, b, label="", offset=(0, 1.5)):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->"))
    ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], label, ha="center", fontsize=8.5)


def use_case():
    fig, ax = canvas("Use Case Diagram")
    ax.add_patch(Rectangle((30, 3), 52, 62, fill=False, lw=1.5))
    ax.text(56, 62, "Smart Mobility Demand Prediction System", ha="center", fontsize=10)
    cases = ["View demand overview", "Predict hourly demand", "Get demand recommendation",
             "Compare model performance", "View data source"]
    for i, name in enumerate(cases):
        y = 55 - i * 11.5
        ax.add_patch(Ellipse((56, y), 34, 8, fc="white", ec="black"))
        ax.text(56, y, name, ha="center", va="center", fontsize=9)
    actor(ax, 12, 36, "Operations Manager\n(primary user)")
    actor(ax, 99, 24, "Systems Analyst")
    for i in (0, 1, 3, 4):
        ax.plot([16, 39], [38, 55 - i * 11.5], "k", lw=.8)
    for i in (3, 4):
        ax.plot([95, 73], [26, 55 - i * 11.5], "k", lw=.8)
    # Every prediction produces a recommendation
    ax.annotate("", xy=(56, 36), xytext=(56, 39.5), arrowprops=dict(arrowstyle="->", ls="--"))
    ax.text(63, 37.2, "«include»", fontsize=8.5, style="italic")
    return fig


def context():
    fig, ax = canvas("Context Diagram")
    ax.add_patch(Circle((55, 35), 13, fc="#E0F2F4", ec="black"))
    ax.text(55, 35, "0\nSmart Mobility\nDemand Prediction\nSystem", ha="center", va="center", fontsize=9.5)
    box(ax, 12, 35, 20, 12, "Operations\nManager")
    box(ax, 98, 35, 20, 12, "UCI Bike Sharing\nRepository")
    arrow(ax, (22, 39), (43, 39), "date, time and\nweather inputs")
    arrow(ax, (43, 31), (22, 31), "predicted rentals,\nrecommendation, metrics", (0, -6))
    arrow(ax, (88, 35), (68, 35), "hour.csv records")
    return fig


def architecture():
    fig, ax = canvas("System Architecture")
    box(ax, 15, 55, 24, 10, "UCI hour.csv\n(data/ folder)")
    box(ax, 55, 55, 28, 10, "data_preprocessing.py\nvalidate, sort, 80/20 split")
    box(ax, 95, 55, 26, 10, "model_training.py\nfit encoder on training data,\ntrain 3 regressors")
    box(ax, 95, 32, 26, 10, "Trained models\n(cached in memory)", "#E0F2F4")
    box(ax, 15, 12, 24, 10, "User")
    box(ax, 55, 12, 28, 10, "Streamlit UI (app.py)\nform and dashboard", "#FFF2CC")
    box(ax, 55, 32, 28, 10, "make_input()\nscale form values")
    box(ax, 95, 12, 26, 10, "Prediction output\ncount + Low/Moderate/High")
    arrow(ax, (27, 55), (41, 55))
    arrow(ax, (69, 55), (82, 55))
    arrow(ax, (95, 50), (95, 37))
    arrow(ax, (27, 12), (41, 12), "inputs")
    arrow(ax, (55, 17), (55, 27))
    arrow(ax, (69, 32), (82, 32), "one row")
    arrow(ax, (95, 27), (95, 17), "predict()", (7, 0))
    arrow(ax, (82, 12), (69, 12), "display")
    return fig


if __name__ == "__main__":
    with PdfPages(OUT / "sad_diagrams.pdf") as pdf:
        for name, make in [("use_case", use_case), ("context", context), ("architecture", architecture)]:
            fig = make()
            pdf.savefig(fig, bbox_inches="tight")
            fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
