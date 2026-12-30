"""Look of the figures and format of the numbers in the notebooks."""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#00a383", "#8a8a8a", "#1a1a1a"
BLUES = ["#9cc6f2", "#5fa3e8", "#257de0", "#123f73"]


def setup(decimal="."):
    """Set the style. Returns num(value, decimals), which writes a number, and label(axes, x, y), which names the axes."""
    plt.rcParams.update({
        "figure.figsize": (7, 3.8), "figure.dpi": 110, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": INK, "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e7e7e7", "axes.axisbelow": True,
        "lines.linewidth": 2, "legend.frameon": False})
    ticks = FuncFormatter(lambda v, _: f"{v:g}".replace(".", decimal))

    def num(value, decimals=2):
        return f"{value:,.{decimals}f}".replace(",", " ").replace(".", decimal) if abs(value) >= 1e4 else f"{value:.{decimals}f}".replace(".", decimal)

    def label(axes, x="", y="", numbers="xy"):
        axes.set_xlabel(x)
        axes.set_ylabel(y)
        if "x" in numbers:
            axes.xaxis.set_major_formatter(ticks)
        if "y" in numbers:
            axes.yaxis.set_major_formatter(ticks)

    return num, label
