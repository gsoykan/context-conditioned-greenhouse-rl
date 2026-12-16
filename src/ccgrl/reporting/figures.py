"""The paper's figures as PDF, drawn from the numbers of :func:`ccgrl.analysis.numbers` (results)
and from the protocol and experiment configurations (methods). Every plotted value comes from those;
what is set here is layout: sizes, axis ranges and ticks, colours, markers and the order of series.

Sizes follow the journal's two-column layout (one column 3.45 in, full width 7.1 in). Colours:
Paul Tol's high- and medium-contrast palette, distinct under colour-vision deficiency and in
greyscale print. The conditioned and the estimated policy share the blue family, because the
estimated policy is the conditioned network given an estimate; the blind policy takes the ochre and
the history policy the dark green. The model-based controllers take one grey ramp, told apart by
dash style, darkest for the parameter-matched MPC.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from lettuce_greenhouse_gym import MODEL_COEFFS, ParameterSet
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.typing import RcKeyType
from numpy.typing import ArrayLike, NDArray

from .. import experiments
from ..analysis.statistics import t_interval as _interval
from ..context.providers import pool_provider
from ..protocol import load_contexts, load_weather
from .tables import SYMBOL

Numbers = Mapping[str, Any]

COLUMN, WIDE = 3.45, 7.1
"""One column and the full text width of the journal's layout, in inches."""

STYLE: dict[RcKeyType, Any] = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "pdf.fonttype": 42,
}

COLOUR = {
    "blind": "#DDAA33",
    "history": "#117733",
    "conditioned": "#004488",
    "estimated": "#6699CC",
    "nominal_mpc": "#A0A0A0",
    "scenario_mpc": "#777777",
    "matched_mpc": "#222222",
    "estimated_mpc": "#555555",
}
DASH = {
    "nominal_mpc": (0, (3, 2)),
    "scenario_mpc": (0, (4, 1.5, 1, 1.5)),
    "matched_mpc": (0, (1, 1.5)),
    "estimated_mpc": (0, (5, 1.5, 1, 1.5, 1, 1.5)),
}
BAND = "#e6e6e6"
SYMBOL_OF = {
    "blind": r"$\pi_{\mathrm{blind}}$",
    "history": r"$\pi_{\mathrm{hist}}$",
    "conditioned": r"$\pi_{\mathrm{cond}}$",
    "estimated": r"$\pi_{\mathrm{est}}$",
}
"""The policies' symbols, as the paper defines them."""


JITTER_SEED = 0
"""Seed of the horizontal jitter of the seed dots, so that a figure is drawn the same every time."""


@contextmanager
def _style() -> Iterator[None]:
    """The paper's style, and a seeded jitter: seaborn jitters strip plots with NumPy's global
    random state, which is seeded here and restored afterwards."""
    state = np.random.get_state()
    np.random.seed(JITTER_SEED)
    try:
        with mpl.rc_context(STYLE):
            yield
    finally:
        np.random.set_state(state)


def _save(fig: Figure, path: Path) -> None:
    """Write ``fig`` without a creation date, so the same records give the same file."""
    fig.savefig(path, metadata={"CreationDate": None})


def t_interval(values: ArrayLike) -> tuple[float, float]:
    """The 95 % t-interval of the mean over training seeds, as seaborn's ``errorbar``."""
    g = _interval(values)
    return float(g["lo"]), float(g["hi"])


def _ylabel(metric: str) -> str:
    return "return" if metric == "return" else "profit (EUR m$^{-2}$)"


# --- results ---------------------------------------------------------------------------------------


def regime(d: Numbers, path: Path) -> None:
    """Per regime, the training seeds of the blind and the conditioned policy as a light strip and
    their mean with its 95 % t-interval as a point; two panels, return and profit."""
    import pandas as pd
    import seaborn as sns

    policies = d["regime"]["heat_transfer_cover"]["policies"]
    rows = [
        {"metric": metric, "regime": label, "policy": SYMBOL_OF[policy], "seed": seed, "value": v}
        for metric in ("return", "profit")
        for regime_, label in (("per_season", "fixed"), ("per_step", "resampled"))
        for policy in ("blind", "conditioned")
        for seed, v in policies[f"{regime_}/{policy}"]["per_seed"][metric].items()
    ]
    df = pd.DataFrame(rows)
    palette = {SYMBOL_OF[p]: COLOUR[p] for p in ("blind", "conditioned")}
    with _style():
        fig = Figure(figsize=(COLUMN, 1.9), layout="constrained")
        axes = fig.subplots(1, 2)
        for ax, metric in zip(axes, ("return", "profit"), strict=True):
            sub = df[df.metric == metric]
            _strip_and_points(sns, sub, ax, x="regime", hue="policy", palette=palette)
            ax.set_title(metric, pad=3)
            ax.set_xlabel("")
            ax.set_ylabel(_ylabel(metric))
            ax.margins(y=0.15)
            ax.get_legend().remove()
        axes[1].legend(
            frameon=False,
            loc="lower right",
            handlelength=1.2,
            handletextpad=0.4,
            borderaxespad=0.2,
        )
        _save(fig, path)


def _strip_and_points(
    sns: Any,
    data: Any,
    ax: Axes,
    *,
    x: str,
    hue: str,
    palette: Mapping[str, str],
    order: Sequence[str] | None = None,
) -> None:
    """Seeds as a jittered strip and the mean with its t-interval as a point, dodged by ``hue``."""
    common = {"x": x, "y": "value", "hue": hue, "palette": palette, "ax": ax}
    if order is not None:
        common |= {"order": order, "hue_order": order}
    sns.stripplot(
        data,
        dodge=True,
        jitter=0.05,
        size=2.6,
        alpha=0.6,
        linewidth=0,
        legend=False,
        zorder=1,
        **common,
    )
    sns.pointplot(
        data,
        dodge=0.62,
        linestyle="none",
        errorbar=t_interval,
        capsize=0.08,
        err_kws={"linewidth": 1.1},
        markersize=4.5,
        zorder=3,
        **common,
    )


def inferred_context(d: Numbers, path: Path) -> None:
    """Return, profit and band penalty of every controller against the cover coefficient: learned
    policies as lines with a band for the 95 % t-interval over the training seeds, model-based
    controllers as dashed lines; the training range shaded."""
    import pandas as pd
    import seaborn as sns

    profile = d["inferred_context"]["profile"]
    lo, hi = profile["training_range"]
    learned = ("blind", "history", "conditioned")
    model = (
        ("nominal_mpc", "nominal MPC"),
        ("scenario_mpc", "scenario MPC"),
        ("matched_mpc", "matched MPC"),
    )
    rows = [
        {"value": float(v), "policy": SYMBOL_OF[p], "seed": seed, "metric": metric, "y": y}
        for p in learned
        for v, point in profile["controllers"][p].items()
        for metric in ("return", "profit", "penalty")
        for seed, y in point["per_seed"][metric].items()
    ]
    df = pd.DataFrame(rows)
    # Inside the training range the evaluated values alternate between the training values and the
    # interpolation midpoints, starting and ending on a training value. The values are keyed to four
    # decimals, hence the tolerance at the ends of the range.
    inside = sorted(v for v in df.value.unique() if lo - 1e-3 <= v <= hi + 1e-3)
    trained = inside[::2]
    if not np.allclose(np.diff(trained), np.diff(trained)[0], atol=2e-4):
        raise ValueError(f"expected evenly spaced training values, got {trained}")
    palette = {SYMBOL_OF[p]: COLOUR[p] for p in learned}
    with _style():
        fig = Figure(figsize=(WIDE, 2.5), layout="constrained")
        axes = fig.subplots(1, 3)
        panels = (
            ("return", "return"),
            ("profit", "profit (EUR m$^{-2}$)"),
            ("penalty", "band penalty"),
        )
        for ax, (metric, ylabel) in zip(axes, panels, strict=True):
            ax.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
            sns.lineplot(
                df[df.metric == metric],
                x="value",
                y="y",
                hue="policy",
                palette=palette,
                errorbar=t_interval,
                err_kws={"alpha": 0.18, "lw": 0},
                lw=1.3,
                ax=ax,
                legend=(metric == "return"),
                zorder=3,
            )
            for key, label in model:
                points = profile["controllers"][key]
                xs = sorted(float(v) for v in points)
                ax.plot(
                    xs,
                    [points[f"{x:.4f}"][metric] for x in xs],
                    ls=DASH[key],
                    color=COLOUR[key],
                    lw=1.2,
                    label=label,
                    zorder=2,
                )
            ax.vlines(  # short ticks rising from the axis, apart from the axis's own ticks
                trained,
                0.0,
                0.035,
                transform=ax.get_xaxis_transform(),
                color="0.2",
                lw=0.8,
                zorder=5,
            )
            ax.set_xlabel("")
            ax.set_ylabel(ylabel)
        fig.supxlabel("cover heat-transfer coefficient (W m$^{-2}$ K$^{-1}$)", fontsize=8)
        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].get_legend().remove()
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=6,
            frameon=False,
            handlelength=2.8,
            columnspacing=1.4,
        )
        _save(fig, path)


def screen(d: Numbers, path: Path) -> None:
    """Each coefficient's controller-mismatch loss against the rule's threshold (left) and its
    realised conditioned-minus-blind return gap with the 95 % t-interval (right); rows sorted by
    the screen, filled markers for the coefficients the threshold was set on."""
    rows = sorted(d["screen"]["rows"], key=lambda r: r["screens"]["mismatch_loss"])
    set_on = set(experiments.get("screen").config["threshold_set_on"])
    y = np.arange(len(rows))
    blue = COLOUR["conditioned"]
    with _style():
        fig = Figure(figsize=(COLUMN, 2.1), layout="constrained")
        ax1, ax2 = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1, 1.25]})
        for i, r in enumerate(rows):
            face = blue if r["coefficient"] in set_on else "white"
            style = {"ms": 4.5, "color": blue, "mfc": face, "mec": blue}
            ax1.plot(r["screens"]["mismatch_loss"], i, lw=0, marker="o", **style)
            g = r["return"]
            ax2.errorbar(
                g["mean"],
                i,
                xerr=[[g["mean"] - g["lo"]], [g["hi"] - g["mean"]]],
                fmt="o",
                capsize=0,
                lw=1.1,
                **style,
            )
        ax1.axvline(d["screen"]["threshold"], color="0.3", lw=0.8, ls=":")
        ax1.set_xlim(-0.02, 0.3)
        ax1.set_xlabel("screen $S_c$")
        ax2.axvline(0, color="0.45", lw=0.6, zorder=1)
        ax2.set_xlabel("realised $\\Delta$ return")
        ax1.set_yticks(y)
        ax1.set_yticklabels([SYMBOL[r["coefficient"]] for r in rows])
        ax1.set_ylim(-0.6, len(rows) - 0.4)
        for ax in (ax1, ax2):
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        _save(fig, path)


def learning_curves(curves: Numbers, path: Path) -> None:
    """The validation return of the copy saved during training, mean over the training seeds with
    its 95 % t-interval, one panel per regime. The first copy, whose return lies far below the
    axis, is left out so that the later course stays readable."""
    panels = (
        ("per_season", "fixed within the season", ("blind", "history", "conditioned")),
        ("per_step", "resampled every step", ("blind", "conditioned")),
    )
    with _style():
        fig = Figure(figsize=(COLUMN, 1.95), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        handles = {}
        for ax, (regime_, title, policies) in zip(axes, panels, strict=True):
            for policy in policies:
                curve = curves["curves"][f"{regime_}/{policy}"]
                steps = np.asarray(curve["steps"], dtype=float)[1:] / 1000.0
                per_seed = curve["per_seed"]
                values = np.asarray([per_seed[s] for s in sorted(per_seed)])[:, 1:]
                bounds = np.asarray([t_interval(values[:, k]) for k in range(values.shape[1])])
                ax.fill_between(
                    steps, bounds[:, 0], bounds[:, 1], color=COLOUR[policy], alpha=0.18, lw=0
                )
                (handles[policy],) = ax.plot(
                    steps, values.mean(axis=0), color=COLOUR[policy], lw=1.3, marker="o", ms=2.2
                )
            ax.set_title(title, fontsize=8)
            ax.set_xlim(30, 197)
            ax.set_xticks([38.4, 96, 153.6, 192])
            ax.set_xticklabels(["38", "96", "154", "192"])
            ax.axhline(0, color="0.45", lw=0.6, zorder=1)
        axes[0].set_ylabel("validation return")
        fig.supxlabel("environment steps (thousands)", fontsize=8)
        order = ("blind", "history", "conditioned")
        fig.legend(
            [handles[p] for p in order],
            [SYMBOL_OF[p] for p in order],
            loc="outside upper center",
            ncol=3,
            frameon=False,
            handlelength=2.2,
            columnspacing=1.4,
        )
        _save(fig, path)


# --- methods ---------------------------------------------------------------------------------------

PROTOCOL_COEFFICIENT = "heat_transfer_cover"
PROTOCOL_STEPS = 48
"""The first day of a season, in control steps of 30 min."""
PROTOCOL_SEED = 3
"""Illustrative draws, not a replayed season; any seed shows the same contrast."""


def _draws(per_step: bool) -> NDArray[np.float64]:
    """The coefficient over the first steps of one season, as the training provider draws it."""
    name = PROTOCOL_COEFFICIENT
    provider = pool_provider(ParameterSet.from_defaults(MODEL_COEFFS), name, per_step=per_step)
    rng = np.random.default_rng(PROTOCOL_SEED)
    current = provider.sample(rng)
    values = [current.get(name)]
    for k in range(1, PROTOCOL_STEPS):
        current = provider.step(rng, k, current) or current
        values.append(current.get(name))
    return np.asarray(values)


def protocol(path: Path) -> None:
    """(a) The two regimes over the first day of a season, (b) the training values and the
    interpolation and extrapolation sets, (c) the training, validation and test weather years.

    The colours are the policies' (ochre, green, blue): in (a) the two regimes, in (b) the three
    evaluation sets, in (c) pale tints of them, so that the weather years weigh less than (a) and
    (b). Filled markers are values used in training and open markers values held out. The nominal
    value takes the nominal MPC's dashed grey."""
    name = PROTOCOL_COEFFICIENT
    contexts, weather = load_contexts(), load_weather()
    sets = contexts.evaluation_sets(name)
    lo, hi = contexts.training_range(name)
    grid = contexts.grid(name)
    nominal = contexts[name].nominal
    ochre, green, blue = COLOUR["blind"], COLOUR["history"], COLOUR["conditioned"]
    shade = "#F0F0F0"
    years = {"training": "#F5EBCF", "validation": "#DFEDE2", "test": "#DCE7F2"}
    unit = "W m$^{-2}$ K$^{-1}$"
    with _style():
        fig = Figure(figsize=(COLUMN, 3.3), layout="constrained")
        axes = fig.subplots(3, 1, gridspec_kw={"height_ratios": [1.45, 0.85, 0.36]})
        span = (grid.min() - 0.25, grid.max() + 0.25)  # the same coefficient span in (a) and (b)

        ax = axes[0]
        edges = np.repeat(np.arange(PROTOCOL_STEPS + 1) * 0.5, 2)[1:-1]
        ax.axhspan(lo, hi, color=shade, lw=0, zorder=0)
        ax.plot(edges, np.repeat(_draws(True), 2), color=blue, lw=0.8, zorder=2)
        ax.plot(edges, np.repeat(_draws(False), 2), color=ochre, lw=1.8, zorder=3)
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 6))
        ax.set_ylim(*span)
        ax.set_yticks([4, 6, 8])
        ax.set_xlabel("time in the season (h)")
        ax.set_ylabel(f"{SYMBOL[name]} ({unit})")
        ax.set_title("(a) regime", loc="left", pad=14)
        ax.legend(
            [Line2D([], [], color=ochre, lw=1.8), Line2D([], [], color=blue, lw=0.8)],
            ["fixed within the season", "resampled every step"],
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            borderaxespad=0,
            borderpad=0,
            ncol=2,
            frameon=False,
            handlelength=2.2,
            columnspacing=1.4,
        )

        ax = axes[1]
        ax.axvspan(lo, hi, color=shade, lw=0, zorder=0)
        marker = {"marker": "o", "ls": "none", "ms": 3.2, "mew": 0.8}
        rows = [
            ("training", sets["in_distribution"], {**marker, "color": ochre}),
            ("interpolation", sets["interpolation"], {**marker, "color": green, "mfc": "white"}),
            (
                "extrapolation",
                np.concatenate([sets["lower_tail"], sets["upper_tail"]]),
                {**marker, "color": blue, "mfc": "white"},
            ),
        ]
        for k, (_, values, style) in enumerate(rows):
            ax.plot(values, np.full(values.size, -k), zorder=3, **style)
        ax.plot(  # the line stops below its label
            [nominal, nominal],
            [-2.55, 0.3],
            color=COLOUR["nominal_mpc"],
            lw=1.2,
            ls=DASH["nominal_mpc"],
            zorder=1,
        )
        ax.text(
            nominal,
            0.55,
            "nominal",
            color=COLOUR["scenario_mpc"],
            fontsize=6.5,
            ha="center",
            va="bottom",
        )
        ax.set_yticks([0, -1, -2], [r[0] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-2.55, 1.05)
        ax.set_xlim(*span)
        ax.set_xlabel(f"{SYMBOL[name]} ({unit})")
        ax.set_title("(b) evaluation sets", loc="left", pad=3)

        ax = axes[2]
        roles = (
            ("training", weather.training_years),
            ("validation", weather.validation_years),
            ("test", weather.test_years),
        )
        for label, role_years in roles:
            x0, x1 = min(role_years) - 0.5, max(role_years) + 0.5
            ax.add_patch(
                Rectangle((x0, 0), x1 - x0, 1, facecolor=years[label], edgecolor="white", lw=1.2)
            )
            ax.text(
                (x0 + x1) / 2, 0.5, label, ha="center", va="center", fontsize=7, color="#222222"
            )
        first, last = min(weather.training_years), max(weather.test_years)
        ax.set_xlim(first - 0.5, last + 0.5)
        ax.set_ylim(0, 1)
        ax.set_xticks(range(first, last + 1), [f"{y}" for y in range(first, last + 1)], fontsize=7)
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.set_title("(c) weather years", loc="left", pad=3)
        _save(fig, path)


RESULTS: dict[str, Callable[[Numbers, Path], None]] = {
    "regime": regime,
    "inferred_context": inferred_context,
    "screen": screen,
}
"""The results figures drawn from the test-year numbers, by file name."""


def write_figures(test: Numbers, curves: Numbers | None, out_dir: str | Path) -> list[Path]:
    """Draw every figure into ``out_dir`` as ``<name>.pdf``; the learning curves only when
    ``curves`` (from :func:`ccgrl.analysis.learning_curves`) is given. Returns the paths drawn."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in RESULTS.items():
        path = out / f"{name}.pdf"
        draw(test, path)
        paths.append(path)
    if curves is not None:
        path = out / "learning_curves.pdf"
        learning_curves(curves, path)
        paths.append(path)
    path = out / "protocol.pdf"
    protocol(path)
    paths.append(path)
    return paths
