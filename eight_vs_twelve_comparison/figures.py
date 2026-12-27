"""Draw the channel budgets, feature matrices, and archive comparison."""

import pathlib
from typing import Any

import matplotlib
import matplotlib.axes
import matplotlib.backends.backend_agg
import matplotlib.figure

from eight_vs_twelve_comparison import comparison_data as data

_DPI = 180
_WIDTH = 1152
_HEIGHT = 720
_LEFT = 40
_RIGHT = _WIDTH - _LEFT
_INK = "#152C42"
_MUTED = "#455D72"
_LINE = "#CFDBE4"
_PALE = "#EDF3F8"
_BLUE = "#206BC4"
_TEAL = "#00796D"
_AMBER = "#F1AD36"
_SLATE = "#99B4D1"
_NAVY = "#354E71"
_GB = 1_000_000_000
_Axes = matplotlib.axes.Axes
_Figure = matplotlib.figure.Figure


def _label(
    ax: _Axes, x: float, y: float, text: str, size: float = 12, **style: Any
) -> None:
    """Set the center line of the text at y points from the top."""
    ax.text(x, y, text, fontsize=size, va="center", **style)


def _page(number: int, title: str, subtitle: str) -> tuple[_Figure, _Axes]:
    """Use a common page grid in points to align the four figures."""
    figure = _Figure(figsize=(_WIDTH / 72, _HEIGHT / 72), dpi=_DPI)
    matplotlib.backends.backend_agg.FigureCanvasAgg(figure)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, _WIDTH), ylim=(_HEIGHT, 0))
    ax.set_axis_off()
    _label(ax, _LEFT, 43, title, 26, weight="bold")
    _label(ax, _LEFT, 80, subtitle, 14, color=_MUTED)
    _label(
        ax,
        _RIGHT,
        43,
        f"CONDITIONAL LSTM     /     0{number}",
        11,
        color=_BLUE,
        ha="right",
        weight="bold",
    )
    ax.hlines(106, _LEFT, _RIGHT, color=_LINE, lw=1)
    return figure, ax


def _key(
    ax: _Axes, x: float, y: float, color: str, label: str, **style: Any
) -> None:
    """Draw a legend key with the same fill as the data."""
    ax.barh(y, 17, 12, left=x, color=color, **style)
    _label(ax, x + 25, y, label, 11.5)


def _budget_row(
    ax: _Axes, y: int, name: str, budget: dict[str, int], scale: float
) -> None:
    """Draw the four consecutive input blocks at one common scale."""
    _label(ax, _LEFT, y - 8, name, 14, weight="bold")
    _label(
        ax, _LEFT, y + 11, f"{budget['conditions']} conditions", color=_MUTED
    )
    minerals = budget["minerals"]
    left = 216.0
    for count, color in (
        (budget["scalars"], _BLUE),
        (minerals, _TEAL),
        (minerals, _NAVY),
        (1, _AMBER),
    ):
        width = count * scale
        ax.barh(y, width, 37, left=left, color=color)
        _label(
            ax,
            left + width / 2,
            y,
            str(count),
            13,
            ha="center",
            weight="bold",
            color=_INK if color == _AMBER else "white",
        )
        left += width
    _label(ax, left + 12, y, f"{budget['inputs']} inputs", 13, weight="bold")


def _scalar_panel(ax: _Axes) -> None:
    """List S scalar keys in three groups in O(S) time and space."""
    old, new = len(data.V2.scalar_features), len(data.V4.scalar_features)
    _label(ax, _LEFT, 430, f"Scalar keys     {old} → {new}", 17, weight="bold")
    groups = data.scalar_diff()
    for x, end, title, names, color in (
        (_LEFT, 588, "Kept", groups["kept"], _BLUE),
        (622, 868, "Removed in v4", groups["removed"], _NAVY),
        (902, _RIGHT, "Added in v4", groups["added"], _TEAL),
    ):
        ax.hlines(462, x, end, color=color, lw=2)
        _label(
            ax,
            x,
            486,
            f"{title} ({len(names)})",
            14,
            weight="bold",
            color=color,
        )
        for i, name in enumerate(names):
            column, row = divmod(i, 6)
            _label(ax, x + 188 * column, 519 + 27 * row, name, 12.5)


def _schema(report: data.Comparison) -> _Figure:
    """Compare F features and R rocks in O(F + R) time and O(F) space."""
    old, new = data.channel_budget(data.V2), data.channel_budget(data.V4)
    extra = new["minerals"] - old["minerals"]
    fewer = old["scalars"] - new["scalars"]
    figure, ax = _page(
        1,
        "Model inputs and outputs",
        f"{extra} new minerals add {2 * extra} channels. The model uses "
        f"{fewer} fewer scalars. Time adds one input to each model.",
    )
    shared, total = report.shared_count, len(report.rocks)
    metrics = (
        (40, f"{shared} → {total}", "rocks"),
        (280, f"{old['inputs']} → {new['inputs']}", "model inputs"),
        (567, str(new["outputs"]), "outputs unchanged"),
        (844, "100%", "mol/kgw in v4"),
    )
    for x, value, label in metrics:
        _label(ax, x, 144, value, 23, color=_BLUE, weight="bold")
        _label(ax, x, 171, label, 13, color=_MUTED)
    ax.hlines(195, _LEFT, _RIGHT, color=_LINE)
    for x, color, label in (
        (216, _BLUE, "Scalars"),
        (368, _TEAL, "Mineral moles"),
        (571, _NAVY, "Mineral areas"),
        (765, _AMBER, "Time"),
    ):
        _key(ax, x, 221, color, label)
    scale = 791 / max(old["inputs"], new["inputs"])
    _budget_row(ax, 262, f"v2  ({shared} rocks)", old, scale)
    _budget_row(ax, 318, f"v4  ({total} rocks)", new, scale)
    _label(ax, _LEFT, 370, "Outputs", 14, weight="bold")
    _label(ax, 216, 370, f"{new['linear']} linear + {new['log1p']} log1p", 14)
    note = "Both models use the same output channels."
    _label(ax, 458, 370, note, 13, color=_MUTED)
    ax.hlines(399, _LEFT, _RIGHT, color=_LINE)
    _scalar_panel(ax)
    return figure


_MATRIX_X = 224
_ROW_STEP = 31
_ROW_GAP = 13


def _row_y(index: int, shared: int) -> int:
    """Align the tiles, row labels, bars, and table entries."""
    return 288 + index * _ROW_STEP + (index >= shared) * _ROW_GAP


def _matrix_labels(
    ax: _Axes, report: data.Comparison, names: tuple[str, ...], step: float
) -> None:
    """Label R rocks and F columns in O(R + F) time and space."""
    shared = report.shared_count
    for i, name in enumerate(names):
        ax.text(
            _MATRIX_X + (i + 0.5) * step,
            264,
            name,
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=10.5,
        )
    for i, row in enumerate(report.rocks):
        _label(ax, 63, _row_y(i, shared), row.rock.replace("_", " "), 12)
    total = len(report.rocks)
    for first, last, title, color in (
        (0, shared - 1, f"{shared} shared v2/v4 rocks", _BLUE),
        (shared, total - 1, f"{total - shared} new v4 field rocks", _TEAL),
    ):
        start, end = _row_y(first, shared), _row_y(last, shared)
        ax.vlines(51, start - 14, end + 14, color=color, lw=2)
        _label(
            ax,
            33,
            (start + end) / 2,
            title,
            10,
            ha="center",
            rotation=90,
            color=color,
            weight="bold",
        )
    ax.hlines(_row_y(shared, shared) - 22, 56, _RIGHT, color=_LINE)


def _tiles(ax: _Axes, y: int, step: float, colors: list[str]) -> None:
    """Draw F cells in O(F) time and space."""
    ax.barh(
        [y] * len(colors),
        step,
        _ROW_STEP,
        left=[_MATRIX_X + i * step for i in range(len(colors))],
        color=colors,
        edgecolor="white",
        linewidth=1.5,
    )


def _minerals(report: data.Comparison) -> _Figure:
    """Draw the R by M mineral matrix in O(R*M) time and space."""
    common = data.V2.mineral_vocab
    old = set(common)
    added = tuple(name for name in data.V4.mineral_vocab if name not in old)
    figure, ax = _page(
        2,
        "Mineral coverage by rock",
        "Colored tiles show minerals in the sampled v4 inputs. "
        "Each mineral has one channel for moles and one for area.",
    )
    step = 30
    split = _MATRIX_X + len(common) * step
    _key(ax, _MATRIX_X, 132, _BLUE, f"{len(common)} shared v2/v4 minerals")
    _key(ax, split, 132, _TEAL, f"{len(added)} new v4 minerals")
    _key(ax, 966, 132, _PALE, "Absent")
    _matrix_labels(ax, report, common + added, step)
    _label(ax, 964, 253, "Sampled minerals", 12, weight="bold")
    shared = report.shared_count
    for i, row in enumerate(report.rocks):
        y = _row_y(i, shared)
        present = set(row.minerals)
        colors = [
            (_BLUE if name in old else _TEAL) if name in present else _PALE
            for name in common + added
        ]
        _tiles(ax, y, step, colors)
        width = 15 * len(present)
        ax.barh(y, width, 15, left=965, color=_NAVY)
        _label(ax, 974 + width, y, str(len(present)), weight="bold")
    ax.vlines(
        split, 273, _row_y(len(report.rocks) - 1, shared) + 15, color=_INK, lw=1
    )
    _label(
        ax,
        _LEFT,
        691,
        "Source   /   v4 archive audit. Each column represents one mineral.",
        color=_MUTED,
    )
    return figure


def _unit_row(ax: _Axes, y: int, rock: data.Rock) -> None:
    """Show solution units before conversion and the v4 H2 source."""
    units = {None: "—", "mg_L": "mg/L", "mol_kgw": "mol/kgw"}
    old = rock.v2_input_units
    _label(
        ax,
        814,
        y,
        units[old],
        ha="center",
        color=_BLUE if old == "mg_L" else _MUTED,
        weight="bold" if old == "mg_L" else "normal",
    )
    _label(ax, 909, y, units[rock.v4_input_units], ha="center")
    source = (
        f"YAML  {rock.v4_h2_default}"
        if rock.v4_h2_default is not None
        else f"File  {rock.h2_source.removeprefix('input_file_')}"
    )
    _label(ax, 982, y, source)


def _scalar_legend(ax: _Axes, report: data.Comparison) -> None:
    """Show a common H2 value for R rocks in O(R) time and space.

    Args:
        ax: The scalar matrix axes.
        report: The archive records and their H2 sources.
    """
    defaults = {
        r.v4_h2_default for r in report.rocks if r.v4_h2_default is not None
    }
    label = (
        f"YAML default (H₂ = {next(iter(defaults)):g})"
        if len(defaults) == 1
        else "YAML default (H₂)"
    )
    _key(ax, _LEFT, 132, _BLUE, "In input file")
    _key(ax, 224, 132, _AMBER, label)
    _key(ax, 473, 132, _PALE, "Optional ion zero-filled")
    _label(ax, 802, 132, "—   No v2 dataset", 11.5)


def _scalars(report: data.Comparison) -> _Figure:
    """Draw the R by S scalar matrix in O(R*S) time and space."""
    shared = report.shared_count
    count = len(report.rocks)
    mg = sum(r.v2_input_units == "mg_L" for r in report.rocks)
    figure, ax = _page(
        3,
        "Scalar coverage and solution units",
        f"Input units in v2    {shared - mg} mol/kgw  +  {mg} mg/L"
        f"              Input units in v4    {count}/{count} mol/kgw",
    )
    _scalar_legend(ax, report)
    names = data.V4.scalar_features
    step = 26
    _matrix_labels(ax, report, names, step)
    _label(ax, 814, 252, "v2 units", weight="bold", ha="center")
    _label(ax, 909, 252, "v4 units", weight="bold", ha="center")
    _label(ax, 982, 252, "v4 H₂ source", weight="bold")
    ax.hlines(271, 772, _RIGHT, color=_LINE)
    for i, rock in enumerate(report.rocks):
        y = _row_y(i, shared)
        present = set(rock.file_scalars)
        colors = [
            _BLUE if key in present else _AMBER if key == "H2" else _PALE
            for key in names
        ]
        _tiles(ax, y, step, colors)
        _unit_row(ax, y, rock)
    _label(
        ax,
        _LEFT,
        691,
        "Source   /   Model settings and sampled v4 inputs. "
        "The v2 loader converts mg/L to mol/kgw before training.",
        color=_MUTED,
    )
    return figure


def _run_bars(ax: _Axes, y: int, rock: data.Rock, scale: float) -> None:
    """Show the matched run counts. Mark estimates with hatching and text."""
    estimated = rock.matched_runs_kind != "confirmed"
    if rock.v2_matched_runs is not None:
        width = rock.v2_matched_runs * scale
        ax.barh(y - 7, width, 11, left=209, color=_SLATE)
        _label(ax, 216 + width, y - 7, f"{rock.v2_matched_runs:,}", 10.5)
        y += 7
    width = rock.matched_runs * scale
    color = _TEAL if rock.group == "new_v4_field" else _BLUE
    ax.barh(
        y,
        width,
        11,
        left=209,
        color=color,
        linewidth=0,
        edgecolor="white",
        hatch="////" if estimated else None,
    )
    suffix = " est." if estimated else ""
    _label(
        ax,
        216 + width,
        y,
        f"{rock.matched_runs:,}{suffix}",
        10.5,
        weight="bold",
        color=color,
    )


def _size_bars(ax: _Axes, y: int, rock: data.Rock, scale: float) -> None:
    """Show the two archive sizes on one decimal GB scale."""
    for offset, size, color in (
        (-7, rock.compressed_bytes, _TEAL),
        (7, rock.uncompressed_bytes, _NAVY),
    ):
        width = size * scale
        ax.barh(y + offset, width, 11, left=722, color=color)
        _label(ax, 729 + width, y + offset, f"{size / _GB:.2f}", 10.5)


def _scale_header(ax: _Axes, report: data.Comparison, estimate: bool) -> None:
    """Add totals and their count sources in O(R) time and O(1) space."""
    totals = report.totals
    mark = "≈" if estimate else ""
    _label(ax, _LEFT, 135, "Matched runs", 17, weight="bold")
    _label(
        ax,
        206,
        135,
        f"v2   {totals['v2_matched']:,}    v4   {mark}{totals['v4_matched']:,}",
        16,
        weight="bold",
        color=_BLUE,
    )
    _key(ax, _LEFT, 166, _SLATE, "v2")
    _key(ax, 108, 166, _BLUE, "v4 regenerated")
    if estimate:
        _key(
            ax,
            277,
            166,
            _TEAL,
            "v4 (est. from 10k − failed, pending cache)",
            hatch="////",
            edgecolor="white",
            lw=0,
        )
    else:
        _key(ax, 277, 166, _TEAL, "v4 field rocks (confirmed)")
    _label(ax, 722, 135, "v4 Drive archives", 17, weight="bold")
    _key(ax, 722, 166, _TEAL, f"{totals['compressed_bytes'] / _GB:.2f} GB zip")
    _key(
        ax, 893, 166, _NAVY, f"{totals['uncompressed_bytes'] / _GB:.2f} GB raw"
    )
    ax.hlines(187, _LEFT, _RIGHT, color=_LINE)


def _scale(report: data.Comparison) -> _Figure:
    """Plot R paired counts and sizes in O(R) time and space."""
    rows = report.rocks
    mica = next((r for r in rows if r.rock == "Mica_schist"), None)
    old = mica.v2_matched_runs if mica else None
    subtitle = (
        f"Mica schist    {old:,} → {mica.matched_runs:,} matched runs"
        f"    ({mica.matched_runs / old:.1f}× the v2 count)."
        if mica and old
        else "Each pair uses the same rock and the same scale."
    )
    figure, ax = _page(4, "Dataset balance and archive size", subtitle)
    estimate = report.has_estimates
    _scale_header(ax, report, estimate)
    shared = report.shared_count
    run_scale = 372 / max(
        max(r.matched_runs, r.v2_matched_runs or 0) for r in rows
    )
    size_scale = 343 / max(r.uncompressed_bytes for r in rows)
    for i, rock in enumerate(rows):
        y = 211 + i * 38 + (i >= shared) * 12
        if rock == mica:
            ax.axhspan(y - 18, y + 18, color=_PALE, zorder=0)
        if i == shared:
            ax.hlines(y - 25, _LEFT, _RIGHT, color=_LINE)
        weight = "bold" if rock == mica else "normal"
        _label(ax, _LEFT, y, rock.rock.replace("_", " "), 12, weight=weight)
        _run_bars(ax, y, rock, run_scale)
        _size_bars(ax, y, rock, size_scale)
    ax.vlines(689, 121, 660, color=_LINE)
    ax.hlines(665, _LEFT, _RIGHT, color=_LINE)
    totals = report.totals
    note = f"v4   /   {totals['v4_confirmed']:,} confirmed"
    if estimate:
        note += (
            f"  +  ≈{totals['v4_estimated']:,} estimated from field archives"
        )
    _label(ax, _LEFT, 690, note, color=_MUTED)
    _label(
        ax, 722, 690, "Confirmed sizes in GB (1 GB = 10⁹ bytes)", color=_MUTED
    )
    return figure


_PLOTS = (
    ("1_schema_and_channel_budget.png", _schema),
    ("2_mineral_vocabulary_matrix.png", _minerals),
    ("3_scalar_contract_and_units.png", _scalars),
    ("4_dataset_scale_and_balance.png", _scale),
)
FIGURE_NAMES = tuple(name for name, _ in _PLOTS)


def save_figures(report: data.Comparison, output_dir: pathlib.Path) -> None:
    """Draw all four PNG files at 180 dpi.

    For R rocks and F features, time and space are O(R*F) at fixed size.

    Args:
        report: Validated archive rows and totals.
        output_dir: The existing destination directory.

    Raises:
        OSError: A file cannot be written.
    """
    style = {
        "font.family": "DejaVu Sans",
        "text.color": _INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
    with matplotlib.rc_context(style):
        for name, draw in _PLOTS:
            figure = draw(report)
            figure.savefig(output_dir / name, dpi=_DPI)
