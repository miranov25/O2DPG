"""
Style management for dfdraw.

Supports:
- Predefined styles (default, publication, presentation)
- Custom style dictionaries
- JSON save/load for persistence
- Mapping to matplotlib rcParams
"""

import json
import copy
import math
import numbers

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional, Union

# =============================================================================
# Default Style Definition
# =============================================================================

DEFAULT_STYLE: Dict[str, Any] = {
    # Figure
    "figure.figsize": (8, 6),
    "figure.dpi": 100,
    "figure.facecolor": "white",
    
    # Fonts
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    
    # Grid
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    
    # Scatter
    "scatter.alpha": 0.7,
    "scatter.edgecolors": "black",
    "scatter.linewidths": 0.5,
    "scatter.size": 50,
    # Phase 13.38.DF — scatter error bars (xerr/yerr) — CP1-4 NaN policy
    "scatter.error_capsize": 2,
    "scatter.error_elinewidth": 1.0,
    "scatter.error_ecolor": None,  # None = inherit from line color
    # Phase 13.39.DF — 2D profile (z:y:x → pcolormesh)
    "profile2d.cmap": "viridis",
    "profile2d.colorbar": True,
    "profile2d.min_entries": 0,
    
    # Histogram
    "hist.bins": 50,
    "hist.alpha": 0.7,
    "hist.histtype": "stepfilled",
    "hist.edgecolor": "black",
    "hist.linewidth": 1.0,
    # Phase 13.37.DF: Poisson error-bar overlay styling for hist_errors=True.
    # error_capsize: cap length in points (matplotlib default 0 → invisible).
    # error_elinewidth: error bar line width (matplotlib default 1.0).
    "hist.error_capsize": 2,
    "hist.error_elinewidth": 1.0,
    
    # Profile
    "profile.marker": "o",
    "profile.markersize": 6,
    "profile.capsize": 3,
    # Cap size for SEM/STD error bars on profile() central line. Independent of
    # quantile.error_bars.capsize (which controls quantile-derived asymmetric bars).

    # Phase 13.28.DF FIX1: autorange.* style keys (AD-73 / AD-77).
    # These were referenced by plots/_autorange.py and plots/profile.py + plots/histogram.py
    # but never registered in DEFAULT_STYLE, which made `set_style({"autorange.k_robust": 8.0})`
    # raise `ValueError: Unknown style keys: {'autorange.k_robust'}`. Defaults below are the
    # same fallback values already hard-coded in each get_style_value() call site.
    "autorange.strategy": "hybrid",         # AD-73 default strategy
    "autorange.k_robust": 4.0,              # MAD multiplier for robust window
    "autorange.k_outlier": 1.5,             # IQR multiplier for outlier promotion
    "autorange.percentile": (1.0, 99.0),    # Low / high percentile for percentile strategy

    # Phase 13.25.DF (Phase A): Quantile rendering style keys (AD-53)
    # These keys are INDEPENDENT — no cascading from profile.* keys.
    # Matches dfdraw's existing independent-keys pattern:
    # grid.alpha, scatter.alpha, hist.alpha, stats.alpha (style.py:37,41,48,73).
    "quantile.band.alpha": 0.25,
    # Phase 13.32.DF Sub-fix 2: Lower-alpha default for quantile bands rendered
    # under group_by overlay. Stacking N group_colored bands at alpha=0.25 each
    # produces an opaque smear; 0.15 keeps the central lines visually dominant.
    "quantile.band.alpha_grouped": 0.15,
    # Alpha for quantile band rendering (fill_between). dfdraw design choice;
    # matplotlib's fill_between default is alpha=None (~1.0, fully opaque).
    "quantile.band.hatch": None,
    # Hatch pattern for quantile band (e.g., '//' for B&W printing). None = no hatch.
    "quantile.error_bars.capsize": 3.0,
    # Cap size for asymmetric error bars rendered when quantile_mode='error_bars'.
    # Independent of profile.capsize (which controls SEM/STD error bar caps in
    # non-quantile mode). Set both keys if you want consistent cap sizes across
    # rendering modes.
    "quantile.central_default": "mean",
    # Default central line when quantiles=[...] is set and central= is not
    # explicitly passed. 'mean' preserves backward compat with existing GB-mean
    # behavior per AD-45.
    
    # Auto-title (Phase 13.12.DF v1.2)
    "auto_title": False,
    "auto_title.fontsize": 10,
    "auto_title.sel_fontsize": 8,
    # PHASE_13_97_DF Stage A: 2-D numeric facet interval display policy.
    # None is the factory legacy value; omission of the public parameter may
    # inherit a non-None active style, while explicit None forces legacy.
    "facet.label_format": None,

    # PHASE_13_114_DF: fitting of the texts dfdraw writes itself on faceted
    # plots (panel titles, panel axis labels, headings, shared titles, the
    # automatic Figure title).  Steps tried in order; "shorten" only as the
    # last step; () switches every fit off.  See plots/_text_fit.py.
    "text_fit.strategy": ("wrap", "shrink"),
    "text_fit.min_fontsize": 7.0,
    "text_fit.max_lines": 3,
    "text_fit.break_chars": "/*+-, ",
    "text_fit.min_fragment_chars": 3,
    
    # Colors & markers
    "colors.palette": "tab10",
    "colors.categorical_palette": "tab20",
    "markers.cycle": ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h"],
    
    # Statistics box
    "stats.show": False,
    "stats.position": "upper right",
    "stats.fields": ["n", "mean", "std"],
    "stats.fontsize": 10,
    "stats.alpha": 0.8,
    "stats.boxstyle": "round",
    "stats.robust": False,  # Phase 13.6.G.DF: Use robust stats (median, MAD) for 1D

    # ========================================================================
    # Phase 13.42.DF: Inline-fit textbox + overlay style keys
    # ========================================================================
    # Per CP2-2 (panel review v1.2 → v1.3): fit.position default 'upper left'
    # separates the fit textbox from stats.position ('upper right' default)
    # and matplotlib's legend (legend.loc='best' often picks upper right).
    "fit.linewidth":             1.5,
    "fit.linestyle_cycle":       ["-", "--", "-.", ":"],   # multi-fit on same curve
    "fit.text_fontsize_default": 9,
    "fit.text_fontsize_facet":   7,
    # Phase 13.50.DF — fit.text_format REMOVED [BREACH under Coder QRC R14],
    # replaced by separate value/error precision keys + optional physics mode.
    # Architect approval: PHASE_13_50_DF_v2_5_FitRenderingOverhaul_Proposal.md §3.3.
    # Users with set_style({'fit.text_format': X}) migrate to two-key form.
    "fit.value_format":          ".2g",          # default value precision (2 sig figs)
    "fit.error_format":          ".1g",          # default error precision (1 sf — physics convention)
    "fit.precision_mode":        None,           # None | 'physics' (auto-align value decimals to error) | 'uniform'
    "fit.text_padding":          0.4,
    "fit.position":              "upper left",
    # PHASE_13_118_DF S3b-3 (Architect decisions a-c, 2026-12-12): in a
    # faceted Figure every fit box is kept inside its panel, measured after
    # the final layout: long lines are broken between whole tokens, then
    # the font shrinks down to text_fit.min_fontsize (7 pt).  A box that
    # still does not fit, or is taller than this share of the panel, is
    # replaced by a one-line note ('note', default; one warning names
    # them), kept as it is with the warning ('keep'), or never touched
    # ('off').  The numbers stay in stats['fit'] and in summary_fit.
    "fit.box_overflow":          "note",
    "fit.box_max_height_fraction": 0.5,
    # PHASE_13_112_DF (AD-1/13.112.DF, Architect decision 3b, 2026-11-20): a
    # fit line over FILLED histogram bars keeps the curve colour and gets an
    # outline of this colour, this many points wide on each side of the
    # line, so it is visible on bars of any colour.  0 or None: no outline.
    "fit.outline_color":         "white",
    "fit.outline_width":         1.0,
    
    # Legend
    "legend.outside": False,
    "legend.loc": "best",
    "legend.ncol": 1,
    "legend.frameon": True,
    # PHASE_13_112_DF (Architect decision 2b, 2026-11-20): space between an
    # automatic Figure legend and the Figure title above it, in points
    # (6 points = 2.1 mm); the layout keeps at most this gap.
    "legend.figure_title_gap_pt": 6.0,
    # PHASE_13_119_DF STYLE-1a (AD-1/13.119.DF): entry font size, in points,
    # of the shared Figure legend that dfdraw composes for a faceted plot
    # (the facet legend composer, the two-facet group/vector, statistics and
    # colour legends, the 1-facet group/statistics legend).  The size is
    # exact: no new automatic fitting (Common Presentation Policy v0.3,
    # CP-D08 = A); the existing layout mechanisms still react to the size.
    # At least 1 point.  An explicit legend={'fontsize': ...} keeps its old
    # meaning.  Default 9 = the value these legends always had.
    "legend.facet_figure_fontsize": 9,
    
    # Group-by
    "groupby.mode": "overlay",
    "groupby.top_k": None,
    "groupby.other_label": "Other",
    
    # Sampling
    "sample.max_points": None,  # None = no limit
    "sample.random_state": 42,

    # ========================================================================
    # Phase 13.26.DF (Phase B): N-Channel Framework — channels.* namespace
    # ========================================================================
    # Per architect direction chat 2026-05-05: all assignment rules are style
    # parameters from day one. Defaults reproduce existing 1- and 2-channel
    # behaviour; 3-channel cases and quantile-touching paths are greenfield
    # (no production users — verified by grep on makeSmoothMapsWithTPC.py).
    #
    # See:
    #   - dfdraw/channels.py — Algorithm A implementation
    #   - docs/STYLING_FRAMEWORK_DECISIONS.md — AD-44 through AD-59
    #   - PHASE_13_26_DF_v1_2_Proposal_NChannelFramework.md §4

    # Priority lists used by Algorithm A Step 3 (greedy fallback for unknown
    # data-channel combinations). AD-55.
    "channels.priority.categorical": ["color", "linestyle", "marker"],
    "channels.priority.ordinal":     ["linestyle", "marker", "color"],

    # Visual-channel cycles. Replace drawer.py:527-528 module constants.
    # The discrete-quantile rendering path uses [1:] slicing on linestyle to
    # preserve FIX2's invariant that solid linestyle is reserved for the
    # central line (see channels.py and v1.2 §11.3).
    "channels.cycles.linestyle":   ["-", "--", "-.", ":"],
    "channels.cycles.marker":      ["o", "s", "^", "D", "v", "<", ">", "p"],
    "channels.cycles.color_count": 10,  # capacity for color overflow check

    # Per-data-channel pinned defaults. None = use Algorithm A explicit-case
    # rule from EXPLICIT_RULES; non-None = override the rule for this channel.
    # AD-56.
    "channels.default.vector":    None,
    "channels.default.group_by":  None,
    "channels.default.quantiles": None,

    # Overflow behaviour when a data channel's cardinality exceeds its
    # assigned visual channel's capacity. AD-58.
    #   "error" — raise ValueError with actionable suggestions (default)
    #   "warn"  — emit UserWarning and proceed with cycling
    "channels.overflow": "error",

    # Legend factoring. AD-59.
    #   True  — render one section per active data channel; entry count =
    #           sum of cardinalities (e.g., 5 + 3 + 3 = 11)
    #   False — flat deduplicated legend (existing FIX1 behaviour)
    "channels.legend.factored": True,

    # ========================================================================
    # Phase 13.27.DF (Phase D): Selection/Weights Vector + Facet Integration
    # ========================================================================
    # Adds 'facet' as a 4th visual encoding (spatial). Algorithm A capacity
    # extends to facet via channels.cycles.facet_max. AD-61..AD-68.
    #
    # See:
    #   - PHASE_13_27_DF_v1_1_Proposal_SelectionWeightDeltaFacet.md §5.4

    # Facet capacity — bounds subplot count to keep plots readable. AD-61.
    "channels.cycles.facet_max": 16,

    # Position of the shared figure-level legend in faceted rendering.
    # AD-62 (NEW IN v1.1 §5.4).
    "channels.legend.facet_position": "upper right",

    # Auto-derived label truncation for selection_vector / weights_vector
    # legend entries. Used by Commit 2 (selection/weights vectors). AD-63, AD-64.
    "channels.label.selection_truncate": 25,
    "channels.label.weights_truncate":   25,

    # Per-data-channel pinned defaults for selection_delta / weights_delta.
    # Used by Commit 2. AD-65, AD-66.
    "channels.default.selection_delta": None,
    "channels.default.weights_delta":   None,

    # Per-curve label joiner when multiple list-valued channels are active
    # (3-axis outer compose: vector × selection_vector × weights_vector). The
    # auto-derived label format is "{y} {sep} {selection} {sep} {weights}".
    # Phase 13.27.DF Commit 2, proposal §4.3 + §5.7.
    "channels.label.delta_separator": " | ",

    # ========================================================================
    # Phase 13.33.DF: Normalized Differential Profiles (AD-80, AD-81, AD-82)
    # ========================================================================
    # Adds normalize= kwarg to profile() for residual / ratio / log-ratio / pull
    # rendering between two curves. AD-80 fixes sign convention (vector[0]=signal,
    # vector[1]=reference; delta = v[0] − v[1]). AD-81 covers group_by + facet_by
    # composition (per-group differential, K×2 facet grid). AD-82 covers pull
    # mode bands. See PHASE_13_33_DF_v1_1_Proposal_NormalizedDifferentialProfiles.md.
    #
    # Phase 13.27 FIX1.FIX1 §6 deferral (option c): when normalize is set and
    # the user passes a 2-element selection_vector on a single-Y expression,
    # vector_compose is forced to "outer" transparently — the normalize= API
    # hides compose mechanics from the user.

    # Two-panel layout: ratio of top:bottom panel heights for overlay+diff mode.
    # Diff panel is shorter than the overlay since it carries one curve, not N.
    # Format: 2-tuple/list of positive numbers. Default [3, 1] gives 75:25 split.
    "normalize.panel.height_ratio": [3, 1],

    # Vertical spacing between top and bottom panels. Lower hspace keeps the
    # diff panel visually attached to the overlay (signaling "this comes from
    # that"). Matplotlib default is 0.2; we use 0.05 for the tight pairing.
    "normalize.panel.hspace": 0.05,

    # Reference line (y=0 for delta/log_ratio/pull; y=1 for ratio) on the diff
    # panel. True draws the line; False suppresses. Some users prefer minimal
    # decoration when the y-axis already includes the reference value.
    "normalize.panel.reference_line": True,

    # Visual style of the reference line. Matches matplotlib axhline kwargs.
    "normalize.panel.ref_line_color": "gray",
    "normalize.panel.ref_line_style": "--",

    # Pull-mode bands (AD-82): ±1σ and ±2σ shaded regions around the y=0
    # reference. Standard normal interpretation — points outside ±2σ are
    # >95% confidence anomalies. Alpha tuned to be visible without dominating
    # the data markers.
    "normalize.pull.band_1sigma_alpha": 0.15,
    "normalize.pull.band_2sigma_alpha": 0.08,

    # Highlight threshold for pull anomalies. Pull values exceeding this in
    # absolute value get rendered with a more visible marker. Default 3.0σ
    # matches the conventional "three-sigma" anomaly threshold in physics.
    "normalize.pull.highlight_threshold": 3.0,

    # =========================================================================
    # Phase 13.43.DF v1.2 — Summary Fit (§4.3 + §3.10)
    # =========================================================================

    # Data format inside stats['summary_fit']['data']:
    #   'dict' (default) — list[dict] matching _make_row output (zero deps).
    #   'pandas'         — pd.DataFrame.from_records(rows) (opt-in).
    # Override globally via set_style({'summary_fit.data_format': 'pandas'}),
    # or per-call via summary_fit={'kind': 'table', 'data_format': 'pandas'}.
    "summary_fit.data_format": "dict",

    # Title-overflow behavior at font_size_min (§3.9):
    #   'shrink'   — keep shrinking past min (default).
    #   'truncate' — cap at font_size_min; ellipsis the title.
    #   'wrap'     — cap at font_size_min; wrap to 2 lines.
    "summary_fit.title_overflow": "shrink",

    # Title font-size bounds (§3.9 auto-fit loop).
    "summary_fit.title.font_size_max": 12,
    "summary_fit.title.font_size_min": 8,

    # Table figure sizing (§4.3).
    "summary_fit.table.figsize_per_row": 0.35,    # inches per row
    "summary_fit.table.figsize_per_col": 1.20,    # inches per column
    "summary_fit.table.font_size_max": 10,
    "summary_fit.table.font_size_min": 7,
    "summary_fit.table.row_color_alpha": 0.3,

    # Params figure sizing (§4.3).
    "summary_fit.figure.subplot_width": 4.0,
    "summary_fit.figure.subplot_height": 3.0,
    "summary_fit.figure.errorbar_capsize": 2.5,
    "summary_fit.figure.annotate_fontsize": 8,
    "summary_fit.figure.annotate_offset": (5, 5),
    # PHASE_13_119_DF STYLE-1a (AD-1/13.119.DF): entry font size, in points,
    # of the summary-fit parameter Figure legend (group names in subplots
    # mode, parameter names in overlay mode); exact, no new automatic
    # fitting; at least 1 point.  Default 8 = the value it always had.
    "summary_fit.figure.legend_fontsize": 8,
}

# =============================================================================
# Predefined Styles
# =============================================================================

PREDEFINED_STYLES: Dict[str, Dict[str, Any]] = {
    "default": {},  # Uses DEFAULT_STYLE as-is
    
    "publication": {
        "figure.figsize": (6, 4.5),
        "figure.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": False,
        "scatter.size": 30,
        "scatter.alpha": 0.8,
        "hist.histtype": "step",
        "hist.linewidth": 1.5,
        "legend.frameon": False,
        "stats.show": False,
    },
    
    "presentation": {
        "figure.figsize": (10, 7),
        "figure.dpi": 100,
        "font.size": 16,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "scatter.size": 80,
        "scatter.linewidths": 1.0,
        "axes.grid": True,
        "grid.alpha": 0.4,
    },
    
    "minimal": {
        "axes.grid": False,
        "legend.frameon": False,
        "scatter.edgecolors": "none",
        "hist.edgecolor": "none",
    },
}

# =============================================================================
# Global Style State
# =============================================================================

_current_style: Dict[str, Any] = copy.deepcopy(DEFAULT_STYLE)

# =============================================================================
# Style Functions
# =============================================================================

def get_style() -> Dict[str, Any]:
    """
    Get a copy of the current style dictionary.
    
    Returns
    -------
    dict
        Current style settings.
    """
    return copy.deepcopy(_current_style)


def set_style(style: Union[str, Dict[str, Any], None] = None) -> None:
    """
    Set the current drawing style.
    
    Parameters
    ----------
    style : str, dict, or None
        - str: Name of predefined style ("default", "publication", "presentation", "minimal")
        - dict: Custom style dictionary (merged with defaults)
        - None: Reset to default style
    
    Examples
    --------
    >>> set_style("publication")
    >>> set_style({"font.size": 14, "scatter.alpha": 0.5})
    >>> set_style(None)  # Reset to default
    """
    global _current_style
    
    if style is None:
        _current_style = copy.deepcopy(DEFAULT_STYLE)
        _apply_to_matplotlib()
        return
    
    if isinstance(style, str):
        if style not in PREDEFINED_STYLES:
            available = ", ".join(PREDEFINED_STYLES.keys())
            raise ValueError(f"Unknown style '{style}'. Available: {available}")
        _current_style = copy.deepcopy(DEFAULT_STYLE)
        _current_style.update(PREDEFINED_STYLES[style])
        _apply_to_matplotlib()
        return
    
    if isinstance(style, dict):
        # Validate keys
        invalid_keys = set(style.keys()) - set(DEFAULT_STYLE.keys())
        if invalid_keys:
            raise ValueError(f"Unknown style keys: {invalid_keys}")
        # PHASE_13_114_DF: refuse a bad text_fit.* value before anything changes.
        from .plots._text_fit import validate_text_fit_style
        validate_text_fit_style(style)
        # PHASE_13_118_DF S3b-3: the fit-box keys.
        if 'fit.box_overflow' in style and style['fit.box_overflow'] not in (
                'note', 'keep', 'off'):
            raise ValueError(
                f"style key 'fit.box_overflow': {style['fit.box_overflow']!r} is "
                f"not valid; give 'note', 'keep' or 'off'")
        if 'fit.box_max_height_fraction' in style:
            _v = style['fit.box_max_height_fraction']
            if (isinstance(_v, bool) or not isinstance(_v, (int, float))
                    or not 0 < float(_v) <= 1):
                raise ValueError(
                    f"style key 'fit.box_max_height_fraction': {_v!r} is not "
                    f"valid; give a number in (0, 1]")
        style = _normalise_legend_font_sizes(style)
        _current_style.update(style)
        _apply_to_matplotlib()
        return
    
    raise TypeError(f"style must be str, dict, or None, got {type(style)}")


_LEGEND_FONT_SIZE_KEYS = ('legend.facet_figure_fontsize',
                          'summary_fit.figure.legend_fontsize')


_LEGEND_FONT_SIZE_MINIMUM = 1


def _legend_font_size_problem(value):
    """Return ``(number, None)`` for a supported legend font size, else
    ``(None, reason)``.  Never builds the text form of the value (review v0.5
    C02: ``repr`` of an integer with more than 4300 digits raises)."""
    if isinstance(value, (bool, np.bool_)):
        return None, 'a boolean is not a size'
    if not isinstance(value, numbers.Real):
        return None, ('not a real number; give an int, a float, a '
                      'fractions.Fraction or a NumPy number')
    try:
        as_float = float(value)
    except (OverflowError, ValueError, TypeError):
        return None, 'outside the range of a floating-point number'
    if not math.isfinite(as_float):
        return None, 'not finite'
    if as_float < _LEGEND_FONT_SIZE_MINIMUM:
        return None, (f'below the supported minimum of '
                      f'{_LEGEND_FONT_SIZE_MINIMUM} pt (Matplotlib draws smaller '
                      f'sizes at 1 pt)')
    return (int(value) if isinstance(value, numbers.Integral) else as_float), None


def _normalise_legend_font_sizes(style):
    """PHASE_13_119_DF STYLE-1a (Common Presentation Policy v0.3, CP-R03):
    check the two legend font sizes before anything changes and return the
    patch with plain Python numbers.

    A size is a finite real number of points, at least 1 (review v0.5 C01:
    Matplotlib draws any smaller size at 1 pt, so a smaller value would be
    stored but not drawn).  A Python or NumPy integer is stored as a Python
    ``int``; any other real (NumPy float, ``fractions.Fraction``) as a Python
    ``float``, so ``save_style`` can always write it (review finding G4-C01).
    Refused by name: a bool, a value that is not a real number (also
    ``decimal.Decimal`` and ``complex``), NaN, infinity, a value outside the
    float range and a value below 1.  The message names the key, the type and
    the reason, never the value itself (review v0.5 C02).  The caller's dict
    is never changed; a refused value changes nothing.
    """
    normalised = {}
    for key in _LEGEND_FONT_SIZE_KEYS:
        if key not in style:
            continue
        value = style[key]
        number, reason = _legend_font_size_problem(value)
        if reason is not None:
            raise ValueError(
                f"style key '{key}': refused a value of type "
                f"{type(value).__name__}: {reason}; give a finite number of "
                f"points >= {_LEGEND_FONT_SIZE_MINIMUM}")
        normalised[key] = number
    return {**style, **normalised} if normalised else style


def save_style(path: Union[str, Path]) -> None:
    """
    Save current style to JSON file.
    
    Parameters
    ----------
    path : str or Path
        Output file path (should end with .json).
    """
    path = Path(path)
    with open(path, 'w') as f:
        json.dump(_current_style, f, indent=2)


def load_style(path: Union[str, Path]) -> None:
    """
    Load style from JSON file and apply it.
    
    Parameters
    ----------
    path : str or Path
        Input file path.
    """
    path = Path(path)
    with open(path, 'r') as f:
        style = json.load(f)
    set_style(style)


def list_styles() -> list:
    """
    List available predefined style names.
    
    Returns
    -------
    list
        Names of predefined styles.
    """
    return list(PREDEFINED_STYLES.keys())


def _apply_to_matplotlib() -> None:
    """
    Apply current style settings to matplotlib rcParams where applicable.
    """
    # Map dfdraw style keys to matplotlib rcParams
    rcparams_map = {
        "figure.figsize": "figure.figsize",
        "figure.dpi": "figure.dpi",
        "figure.facecolor": "figure.facecolor",
        "font.size": "font.size",
        "axes.titlesize": "axes.titlesize",
        "axes.labelsize": "axes.labelsize",
        "xtick.labelsize": "xtick.labelsize",
        "ytick.labelsize": "ytick.labelsize",
        "legend.fontsize": "legend.fontsize",
        "axes.grid": "axes.grid",
        "grid.alpha": "grid.alpha",
        "grid.linestyle": "grid.linestyle",
    }
    
    for dfdraw_key, mpl_key in rcparams_map.items():
        if dfdraw_key in _current_style:
            plt.rcParams[mpl_key] = _current_style[dfdraw_key]


def get_style_value(key: str, default: Any = None) -> Any:
    """
    Get a single style value.
    
    Parameters
    ----------
    key : str
        Style key (e.g., "scatter.alpha").
    default : any
        Value to return if key not found.
    
    Returns
    -------
    any
        Style value.
    """
    return _current_style.get(key, default)
