"""
DFDraw - Main drawing class with TTree::Draw-like interface.

Phase 13.1.DF: Added PyArrow Table input support.
Phase 13.16.DF FIX1 (2026-04-14): Vector path kwarg propagation fix.
"""

import inspect
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .style import get_style, get_style_value
# Phase 13.32.DF Sub-fix 1+3: dispatch-level binning needs the same interval-label
# formatter that plots.profile uses, to keep subplot-key strings identical to the
# format the per-subplot recursion would have produced. Safe top-level import:
# plots/profile.py has no top-level dependency on drawer.py (it imports DFDraw
# inside draw_profile() only).
from .plots.profile import _format_interval_label, _interval_sort_key
from .plots.profile import _quantile_percent_text
# PHASE_13_108 v0.2: numbers written as names keep their identity.
from .plots._numeric_labels import (is_median_level, interval_labels,
                                    map_interval_labels,
                                    quantile_percent_labels,
                                    interval_display_text)
from .plots._facet_label_format import (
    normalize_facet_label_format, validate_facet_label_dimensions,
    facet_label_format_is_legacy, format_facet_dimension,
)

# Phase 13.50.DF step 4 — legend polymorphism normalizer + applier.
# Both legend= and show_legend= are Pattern A (popped at top-level dispatcher
# entry, never in *_FORWARDED_NAMES). Hook is called at the main return of
# hist/profile/scatter; draw() forwards both explicitly to inner dispatch.
from .plots._legend import _normalize_legend_spec, _apply_legend_mode
from .plots import _text_fit as _tf   # PHASE_13_114_DF

# =============================================================================
# Phase 13.16.DF FIX1: Sentinel for "parameter was not passed by caller".
# Used by vector dispatch tuple-driven forwarding so that we can distinguish
# "caller passed value=None explicitly" from "caller didn't pass it at all".
# =============================================================================

_MISSING = object()
# PHASE_13_96 Stage F: unforgeable-in-normal-use internal coordinator token.
# Public callers that try to pass the private kwarg with a boolean/value are
# rejected; only dfdraw-owned dispatch may carry this exact object inward.
_STAGEF_SINGLETON_STD_TOKEN = object()
# PHASE_13_97_DF: distinguish omitted public option from explicit None.
_FACET_LABEL_FORMAT_UNSET = object()


def _main_legend_title(fig):
    """PHASE_13_118_DF S3b-2: the title of the main Figure's shared legend
    (e.g. 'Colors: abs(qpt_ITSTPC) (6 global bins)'), or None."""
    for _legend in getattr(fig, 'legends', None) or []:
        _title = _legend.get_title().get_text()
        if _title:
            return _title
    return None


def _scope_group_domain(df, group_by, bins=None, quantiles=None):
    """Classify physical group intervals on the selected/sampled Figure domain.

    Reuses the PHASE_13_94 pandas cut/qcut mathematics and interval-label
    formatter; each facet subsequently filters these stable row identities.
    Returns (frame, grouping column, ordered identities). No source mutation.
    """
    if bins is not None and quantiles is not None:
        raise ValueError('group_by_bins and group_by_quantiles are exclusive')
    if group_by is None:
        raise ValueError('group_by_scope="global" requires group_by')
    if bins is None and quantiles is None:
        return df, group_by, sorted(map(str, df[group_by].dropna().unique()))
    n = bins if bins is not None else quantiles
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError('group_by_bins/group_by_quantiles must be positive integer counts')
    if df[group_by].dtype.kind not in 'biufmM':
        raise ValueError('numeric group binning requires a numeric group_by')
    values = df[group_by].astype(np.float32) if df[group_by].dtype == np.float16 else df[group_by]
    classified = (pd.cut(values, bins=bins) if bins is not None else
                  pd.qcut(values, q=quantiles, duplicates='drop'))
    # PHASE_13_108 v0.2: distinct bins always get distinct names (more
    # decimals where needed) instead of the former refusal.
    names = interval_labels(classified.cat.categories)
    identities = [names[v] for v in classified.cat.categories]
    column = '__dfdraw_group_scope__'
    while column in df.columns:
        column += '_'
    frame = df.copy()
    frame[column] = classified.map(names)
    return frame, column, identities


def _stabilize_group_errorbars(ax, identities, explicit_color=None, explicit_marker=None):
    """Align existing grouped profile artists by physical group identity."""
    from matplotlib.container import ErrorbarContainer
    palette = plt.colormaps.get_cmap(get_style_value('colors.palette', 'tab10'))
    markers = get_style_value('markers.cycle',
                              ['o', 's', '^', 'D', 'P', 'X', 'v', '<', '>', 'h'])
    by_name = {}
    for i, name in enumerate(identities):
        # PHASE_13_112_DF F-7: the artist label may be the '(a, b]' display.
        by_name.setdefault(str(name), i)
        by_name.setdefault(interval_display_text(name), i)
    for container in ax.containers:
        if not isinstance(container, ErrorbarContainer):
            continue
        idx = by_name.get(str(container.get_label()))
        if idx is None:
            continue
        color = explicit_color if explicit_color is not None else palette(idx % 10)
        central, caps, bars = container.lines
        if central is not None:
            central.set_color(color)
            central.set_markerfacecolor(color)
            central.set_markeredgecolor(color)
            if explicit_marker is None:
                central.set_marker(markers[idx % len(markers)])
        for artist in (*caps, *bars):
            artist.set_color(color)


def _statistic_legend_proxies(stat_list):
    """Factored statistic identity, independent of Figure/group channels."""
    from matplotlib.lines import Line2D
    markers = {'mean': 'o', 'std': '^', 'sem': 'v'}
    styles = {'mean': '-', 'std': ':', 'sem': ':'}
    return [Line2D([], [], color='black', marker=markers[name],
                   linestyle=styles[name]) for name in stat_list]


def _scope_figure_legend(fig, axes, identities, *, explicit_color=None,
                         with_title=False, stat_list=None, title=None,
                         interval_names=False):
    """One truthful Figure-level group legend, no duplicated panel legends."""
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    palette = plt.colormaps.get_cmap(get_style_value('colors.palette', 'tab10'))
    for ax in np.asarray(axes).flat:
        for artist in tuple(ax.get_children()):
            if isinstance(artist, Legend):
                artist.remove()
    handles = [Line2D([], [], color=(explicit_color if explicit_color is not None
                                    else palette(i % 10)), linewidth=2)
               for i, _ in enumerate(identities)]
    if stat_list:
        handles += _statistic_legend_proxies(stat_list)
    # PHASE_13_112_DF F-7: bins are shown as '(a, b]' (keys unchanged).
    labels = ([interval_display_text(g) if interval_names else g
               for g in identities]
              + (list(stat_list) if stat_list else []))
    if handles:
        fig.legend(handles, labels, loc='upper center',
                   bbox_to_anchor=(.5, .86 if with_title else .96),
                   ncol=min(len(handles), 8),
                   # PHASE_13_119_DF STYLE-1a: entry size from the style (exact).
                   fontsize=get_style_value('legend.facet_figure_fontsize', 9), frameon=False,
                   title=title if identities else None)



# PHASE_13_108_DF: default Figure presentation for faceted profiles.
# Architect decisions 2026-11-10: D108-A shared axis titles are the default
# (the caller can override), D108-B one shared legend, D108-C the same for the
# faceted hist2d+profile overlay, D108-D exact quantile labels.
_FACET_DEFAULT_PRESENTATION_KINDS = ('profile', 'overlay')


def _rendered_axis_labels(axes, axis):
    """Distinct non-empty axis labels as rendered by the visible cells.

    The legacy 2-D left-edge cells put a 'row=value' line in front of their
    Y label; they keep the original label in ``_dfdraw_semantic_ylabel``
    and that original is used, whole (PHASE_13_108 v0.2: no line of a
    multi-line title is ever dropped).
    """
    labels = []
    for ax in axes:
        if not ax.get_visible():
            continue
        if axis == 'x':
            text = _full_text(ax.xaxis.label)
        else:
            text = getattr(ax, '_dfdraw_semantic_ylabel', None)
            if text is None:
                text = _full_text(ax.yaxis.label)
        if text and text not in labels:
            labels.append(text)
    return labels


def _default_shared_axis_title(axes, axis):
    """D108-A: the shared title if every visible cell renders the same label
    on this axis, otherwise None (the axis keeps its per-cell titles)."""
    labels = _rendered_axis_labels(axes, axis)
    return labels[0] if len(labels) == 1 else None


def _default_shared_legend_allowed(fig, axes, *, group_by, plot_kwargs,
                                   global_groups):
    """D108-B: may identical per-cell legends become one Figure legend?

    * only legends that exist are replaced; none is added (band mode and
      plain profiles draw no legend and get none);
    * a Figure legend that already exists (PHASE_13_94/13_95 global owners)
      is left alone, unless the cells draw named quantile levels that it
      does not show: then it is completed exactly as an explicit
      ``legend='shared'`` completes it (PHASE_13_108 v0.2; before, the
      1-D global group legend never named the quantile lines);
    * group intervals resolved separately in each facet (``group_by_bins`` /
      ``group_by_quantiles`` without global scope) mean different things in
      different cells, so their per-cell legends stay.
    """
    if fig.legends:
        return any(getattr(line, '_dfdraw_quantile', None) is not None
                   or (getattr(line, '_dfdraw_facet_semantic', None)
                       or {}).get('kind') == 'quantile'
                   for ax in axes if ax.get_visible() for line in ax.lines)
    if not any(ax.get_legend() is not None for ax in axes if ax.get_visible()):
        return False
    if (group_by is not None and global_groups is None
            and (plot_kwargs.get('group_by_bins') is not None
                 or plot_kwargs.get('group_by_quantiles') is not None)):
        return False
    return True


def _refuse_shared_over_cell_intervals(fig, axes):
    """PHASE_13_112_DF F-5 (D-4 a, strict): one Figure legend over group
    intervals computed separately in each facet cell is allowed only when
    every cell computed exactly the same real bin edges.

    The edges are the values ``pd.cut`` / ``pd.qcut`` returned (the cell
    renderers keep them on the axes as ``_dfdraw_group_bin_edges``), not the
    printed names, which are rounded: two cells whose names agree after
    rounding but whose edges differ are refused too.  On refusal the Figure
    is closed, so no Figure is left open, and the error names the remedy.
    Scope and bins are never changed silently.
    """
    # PHASE_13_112_DF S2b (S2-C03): every grouping drawn in a cell keeps
    # its own record (a list); a cell with data but no record, while other
    # cells have one, cannot be verified and is refused, never skipped.
    # Empty cells (no data drawn) have nothing to compare.
    # PHASE_13_112_DF S4-A (review C-S2b-02): the records are compared cell
    # by cell, as ordered lists: every cell with a record must hold the same
    # number of groupings with the same edges (two layers in one cell and
    # one in another refuse).  No record anywhere means no binned grouping
    # was drawn (categorical groups, or none), which has nothing to verify.
    per_cell, unverified = [], False
    for ax in np.asarray(axes).flat:
        rec = getattr(ax, '_dfdraw_group_bin_edges', None)
        if rec is None:
            unverified = unverified or (ax.get_visible() and ax.has_data())
            continue
        if isinstance(rec, np.ndarray):
            rec = [rec]
        per_cell.append([np.asarray(e, dtype=float) for e in rec])
    if not per_cell:
        return

    def same(a, b):
        return (len(a) == len(b)
                and all(x.shape == y.shape and np.array_equal(x, y)
                        for x, y in zip(a, b)))
    if not unverified and all(same(c, per_cell[0]) for c in per_cell[1:]):
        return
    plt.close(fig)
    raise ValueError(
        "legend='shared' needs the same group intervals in every facet cell, "
        "but group_by_bins/group_by_quantiles were computed separately in "
        "each cell and the cells have different bin edges (or a cell's "
        "intervals could not be verified), so one colour would name "
        "different intervals.  Use group_by_scope='global' (one set of "
        "intervals for the whole Figure), or a legend mode other than "
        "'shared' (dfdraw PHASE_13_112 F-5).")


_GROUP_CHANNEL_WORD = {'color': 'Colors', 'linestyle': 'Line styles',
                       'marker': 'Markers'}
_INTERVAL_NAME = re.compile(
    r'^[\(\[]?-?\d+(\.\d+)?(e[+-]?\d+)?(,\s*|-)-?\d+(\.\d+)?(e[+-]?\d+)?[\)\]]?$')
_NON_GROUP_ENTRY = re.compile(r'^(q=.*|median|mean|std|sem|rms|.* vs .*)$')


def _group_legend_title(name, *, binned, n_defined, scope_global,
                        channel='color'):
    """PHASE_13_112_DF F-6 (D-2): ``<channel>: <variable> (<n> bins)``.

    The text is fixed before drawing, so the Figure layout owner places the
    legend with its title included; it names the defined bins (the count
    the caller asked for), not how many of them a cell happens to show."""
    word = _GROUP_CHANNEL_WORD.get(channel or 'color', 'Colors')
    if not binned:
        return f"{word}: {name}"
    scope = 'global ' if scope_global else ''
    # PHASE_13_113_DF S1b (review P1): ``n_defined`` may be a pair
    # (fewest, most) when the cells of one legend produced different
    # numbers of bins; the title then names the range, e.g. '(1-3 bins)'.
    if isinstance(n_defined, tuple):
        lo, hi = n_defined
        n_defined = lo if lo == hi else None
        if lo != hi:
            return f"{word}: {name} ({lo}\u2013{hi} {scope}bins)"
    count = f"{n_defined} " if n_defined is not None else ''
    noun = 'bin' if n_defined == 1 else 'bins'   # PHASE_13_113_DF: '1 bin'
    return f"{word}: {name} ({count}{scope}{noun})"


def _title_group_legends(figures, title, *, binned, group_names,
                         axes_title=None, figure_title=None, replace=()):
    """PHASE_13_112_DF F-6: give ``title`` to every group legend of the
    returned Figure(s) that has no title yet (axes legends of unfaceted and
    per-cell routes; Figure legends receive it before layout).

    A legend counts as a group legend when at least one entry is a group
    name: one of ``group_names`` for a categorical group, an interval name
    for a binned group.  Titles already set (by the user, by the 2-D global
    owner of PHASE_13_98, or by the expression legend) are kept.

    PHASE_13_113_DF S1b: ``axes_title(ax)`` gives the title of the legend of
    one axes (the count of bins that axes produced) and ``figure_title`` the
    title of a Figure legend; a Figure legend that already carries one of the
    titles in ``replace`` (the requested count, set before layout) gets
    ``figure_title`` instead.
    """
    from matplotlib.figure import Figure
    if isinstance(figures, Figure):
        figures = [figures]
    known = {str(g) for g in group_names} if group_names is not None else set()
    for fig in figures:
        if not isinstance(fig, Figure):
            continue
        legends = ([(lg, figure_title or title) for lg in fig.legends]
                   + [(ax.get_legend(), axes_title(ax) if axes_title else title)
                      for ax in fig.axes if ax.get_legend() is not None])
        for legend, wanted in legends:
            current = legend.get_title().get_text()
            if current:
                if (figure_title and current in replace and current != figure_title
                        and legend in fig.legends):
                    legend.set_title(figure_title)
                continue
            texts = [t.get_text() for t in legend.get_texts()]
            if any(not _NON_GROUP_ENTRY.match(t)
                   and (t in known if not binned else bool(_INTERVAL_NAME.match(t)))
                   for t in texts):
                legend.set_title(wanted)
                # PHASE_13_112_DF: a generic top Figure legend grew by its
                # title; place it again so the panels make room for it.
                if getattr(legend, '_dfdraw_auto_top', False):
                    from .plots._legend import _place_figure_legend_on_top
                    _place_figure_legend_on_top(fig, legend)


def _realized_group_bin_counts(figures):
    """PHASE_13_113_DF F112-02: the set of interval counts that the group
    binning produced on the axes of ``figures`` (from the bin edges the cell
    renderers record as ``_dfdraw_group_bin_edges``)."""
    from matplotlib.figure import Figure
    if isinstance(figures, Figure):
        figures = [figures]
    counts = set()
    for fig in figures or []:
        if not isinstance(fig, Figure):
            continue
        for ax in fig.axes:
            for edges in getattr(ax, '_dfdraw_group_bin_edges', None) or []:
                counts.add(max(len(edges) - 1, 0))
    return counts


def _group_scope_is_global(values):
    """PHASE_13_112_DF S4-A: is the group domain of this call global?

    Explicit group_by_scope='global', or (decision 1, 2026-11-20) a profile
    with facets, legend='shared', default scope and bins given as a count:
    the faceted dispatcher then computes the bins once for the Figure."""
    scope = values.get('group_by_scope') or 'auto'
    if scope == 'global':
        return True
    if scope != 'auto' or values.get('facet_by') is None:
        return False
    legend = values.get('legend')
    shared = legend == 'shared' or (isinstance(legend, dict)
                                    and legend.get('mode') == 'shared')
    kind = values.get('type')
    # PHASE_13_116_DF S3 (BUG_DFDRAW_20261210 GHB-02): faceted histograms
    # follow the same rule as profiles.
    is_profile = kind in ('profile', 'hist') or (
        kind is None and values.get('_method') in ('profile', 'hist'))
    bins, quant = values.get('group_by_bins'), values.get('group_by_quantiles')
    by_count = quant is not None or (
        isinstance(bins, (int, np.integer)) and not isinstance(bins, bool))
    facets = values.get('facet_by')
    levels = len(facets) if isinstance(facets, list) else 1
    return bool(shared and is_profile and by_count and levels in (1, 2)
                and values.get('top_k') is None)


def _hist_global_group_edges(drawer, df, group_by, plot_kwargs):
    """PHASE_13_116_DF S3 (BUG_DFDRAW_20261210, GHB-01..GHB-05): one set of
    group intervals for a faceted histogram.

    ``group_by_bins=N`` / ``group_by_quantiles=N`` given as a count are
    resolved once, on the Figure domain ``df`` (the selected and sampled
    rows; rows without a finite group value take no part; the histogram
    ``range=`` plays no part), with the same pandas rule a single histogram
    uses: ``pd.cut(values, N)`` or ``pd.qcut(values, N, duplicates='drop')``.
    The resulting edges replace the count, so every cell runs the existing
    explicit-edges route (PHASE_13_112 F-5): the same intervals, labels and
    colour ranks in every cell, and the existing shared-legend identity
    check.  Explicit edges and categorical groups are already global and
    are left unchanged.

    ``pd.qcut`` closes its first interval on the left; an explicit-edges
    ``pd.cut`` does not.  S3 v0.2 (review finding S3-1/P2-1): the first
    quantile edge is lowered by pandas' own rule for ``cut`` with a count,
    0.1 % of the value span (0.1 % of |minimum| when all values are equal,
    0.001 when they are all 0).  It never passes a data value, so every row
    keeps the interval ``pd.qcut`` gives it.  The former ``nextafter``
    edge was -5e-324 for a minimum of exactly 0, which pandas cannot label.

    Called only when the global scope was asked for, before any Figure
    exists: a group that is not a column, or has no finite value, is
    refused here instead of in the first cell.
    """
    bins = plot_kwargs.get('group_by_bins')
    quantiles = plot_kwargs.get('group_by_quantiles')
    by_count = (quantiles is not None) or (
        isinstance(bins, (int, np.integer)) and not isinstance(bins, bool))
    if not by_count or not isinstance(group_by, str):
        return
    if group_by not in df.columns:
        from .plots._validation import validate_column_references
        validate_column_references(df, {'group_by': group_by},
                                   names=('group_by',), context='hist')
        return
    if bins is not None and quantiles is not None:
        raise ValueError('group_by_bins and group_by_quantiles are exclusive')
    values = df[group_by]
    if values.dtype == np.float16:
        values = values.astype(np.float32)
    if values.dtype.kind not in 'biuf':
        raise ValueError('numeric group binning requires a numeric group_by')
    values = values[np.isfinite(values.to_numpy(dtype=float))]
    if values.empty:
        raise ValueError(
            f'group_by={group_by!r} has no finite value in the selected rows; '
            'global group intervals cannot be computed')
    if quantiles is not None:
        if (isinstance(quantiles, (bool, np.bool_))
                or not isinstance(quantiles, (int, np.integer)) or quantiles < 1):
            raise ValueError('group_by_quantiles must be a positive integer '
                             'count with a global group scope')
        _, edges = pd.qcut(values, q=quantiles, duplicates='drop', retbins=True)
        edges = np.asarray(edges, dtype=float)
        low, high = float(values.min()), float(values.max())
        span = high - low
        if span == 0:
            span = abs(low) if low != 0 else 1.0
        edges[0] = low - 0.001 * span
    else:
        if bins < 1:
            raise ValueError('group_by_bins must be a positive integer count')
        _, edges = pd.cut(values, bins=bins, retbins=True)
        edges = np.asarray(edges, dtype=float)
    plot_kwargs['group_by_bins'] = list(edges)
    plot_kwargs.pop('group_by_quantiles', None)
    # PHASE_13_113_DF F112-02: the legend title names the number of bins
    # the binning produced (duplicate quantile edges collapse).
    parts = getattr(drawer, '_group_legend_title_parts', None)
    if parts is not None:
        drawer._group_legend_title_default = _group_legend_title(
            n_defined=len(edges) - 1, **parts)


def _with_group_legend_title(method):
    """PHASE_13_112_DF F-6: one owner for the group legend title.

    The outermost public ``profile`` / ``hist`` / ``scatter`` call computes
    the title from its arguments before drawing and leaves it in
    ``self._group_legend_title_default``; the Figure legend builders of the
    faceted routes read it, so the layout owner sees the titled legend.
    Axes legends still without a title get it at the exit of the call.
    """
    import functools
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        depth = getattr(self, '_group_title_depth', 0)
        title = binned = names = None
        if depth == 0:
            try:
                bound = signature.bind_partial(self, *args, **kwargs)
            except TypeError:
                bound = None
            values = dict(bound.arguments) if bound is not None else {}
            values.update(values.pop('kwargs', {}) or {})
            values['_method'] = method.__name__
            group_by = values.get('group_by')
            self._group_legend_title_parts = None
            if isinstance(group_by, str):
                n_bins = values.get('group_by_bins')
                n_quant = values.get('group_by_quantiles')
                binned = n_bins is not None or n_quant is not None
                n_defined = None
                if binned:
                    spec = n_bins if n_bins is not None else n_quant
                    n_defined = (spec if isinstance(spec, (int, np.integer))
                                 else max(len(spec) - 1, 0))
                elif group_by in self.df.columns:
                    names = self.df[group_by].dropna().unique()
                parts = dict(name=self._get_label(group_by) or group_by,
                             binned=binned,
                             scope_global=_group_scope_is_global(values),
                             channel=values.get('group_style') or 'color')
                title = _group_legend_title(n_defined=n_defined, **parts)
                # PHASE_13_113_DF F112-02: kept so that the global route can
                # rewrite the count with the number of bins the binning really
                # produced, before the Figure legend is built.
                if binned:
                    self._group_legend_title_parts = parts
            self._group_legend_title_default = title
        self._group_title_depth = depth + 1
        try:
            result = method(self, *args, **kwargs)
        finally:
            self._group_title_depth = depth
            if depth == 0:
                # The global route may have corrected the count (F112-02).
                title = self._group_legend_title_default or title
                self._group_legend_title_default = None
                parts = getattr(self, '_group_legend_title_parts', None)
                self._group_legend_title_parts = None
        if depth == 0 and title and isinstance(result, tuple) and result:
            if binned and parts is not None and not parts['scope_global']:
                # PHASE_13_113_DF F112-02 / S1b (review P1): per-axes binning.
                # Duplicate quantile edges collapse (pd.qcut
                # duplicates='drop'), so a cell can produce fewer bins than
                # requested, and two cells can produce different numbers.
                # The legend of each axes names the number of bins of that
                # axes; a Figure legend names the number common to all cells,
                # or the range when the cells differ.  Without any record (no
                # binning drawn) the requested count stays.
                def _title_for(counts, _parts=parts, _fallback=title):
                    if not counts:
                        return _fallback
                    return _group_legend_title(
                        n_defined=(min(counts), max(counts)), **_parts)

                def _axes_title(ax, _fig_title=None):
                    own = {max(len(e) - 1, 0) for e in
                           getattr(ax, '_dfdraw_group_bin_edges', None) or []}
                    return _title_for(own) if own else _fig_title
                fig_title = _title_for(_realized_group_bin_counts(result[0]))
                _title_group_legends(
                    result[0], title, binned=binned, group_names=names,
                    axes_title=lambda ax: _axes_title(ax, fig_title),
                    figure_title=fig_title, replace={title})
            else:
                _title_group_legends(result[0], title, binned=binned,
                                     group_names=names)
        return result
    return wrapper


def _with_label_post_steps(method):
    """PHASE_13_112_DF: run the in-panel label and legend post-steps once,
    at the exit of the outermost public call (``draw``, ``profile``,
    ``hist``, ``scatter``), when the legend mode of the call is applied:

    * D-6 (``_resolve_level_labels``): level labels of several curves;
    * F-3 (``_move_best_legends_off_text_boxes``): a 'best' legend off the
      fit box and the remaining labels (after D-6, which may remove some).

    ``draw()`` runs the vector loop and applies ``legend=`` after the inner
    ``profile`` calls, so the post-steps must run at its exit, not at theirs.
    """
    import functools

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        depth = getattr(self, '_label_post_depth', 0)
        self._label_post_depth = depth + 1
        try:
            result = method(self, *args, **kwargs)
        finally:
            self._label_post_depth = depth
        if depth == 0 and isinstance(result, tuple) and result:
            _resolve_level_labels(result[0])
            _move_best_legends_off_text_boxes(result[0])
        return result
    return wrapper


def _resolve_level_labels(fig):
    """PHASE_13_112_DF D-6 (AD-2/13.112.DF): in-panel quantile level labels
    ('11%', '90%') of a profile when two or more curves draw the same level.

    * (d) If a visible legend of the panel (its Axes legend or a Figure
      legend) names every level drawn there ('q=11%', 'median', ...: the
      grey entries of AD-8/13.111.DF), the level labels of that panel are
      removed: the legend already says which line style is which level.
    * (b) Otherwise (no legend, legend=False, or a level missing from it)
      every label stays with its own curve, and the curves' labels are
      moved apart along their own lines (curve k of n at the fraction
      0.2 + 0.6 k / (n - 1) of its points instead of all at 0.4), so they
      do not cover each other.
    * A single curve keeps its labels unchanged.

    Only labels tagged by ``plots/profile.py`` are touched; quantile lines,
    their colours and every number are unchanged.  Histogram quantile texts
    exist only when the caller asks for them (``quantile_text=``) and are
    left as they are.

    The rule is evaluated again at the end of every call on the Axes, on all
    labels drawn there so far: AliasDataFrame and the vector loop draw a
    figure through several calls (``same=True``), and only the last one
    sees every curve.  Labels removed by an earlier evaluation are kept on
    the Axes (``_dfdraw_removed_level_labels``) and put back if a later
    evaluation keeps them; each label remembers its first position.
    """
    from matplotlib.colors import to_hex
    if isinstance(fig, (list, tuple)):
        for one in fig:
            _resolve_level_labels(one)
        return
    if not hasattr(fig, 'axes'):
        return
    figure_names = set()
    for legend in getattr(fig, 'legends', ()):
        if legend.get_visible():
            figure_names.update(t.get_text() for t in legend.get_texts())

    def put_back(ax, label):
        if hasattr(ax, '_add_text'):
            ax._add_text(label)
        else:  # pragma: no cover - Matplotlib without Axes._add_text
            ax.add_artist(label)

    def curve_of(label):
        # PHASE_13_112_DF S4-A (review C-S3-02): the curve that drew the
        # label, not its colour (two curves can share a user colour).
        return getattr(label, '_dfdraw_level_curve', None) or to_hex(label.get_color())

    for ax in fig.axes:
        shown = [t for t in ax.texts
                 if getattr(t, '_dfdraw_level_label', None) is not None]
        # PHASE_13_112_DF S4-A (review C-S3-01): a removed label comes back
        # only while its own quantile line is still drawn on these axes
        # (after ax.clear() or a removed line it is forgotten).
        removed = [t for t in getattr(ax, '_dfdraw_removed_level_labels', ())
                   if getattr(t, '_dfdraw_level_line', None) is None
                   or t._dfdraw_level_line in ax.lines]
        if hasattr(ax, '_dfdraw_removed_level_labels'):
            ax._dfdraw_removed_level_labels = removed
        labels = shown + removed
        if not labels:
            continue
        for t in labels:
            if not hasattr(t, '_dfdraw_level_xy0'):
                t._dfdraw_level_xy0 = tuple(t.xy)
        curves = []
        by_level = {}
        for t in labels:
            curve = curve_of(t)
            if curve not in curves:
                curves.append(curve)
            by_level.setdefault(t._dfdraw_level_label, set()).add(curve)
        shared = len(curves) > 1 and any(len(c) > 1 for c in by_level.values())
        names = set(figure_names)
        legend = ax.get_legend()
        if legend is not None and legend.get_visible():
            names.update(t.get_text() for t in legend.get_texts())
        if shared and all(t._dfdraw_level_legend_name in names for t in labels):
            # (d): the legend names every level; no level label in this panel.
            for t in shown:
                t.remove()
            ax._dfdraw_removed_level_labels = labels
            continue
        for t in removed:
            put_back(ax, t)
        ax._dfdraw_removed_level_labels = []
        n = len(curves)
        for t in labels:
            xy = t._dfdraw_level_xy0
            xs, ys = t._dfdraw_level_points
            if shared and len(xs):
                # (b): each curve's labels at their own place on their line.
                k = curves.index(curve_of(t))
                frac = 0.2 + 0.6 * k / (n - 1)
                i = min(int(frac * len(xs)), len(xs) - 1)
                xy = (xs[i], ys[i])
            t.xy = xy
            t.set_position(xy)


def _drawn_data_points(ax):
    """PHASE_13_112_DF S2b (S2-C04): display coordinates of the data drawn
    on ``ax``, for counting what a legend would cover: line vertices,
    collection offsets (scatter points) and segment ends (error bars), and
    patch outline vertices (histogram bars).  Legends and text are not data.
    """
    pts = []
    for line in ax.lines:
        if line.get_visible() and len(line.get_xdata()) > 0:
            xy = line.get_transform().transform(line.get_xydata())
            # PHASE_13_112_DF S4-A (review C-S2b-03): a long straight segment
            # crosses areas between its vertices; sample it every 4 pixels.
            if len(xy) > 1:
                ok = np.all(np.isfinite(xy), axis=1)
                dense = [xy[:1]]
                for a, b, good in zip(xy[:-1], xy[1:], ok[:-1] & ok[1:]):
                    if good:
                        n = int(min(np.hypot(*(b - a)) // 4.0, 2000))
                        if n > 1:
                            t = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
                            dense.append(a + t * (b - a))
                    dense.append(b[None, :])
                xy = np.vstack(dense)
            pts.append(xy)
    for coll in ax.collections:
        if not coll.get_visible():
            continue
        offsets = np.asarray(coll.get_offsets(), dtype=float)
        if offsets.size and offsets.ndim == 2:
            pts.append(coll.get_offset_transform().transform(offsets))
        if hasattr(coll, 'get_segments'):
            for seg in coll.get_segments():
                seg = np.asarray(seg, dtype=float)
                if seg.size:
                    pts.append(coll.get_transform().transform(seg))
    for patch in ax.patches:
        if patch.get_visible():
            verts = patch.get_path().vertices
            if len(verts):
                pts.append(patch.get_transform().transform(verts))
    pts = [p for p in pts if p.ndim == 2 and p.shape[1] == 2]
    if not pts:
        return np.empty((0, 2))
    pts = np.vstack(pts)
    return pts[np.all(np.isfinite(pts), axis=1)]


# Matplotlib location codes tried, in order, when 'best' covers a box:
# upper right, upper left, lower left, lower right, center right,
# center left, upper center, lower center.
_LEGEND_FALLBACK_LOCS = (1, 2, 3, 4, 7, 6, 9, 8)


def _move_best_legends_off_text_boxes(fig):
    """PHASE_13_112_DF F-3: Matplotlib's ``loc='best'`` avoids the data but
    not text, so an Axes legend could be placed over the fit-result box.

    Only legends at 'best' (location code 0) on Axes that hold a framed text
    are looked at, and only one that covers such a text is moved: to the
    first fallback location that covers no framed text, preferring the one
    over the fewest data points.  A legend the caller placed is never moved.
    """
    if isinstance(fig, (list, tuple)):
        for one in fig:
            _move_best_legends_off_text_boxes(one)
        return
    if not hasattr(fig, 'axes'):
        return
    work = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None or getattr(legend, '_loc', None) != 0:
            continue
        boxes = [t for t in ax.texts if t.get_visible() and t.get_text()
                 and t.get_bbox_patch() is not None]
        if boxes:
            work.append((ax, legend, boxes))
    if not work:
        return
    fig.canvas.draw()
    renderer = (fig.canvas.get_renderer()
                if hasattr(fig.canvas, 'get_renderer')
                else fig._get_renderer())
    for ax, legend, boxes in work:
        if not _legend_covers_text(legend, boxes, renderer):
            continue
        choice = _choose_legend_location(ax, legend, boxes, renderer)
        if choice is None:
            # PHASE_13_112_DF S2b (S2-C07), wording S4-A (review R-1): no
            # standard location is free of framed text; keep Matplotlib's
            # choice and say so, naming remedies that work.
            import warnings
            _set_legend_loc(legend, 0)
            warnings.warn(
                'PHASE_13_112 F-3: no legend location inside the axes is free '
                'of framed text (fit box, level labels); the legend stays at '
                "loc='best' and may cover a text box. Remedies: a larger "
                "figsize, legend='shared' (one legend outside the axes), or "
                "another fit box position (set_style({'fit.position': "
                "'lower right'})).",
                UserWarning, stacklevel=4)
        else:
            _set_legend_loc(legend, choice)


def _set_legend_loc(legend, code):
    if hasattr(legend, 'set_loc'):
        legend.set_loc(code)
    else:  # Matplotlib < 3.8
        legend._loc = code


def _legend_covers_text(legend, boxes, renderer, extent=None):
    """Number of framed texts ``boxes`` that the legend covers (2 pt margin)."""
    fig = legend.figure
    pad = 2.0 * fig.dpi / 72.0
    grown = (extent or legend.get_window_extent(renderer)).expanded(1.0, 1.0).padded(pad)
    return sum(1 for t in boxes if t.get_window_extent(renderer).overlaps(grown))


def _choose_legend_location(ax, legend, boxes, renderer):
    """PHASE_13_112_DF F-3: the first standard location (in the order of
    _LEGEND_FALLBACK_LOCS) inside the axes that covers no framed text, with
    the fewest drawn data points under it; None if every location covers a
    framed text.  Leaves the legend at the chosen location (or the last
    tried one; the caller sets the final location)."""
    points = _drawn_data_points(ax)
    frame = ax.get_window_extent(renderer)
    choice = None
    for code in _LEGEND_FALLBACK_LOCS:
        _set_legend_loc(legend, code)
        extent = legend.get_window_extent(renderer)
        if _legend_covers_text(legend, boxes, renderer, extent):
            continue
        if (extent.x0 < frame.x0 - 1 or extent.x1 > frame.x1 + 1
                or extent.y0 < frame.y0 - 1 or extent.y1 > frame.y1 + 1):
            continue
        inside = int(np.count_nonzero(
            (points[:, 0] >= extent.x0) & (points[:, 0] <= extent.x1)
            & (points[:, 1] >= extent.y0) & (points[:, 1] <= extent.y1)))
        if choice is None or inside < choice[1]:
            choice = (code, inside)
            if inside == 0:
                break
    return None if choice is None else choice[0]


def _neutral_quantile_handle(source):
    """PHASE_13_111_DF D-1: legend sample of a quantile level that two or
    more curves share.

    The level is identified by its line style (AD-56/AD-60), not by colour,
    so the sample keeps the real line's style, width and marker and is drawn
    in neutral grey, as the factored legend already draws line-style entries
    (AD-59, ``channels.build_factored_legend``).  This amends the PHASE_13_99
    "real artists only" rule for quantile-level entries only; curve and group
    entries stay real artists.
    """
    from matplotlib.lines import Line2D
    return Line2D([], [], color='gray',
                  linestyle=source.get_linestyle(),
                  linewidth=source.get_linewidth(),
                  marker=source.get_marker(),
                  markersize=source.get_markersize())


def _quantile_level_shared_by_curves(lines):
    """True when one quantile level is drawn in two or more colours, i.e. by
    two or more curves (PHASE_13_111_DF D-1).  A single curve, or levels told
    apart by colour (quantile_style='color'), keep their real samples."""
    from matplotlib.colors import to_hex
    by_level = {}
    for line in lines:
        q = getattr(line, '_dfdraw_quantile', None)
        if q is None or not hasattr(line, 'get_color'):
            continue
        by_level.setdefault(float(q), set()).add(
            to_hex(line.get_color(), keep_alpha=False))
    return any(len(c) >= 2 for c in by_level.values())


def _neutralise_quantile_legend(ax):
    """PHASE_13_111_DF D-1 for an axes legend: one grey sample per quantile
    level when two or more curves draw that level; other entries unchanged."""
    legend = ax.get_legend()
    if legend is None:
        return
    if not _quantile_level_shared_by_curves(ax.lines):
        return
    handles, labels = ax.get_legend_handles_labels()
    curves, levels, done = [], [], set()
    for handle, label in zip(handles, labels):
        q = getattr(handle, '_dfdraw_quantile', None)
        if q is None:
            curves.append((handle, label))
        elif float(q) not in done:
            done.add(float(q))
            levels.append((_neutral_quantile_handle(handle), label))
    if not done:
        return
    # Curves first, then the quantile levels, as in the faceted composer.
    entries = curves + levels
    ax.legend([h for h, _ in entries], [l for _, l in entries],
              loc=get_style_value("legend.loc", "best"))


def _grid_stats_per_expression(stats_grid, expressions, facet_cols):
    """PHASE_13_116_DF S2 (Architect decision 8): the statistics of a
    histogram vector on a grid of two facet columns, in the structure the
    one-facet vector histogram returns (PHASE_13_103): one dict per
    expression, in expression order, with the statistics of every cell under
    ``per_group``.  The cell key is the exact (row value, column value) pair
    of the facet classification (intervals stay intervals), never the
    rounded heading text.  An empty cell gives ``{'n': 0, 'empty': True}``
    for every expression."""
    cells = [key for key in stats_grid if isinstance(key, tuple)]
    out = []
    for k, expr in enumerate(expressions):
        per_cell = {}
        for key in cells:
            cell = stats_grid[key]
            if isinstance(cell, list) and k < len(cell):
                per_cell[key] = cell[k]
            elif isinstance(cell, dict) and cell.get('empty'):
                per_cell[key] = {'n': 0, 'empty': True}
            else:
                # Never seen: every drawn cell returns one entry per
                # expression.  A wrong attribution would be a silent wrong
                # number, so stop instead.
                raise RuntimeError(
                    'PHASE_13_116 internal: cell statistics of the vector '
                    f'histogram grid have an unexpected form at {key!r}')
        out.append({
            'n_groups': len(cells), 'groups': list(cells),
            'per_group': per_cell, 'faceted': True,
            'facet_by': list(facet_cols), 'expression': expr,
            'expression_index': k, 'facet_mode': 'grid',
            'n_total': int(sum(v.get('n', 0) for v in per_cell.values()
                               if isinstance(v, dict))),
        })
    return out


def _compose_facet_semantic_legend(fig, axes, *, expressions=(),
                                   paired_x_exprs=None,
                                   quantiles=None, legend_spec=None,
                                   existing=None, group_order=None,
                                   default_title=None):
    """PHASE_13_99: one Figure legend composer for 1-D and 2-D facets.

    Preserve the source artists' actual line/marker/color styles.  Aggregate
    identities across all panels (including sparse panels), prefer rendered
    vector artist identities, and factor repeated quantile labels.  The
    returned Legend is placed later by the common Figure positioner.
    """
    from matplotlib.legend import Legend
    if legend_spec is None or legend_spec.get('mode') != 'shared':
        return existing

    from matplotlib.legend_handler import HandlerTuple
    axes = [ax for ax in np.asarray(axes).flat if ax.get_visible()]
    # Existing Figure legend owns globally resolved groups/statistics on N-D
    # plots; retain those physical proxies rather than guessing from one cell.
    prior = existing if existing is not None else next(iter(fig.legends), None)
    base = []
    if prior is not None:
        artists = getattr(prior, 'legend_handles', None)
        if artists is None:
            # Legacy Matplotlib only: avoid eagerly accessing deprecated
            # legendHandles when legend_handles already exists.
            artists = getattr(prior, 'legendHandles', ())
        base = list(zip(artists, [t.get_text() for t in prior.get_texts()]))

    # Actual rendered handles from *all* panels, not the first available cell.
    rendered = []
    # The grouped profile renderer owns authoritative semantic identifiers.
    # In group×vector×quantile mode the public labels identify only groups;
    # quantile Lines are '_childN' and cannot be reconstructed from text.
    semantic_lines = []
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        rendered.extend((h, str(l)) for h, l in zip(handles, labels))
        for line in ax.lines:
            semantic = getattr(line, '_dfdraw_facet_semantic', None)
            if isinstance(semantic, dict):
                semantic_lines.append((line, semantic))

    # De-duplicate by semantic identity, not by artist count.  For vector
    # expressions, the low-level profile labels are often '<expr> vs <x>'.
    # Their actual handles determine the color/marker; no fabricated proxies.
    chosen = []
    used = set()
    for branch_i, expr in enumerate(expressions):
        name = str(expr)
        # PHASE_13_100: label the actual paired X/Y branch, without changing
        # the y-expression identity used to find the rendered source artist.
        display_name = (f'{name} vs {paired_x_exprs[branch_i]}'
                        if paired_x_exprs is not None else name)
        # The existing 2-D coordinator's factored vector proxy may encode
        # expression by marker (while the line color denotes group). Prefer
        # that Figure-global assignment rather than a first-cell group color.
        # Prefer a real grouped central line over an approximated 2-D
        # historical proxy; its marker/linestyle is the actual channel style.
        found = next(((h, name) for h, semantic in semantic_lines
                      if semantic.get('kind') == 'expression'
                      and semantic.get('expression') == name), None)
        if found is None:
            found = next(((h, name) for h, label in base if label == name), None)
        if found is None:
            found = next(((h, name) for h, label in rendered
                          if label == name or label.startswith(name + ' vs ')), None)
        if found and name not in used:
            chosen.append((found[0], display_name))
            used.add(name)
            used.add(display_name)
    for handle, label in base:
        if label not in used:
            chosen.append((handle, label))
            used.add(label)

    # PHASE_13_108 v0.2: the Figure legend replaces the cell legends, so it
    # keeps every identity they named.  Group names of a grouped profile
    # with discrete quantiles were dropped by v0.1 (only the quantile
    # entries were kept, so the group colours lost their names).  Quantile
    # entries are composed below by their numeric level.
    if not expressions:
        quantile_names = set()
        if quantiles:
            quantile_names = {('median' if is_median_level(q) else f'q={text}')
                              for q, text in
                              quantile_percent_labels(quantiles).items()}
        for ax in axes:
            cell_legend = ax.get_legend()
            if cell_legend is None:
                continue
            for text in cell_legend.get_texts():
                label = text.get_text()
                if (not label or label.startswith('_') or label in used
                        or label in quantile_names):
                    continue
                handle = next((h for h, candidate in rendered
                               if candidate == label), None)
                if handle is not None:
                    chosen.append((handle, label))
                    used.add(label)

    # Quantile styles must be drawn, not constructed from assumed line colors.
    # Preserve first actually rendered instance of each semantic quantile,
    # independently of sparse panels and repeated expression branches.
    if quantiles:
        # PHASE_13_108 v0.2: identity is the numeric level, not its text.
        # Names come from the whole requested set, so different levels
        # never share one; 'median' is exactly 0.5.
        q_names = quantile_percent_labels(quantiles)
        tagged = [line for ax in axes for line in ax.lines
                  if getattr(line, '_dfdraw_quantile', None) is not None]
        used_levels = set()
        for q in quantiles:
            q = float(q)
            if q in used_levels:
                continue
            label = ('median' if is_median_level(q)
                     else f'q={q_names[q]}')
            # Authoritative grouped-quantile identity takes priority over
            # anonymous Matplotlib labels. No quantile proxy is invented:
            # every handle below is an actual Line2D drawn by profile.py.
            grouped_source = [h for h, semantic in semantic_lines
                              if semantic.get('kind') == 'quantile'
                              and semantic.get('quantile') == q]
            source = (grouped_source or
                      [line for line in tagged if line._dfdraw_quantile == q] or
                      [h for h, candidate in rendered if candidate == label])
            if source and label not in used:
                used_levels.add(q)
                # A vector quantile's color can differ between its expression
                # branches. Represent both *actual* rendered styles under
                # one semantic quantile label, rather than showing a single
                # misleading first-branch color or fabricating a black line.
                unique = []
                styles_seen = set()
                for handle in source:
                    if not hasattr(handle, 'get_color'):
                        continue
                    key = (str(handle.get_color()),
                           str(handle.get_linestyle()),
                           str(handle.get_marker()))
                    if key not in styles_seen:
                        styles_seen.add(key)
                        unique.append(handle)
                    if len(unique) >= max(1, len(expressions)):
                        break
                # Group color is independently encoded by the existing
                # group proxies. For grouped quantiles choose one *real*
                # representative q line; combining different group colors
                # in one q legend glyph would conflate the factored channels.
                handle = (grouped_source[0] if grouped_source else
                          tuple(unique) if len(unique) > 1 else
                          unique[0] if unique else source[0])
                # PHASE_13_111_DF D-1: a level drawn by two or more curves
                # is shown once, in its line style, in neutral grey.
                if (not grouped_source and unique
                        and _quantile_level_shared_by_curves(source)):
                    handle = _neutral_quantile_handle(unique[0])
                chosen.append((handle, label))
                used.add(label)
    if not chosen:
        for handle, label in rendered:
            if label not in used:
                chosen.append((handle, label))
                used.add(label)
    if not chosen:
        return prior
    # PHASE_13_112_DF F-4: group entries collected cell by cell follow the
    # first cell that shows them; list them in the global group order (the
    # order their colours follow, 13.111 CR-1), in the same legend slots.
    if group_order:
        rank = {}
        for i, g in enumerate(group_order):
            rank.setdefault(str(g), i)
            rank.setdefault(interval_display_text(g), i)
        slots = [i for i, (_, label) in enumerate(chosen) if label in rank]
        ordered = sorted((chosen[i] for i in slots), key=lambda e: rank[e[1]])
        for i, entry in zip(slots, ordered):
            chosen[i] = entry
    else:
        # PHASE_13_112_DF S2b (S2-C01): intervals computed per cell have no
        # call-wide order list; collected cell by cell they follow the first
        # cell that shows them.  List them by their lower edge instead.
        slots = [i for i, (_, label) in enumerate(chosen)
                 if _INTERVAL_NAME.match(label)]
        if len(slots) > 1:
            def _lower(label):
                try:
                    return float(re.findall(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?',
                                            label)[0])
                except (IndexError, ValueError):
                    return float('inf')
            ordered = sorted((chosen[i] for i in slots), key=lambda e: _lower(e[1]))
            for i, entry in zip(slots, ordered):
                chosen[i] = entry

    # Preserve a semantically meaningful existing Figure legend title, e.g.
    # the original group_by variable from PHASE_13_98.
    title = legend_spec.get('title')
    if title is None and prior is not None:
        title = prior.get_title().get_text() or None
    # PHASE_13_112_DF F-6: otherwise the group legend title of the call.
    if title is None and any(not _NON_GROUP_ENTRY.match(label)
                             for _, label in chosen):
        title = default_title
    for ax in axes:
        for artist in tuple(ax.get_children()):
            if isinstance(artist, Legend):
                artist.remove()
    for old in tuple(fig.legends):
        old.remove()

    user_loc = legend_spec.get('loc')
    placement = {
        'loc': user_loc or 'upper center',
        'ncol': legend_spec.get('ncol') or min(len(chosen), 8),
        'frameon': legend_spec.get('frameon', False),
        # PHASE_13_119_DF STYLE-1a: an explicit size wins; else the style.
        'fontsize': legend_spec.get('fontsize') or get_style_value('legend.facet_figure_fontsize', 9),
        'title': title,
    }
    anchor = legend_spec.get('bbox_to_anchor')
    if anchor is not None:
        placement['bbox_to_anchor'] = anchor
    elif user_loc is None:
        placement['bbox_to_anchor'] = (.5, .95)
    # PHASE_13_103 B3: choose automatic legend columns using the *rendered*
    # glyph width, not just the number of identities. A factored 2+5+3
    # legend can exceed even a wide Figure while still fitting in eight
    # nominal columns. The semantic handles and their order are unchanged.
    legend_handles = [h for h, _ in chosen]
    legend_labels = [label for _, label in chosen]

    def create_legend():
        return fig.legend(legend_handles, legend_labels,
                          handler_map={tuple: HandlerTuple(ndivide=None)},
                          **placement)

    legend = create_legend()
    if legend_spec.get('ncol') is None:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        horizontal_margin = 5.0 * fig.dpi / 72.0
        allowed_width = max(1., fig.bbox.width - 2 * horizontal_margin)
        while (legend.get_window_extent(renderer).width > allowed_width
               and placement['ncol'] > 1):
            legend.remove()
            placement['ncol'] -= 1
            legend = create_legend()
    return legend

def _apply_global_group_legend_override(fig, legend, show_legend):
    """Honor explicit legend controls after a factored global-group render.

    In particular, the pre-existing legend applier only removes Axes legends;
    a 13.94/13.95 Figure legend must also respect legend=False. Explicit
    all/first requests are restored from actual plotted artists, never from
    fabricated category intervals.
    """
    spec = _normalize_legend_spec(legend, show_legend)
    if spec is None or spec['mode'] == 'shared':
        return
    mode = spec['mode']
    for artist in tuple(fig.legends):
        artist.remove()
    if mode == 'none':
        from matplotlib.legend import Legend
        for ax in fig.axes:
            for artist in tuple(ax.get_children()):
                if isinstance(artist, Legend):
                    artist.remove()
        return
    if mode not in ('all', 'first'):
        return
    first_only = mode == 'first'
    created = False
    for ax in fig.axes:
        if first_only and created:
            break
        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            continue
        ax.legend(handles, labels,
                  **{key: value for key, value in spec.items()
                     if key != 'mode' and value is not None})
        created = True


# =============================================================================
# Phase 13.1.DF: PyArrow Detection
# =============================================================================

try:
    import pyarrow as pa
    _PYARROW_AVAILABLE = True
except ImportError:
    _PYARROW_AVAILABLE = False
    pa = None


def _is_pyarrow_table(obj) -> bool:
    """Check if object is a PyArrow Table (safe when PyArrow not installed)."""
    return _PYARROW_AVAILABLE and isinstance(obj, pa.Table)


# Type alias for return value
DrawResult = Tuple[Any, Any, Dict[str, Any]]  # (fig, ax, stats)


# =============================================================================
# Phase 13.52.DF — Declarative Overlay Capability (v1.5 spec)
# =============================================================================
# Module-level constants for the overlay engine (DFDraw.overlay) and string
# desugar (DFDraw._desugar_overlay). See PHASE_13_52_OverlayProposal_v1_5.md.

# Density base layers — own a colorbar, must be position 0 of layers list.
_OVERLAY_DENSITY = {"hist2d", "hexbin", "profile2d"}

# Overlay layers (non-density) — render on top of the density base.
_OVERLAY_OVERLAYS = {"profile", "scatter"}

# Full allowed set for any layer position in overlay().
# v1.5.1 P1-A (GPT11/GPT13/GPT14 panel finding): the prior implementation
# validated only via `hasattr(self, t)`, which accepts ANY DFDraw method
# (hist, draw, overlay, _desugar_overlay, ...). The error message claimed
# a whitelist but the check was permissive. Use this set for the actual
# membership check so the contract matches the documented behavior.
_OVERLAY_ALLOWED = _OVERLAY_DENSITY | _OVERLAY_OVERLAYS

# Whole-plot kwargs — when present in the string sugar form, replicated to
# every layer instead of routed to one. (E.g. `selection=` is a global filter,
# not a per-layer rendering choice.)
_OVERLAY_WHOLE_PLOT = {
    "selection", "sample", "nan_policy",
    "selection_vector", "weights_vector",
}

# Faceting/share params — rejected at engine entry on BOTH surfaces. Faceted
# overlays are Phase 13.53 scope; overlay() composes onto one shared axes and
# cannot consume the ndarray-of-axes returned by faceted primitives. See
# spec Appendix C (reproduced by 3/5 v1.4 reviewers) — without this guard the
# combination crashes deep in profile.py:450 with an opaque AttributeError.
_OVERLAY_NO_FACET = {
    "facet_by", "facet_by_bins", "facet_by_quantiles", "facet",
    "share_x", "share_y", "share_across_figures",
}

# Guard-only params — present in a method's signature ONLY to raise a clean
# ValueError when the user passes them (Phase 13.51 S-7/S-8 guards), NOT to
# actually render anything. Routing-ownership inference in _desugar_overlay
# must EXCLUDE these to honor the spec §1.4 promise "fit→profile" — the spec
# was authored before Phase 13.51 added fit= as a hist2d guard.
#
# §6.1 finding (Phase 13.52 v1.5 implementation): without this exclusion,
# `d.draw("y:x", type="hist2d+profile", fit="gauss")` would route `fit` to
# hist2d (base, shared signature), tripping hist2d's S-8 guard. Excluding
# fit/range/facet_by from hist2d/hexbin sigs makes them resolve as
# profile-unique (their true owner) per spec intent.
_OVERLAY_GUARD_PARAMS = {
    "hist2d": {"fit"},                       # Phase 13.51 S-8 fit guard
    "hexbin": {"range", "facet_by"},         # Phase 13.51 FIX1 + S-7 guards
}


def _overlay_kw(layer: Dict[str, Any]) -> Dict[str, Any]:
    """Extract kwargs from a layer dict, excluding the 'type' discriminator.

    Phase 13.52 W-1 (v1.5): defined as a module-level helper, not a
    comment-only placeholder — calling an undefined `_kw` inside overlay()
    would NameError on first test run (the §10.7-class trap).
    """
    return {k: v for k, v in layer.items() if k != "type"}



# =============================================================================
# Phase 13.41.DF v1.6 — Multi-dimensional faceting helpers
# =============================================================================
# Convention LOCKED (matches numpy/pandas (n_rows, n_cols, ...) shape):
#   facet_by[0] = ROW dimension     (vertical within each figure)
#   facet_by[1] = COLUMN dimension  (horizontal within each figure)
#   facet_by[2] = FIGID dimension   (separate figures, one per value)
#   facet_by[3+] → NotImplementedError
#
# Locked by §9.FBY.6 (2D row/col convention) + §9.FBY.11 (3D figID).
# =============================================================================

def _validate_share_axis_value(share, name):
    """Validate share_x / share_y values per Phase 13.41 v1.2 CP0-2.
    
    Valid values: 'all', 'row', 'col', 'none'.
    """
    if share not in ('all', 'row', 'col', 'none'):
        raise ValueError(
            f"{name} must be one of 'all'/'row'/'col'/'none', got {share!r}"
        )


def _to_mpl_share(share):
    """Map dfdraw share_x/share_y value → matplotlib plt.subplots(sharex/sharey).
    
    Phase 13.41.DF v1.2 CP0-1 — symmetric for both axes (was BUGGY in v1.1):
      'all'  → True   (all cells share)
      'row'  → 'row'  (cells in same row share)
      'col'  → 'col'  (cells in same column share)
      'none' → False  (no sharing)
    
    Verified by execution: plt.subplots(sharex='row') correctly links cells
    in the same row; sharex=False links nothing. The v1.1 bug ({'row': False})
    caused share_x='row' to silently disable sharing — Hard Constraint #3.
    Locked by §9.FBY.12 (share_x='row') + §9.FBY.19 (share_x='col' symmetry).
    """
    return {'all': True, 'row': 'row', 'col': 'col', 'none': False}[share]


def _normalize_facet_args(facet_by, facet_by_bins, facet_by_quantiles):
    """Convert all facet_by forms to canonical list-of-N representation.
    
    Phase 13.41.DF v1.6 (matches §4 spec).
    
    Returns: (facet_list, bins_list, quantiles_list) — all lists of length N.
    
    Raises:
      NotImplementedError for N > 3 (visualization deferred)
      ValueError on length mismatch between facet_by and bins/quantiles lists
    """
    # Coerce facet_by to list
    if isinstance(facet_by, str):
        facet_list = [facet_by]
    elif isinstance(facet_by, list):
        facet_list = list(facet_by)
    else:
        raise ValueError(
            f"facet_by must be str or list of str, got {type(facet_by).__name__}: "
            f"{facet_by!r}"
        )
    n = len(facet_list)
    
    if n == 0:
        raise ValueError("facet_by list cannot be empty")
    if n > 3:
        raise NotImplementedError(
            f"facet_by length {n} > 3. Up to 3 dimensions supported: "
            f"[row, col, figID]. For more dimensions, use group_by overlay "
            f"inside cells. Got: facet_by={facet_by!r}"
        )
    
    # Coerce bins (CP2-A v1.4 note: int broadcasts to first dim only)
    if facet_by_bins is None:
        bins_list = [None] * n
    elif isinstance(facet_by_bins, (int, np.integer)) and not isinstance(facet_by_bins, bool):
        # int form: apply to first dim, others None
        bins_list = [int(facet_by_bins)] + [None] * (n - 1)
    elif isinstance(facet_by_bins, list):
        bins_list = list(facet_by_bins)
        if len(bins_list) != n:
            raise ValueError(
                f"facet_by has {n} dimensions; facet_by_bins must have {n} "
                f"elements (got {len(bins_list)}). "
                f"Got: facet_by={facet_by!r}, facet_by_bins={facet_by_bins!r}"
            )
    else:
        raise ValueError(
            f"facet_by_bins must be int, list, or None; got "
            f"{type(facet_by_bins).__name__}: {facet_by_bins!r}"
        )
    
    # Coerce quantiles
    if facet_by_quantiles is None:
        quantiles_list = [None] * n
    elif isinstance(facet_by_quantiles, list):
        # Could be List[float] (1D form) or List[List[float]] (per-dim form)
        if n == 1:
            # 1D — accept either form for backward compat
            if all(isinstance(q, (int, float, np.number)) for q in facet_by_quantiles):
                quantiles_list = [facet_by_quantiles]
            else:
                quantiles_list = list(facet_by_quantiles)
        else:
            # N-D — must be List[List[float]] or List[None]
            quantiles_list = list(facet_by_quantiles)
            if len(quantiles_list) != n:
                raise ValueError(
                    f"facet_by has {n} dimensions; facet_by_quantiles must "
                    f"have {n} elements (got {len(quantiles_list)}). "
                    f"Got: facet_by={facet_by!r}, "
                    f"facet_by_quantiles={facet_by_quantiles!r}"
                )
    else:
        raise ValueError(
            f"facet_by_quantiles must be list or None; got "
            f"{type(facet_by_quantiles).__name__}: {facet_by_quantiles!r}"
        )
    
    return facet_list, bins_list, quantiles_list


def _safe_cut_series(series, bins=None, quantiles=None):
    """pd.cut/pd.qcut wrapper that upcasts float16 first.

    PHASE_13_76_DF Bug A: pandas Index construction does not support float16
    ("NotImplementedError: float16 indexes are not supported"), which crashes
    any facet_by= whose facet column comes from a half-precision ROOT branch.
    Both the cut and qcut paths are affected, so both route through here.
    """
    if series.dtype == np.float16:
        series = series.astype(np.float32)
    if quantiles is not None:
        return pd.qcut(series, q=quantiles, duplicates='drop')
    return pd.cut(series, bins=bins)


def _classify_facet_dim(df, col, bins=None, quantiles=None):
    """Single authoritative classification of one facet dimension against the
    FULL df. Returns (bin_series_or_None, ordered_values).

    PHASE_13_76_DF Bug B: labels and per-cell masks must come from ONE
    classification of the full frame, so they cannot diverge.
    """
    if bins is None and quantiles is None:
        return None, _resolve_facet_values(df, col)
    bin_series = _safe_cut_series(df[col], bins=bins, quantiles=quantiles)
    return bin_series, list(bin_series.cat.categories)


def _resolve_facet_values(df, col, bins=None, quantiles=None,
                          facet_order=None):
    """Resolve a facet dimension's column + binning into a list of value-groups.
    
    Phase 13.41.DF v1.6 §4 (CP2-A: NEW helper, not pre-existing).
    
    Returns: list of values (scalars for discrete; pd.Interval objects for binned).
    """
    if bins is None and quantiles is None:
        # PHASE_13_93 Stage A: a categorical's declared order is scientific
        # metadata. Restrict to observed non-null levels; preserve the legacy
        # sorted fallback for ordinary (non-categorical) columns.
        observed = df[col].dropna().unique().tolist()
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            values = [v for v in df[col].cat.categories if v in observed]
        else:
            try:
                values = sorted(observed)
            except TypeError:
                values = observed
        if facet_order is not None:
            if (not isinstance(facet_order, (list, tuple))
                    or len(facet_order) != len(set(facet_order))):
                raise ValueError(f"facet_order for {col!r} must be an ordered list of distinct values")
            unknown = [v for v in facet_order if v not in observed]
            omitted = [v for v in observed if v not in facet_order]
            if unknown or omitted:
                raise ValueError(
                    f"facet_order for {col!r} must enumerate the observed "
                    f"category values exactly; unknown={unknown!r}, omitted={omitted!r}")
            return list(facet_order)
        return values
    if facet_order is not None:
        raise ValueError(f"facet_order for binned dimension {col!r} is unsupported")
    
    bin_series = _safe_cut_series(df[col], bins=bins, quantiles=quantiles)
    
    # Return the Categorical's categories (Intervals) in sorted order
    return list(bin_series.cat.categories)


def _filter_facet_value(df, col, value, bins=None, quantiles=None):
    """Filter df to rows matching a single facet value.
    
    Phase 13.41.DF v1.2 CP1-3 — discrete vs binned distinction:
    - Discrete (bins+quantiles both None): df[df[col] == value]
    - Binned (one of them set): reconstruct cut series, filter by Interval
    """
    if bins is None and quantiles is None:
        return df[df[col] == value]
    
    bin_series = _safe_cut_series(df[col], bins=bins, quantiles=quantiles)
    
    mask = (bin_series == value)
    return df[mask.fillna(False) if mask.dtype == object else mask]


# Phase 13.46.DF C-2: ROOT-convention plot-type aliases. Applied before the
# type-dispatch ladder in DFDraw.draw so e.g. ROOT's "histo" maps to "hist".
# Kept as a module-level dict so it is greppable and trivially extensible.
_TYPE_ALIASES = {'histo': 'hist'}

# Phase 13.57.DF AF-4: single live source for the "Unknown plot type" message
# (the dispatch accepts everything below; the pre-13.57 message string was a
# stale hand-maintained list that omitted profile2d — same failure class as
# the 13.55 D-1 dispatch whitelist, fixed the same way: one registry).
_DRAW_TYPE_NAMES = (
    'scatter', 'hist', 'hist2d', 'profile', 'profile2d', 'scatter3d', 'hexbin',
)

# Phase 13.57.DF AF-2' (K-1/K-3): vocabulary sets for the C-7 typo guard now
# shared by draw() AND the typed methods.
#
# _MPL_PASSTHROUGH_KWARGS — matplotlib style vocabulary passed verbatim
# (PRINCIPLES P-5 / proposal section 4.12 "the pass-through that already
# works"). These MUST never warn: the production corpus uses linestyle x8,
# markersize x6, linewidth x3 (K-5 zero-warning gate). This also fixes a
# latent pre-13.57 draw()-surface footgun: linestyle/linewidth were not in
# the C-7 known set and warned spuriously on the raw draw() surface.
_MPL_PASSTHROUGH_KWARGS = frozenset({
    'linestyle', 'linewidth', 'markersize', 'marker', 'alpha', 'color',
    'cmap', 'label', 'zorder', 'capsize', 'elinewidth', 'edgecolor',
    'facecolor', 'markeredgecolor', 'markerfacecolor', 'rasterized',
    'ls', 'lw', 'ms', 'mec', 'mfc', 'c', 's', 'gridsize', 'mincnt',
})

# Cross-surface vocabulary: legitimate on sibling surfaces (draw_batch /
# draw_figures / ADF) and occasionally travelling through **kwargs; never a
# typo, never an error.
_CROSS_SURFACE_KWARGS = frozenset({
    'on_error', 'save_dir', 'save_format', 'verbose', 'dpi',
    'close_figures', 'entry_begin', 'entry_end',
})

# PHASE_13_93 Stage A: these are Figure/facet-coordinator controls, not
# Matplotlib artist properties. They may travel via **kwargs through typed
# draw doors, but must never reach an individual plot renderer.
_ND_FACET_PRESENTATION_KWARGS = frozenset({
    'facet_order', 'facet_labels', 'shared_xlabel', 'shared_ylabel',
    'figure_margins', 'subplot_spacing',
    'color_display', 'max_legend_categories',
})



# PHASE_13_108_DF: Figure-level texts that dfdraw writes itself (automatic
# shared titles and the automatic suptitle) must fit inside the Figure.
# A long expression is first wrapped at an operator boundary (every character
# kept, nothing abbreviated), then reduced in size down to a readable
# minimum.  Explicit caller strings are never changed; for them the
# positioner's existing diagnostic warns instead.
# PHASE_13_114_DF: the limits are the style keys text_fit.* (plots/_text_fit.py);
# these names keep the PHASE_13_108 defaults for readers of older code.
_FIT_MIN_FONTSIZE = 7.0
_WRAP_BREAK_CHARS = '/*+-, '


def _wrap_text_line(line, parts, break_chars=None, min_fragment=None):
    """Split ``line`` into ``parts`` pieces after break characters (style key
    text_fit.break_chars), as close as possible to equal lengths; no new line
    shorter than text_fit.min_fragment_chars; a break after a space keeps the
    space (PHASE_13_114_DF).  None if there are not enough usable breaks."""
    return _tf.wrap_text_line(line, parts, break_chars, min_fragment)


def _fit_text_to_extent(text, renderer, limit_px, along, **kwargs):
    """Make ``text`` no longer than ``limit_px`` along 'x' (width) or 'y'
    (height) with the steps of text_fit.strategy (default: wrap, then
    shrink).  Returns True if it fits afterwards (PHASE_13_114_DF)."""
    return _tf.fit_text_to_extent(text, renderer, limit_px, along, **kwargs)


def _fit_whole_selection_title(fig, suptitle, kept_whole):
    """PHASE_13_114_DF B114-06: when the selection subtitle was kept whole
    (the start code cut it to '...'), wrap and shrink the automatic Figure
    title to the Figure width at once.  Titles that were not cut are left to
    the existing PHASE_13_108 fit, so they do not change."""
    _mark_automatic(suptitle)
    if kept_whole and suptitle is not None:
        renderer = fig.canvas.get_renderer()
        gap = 4.0 * fig.dpi / 72.0
        _fit_text_to_extent(suptitle, renderer, fig.bbox.width - 2 * gap, 'x')


class _MetadataLabel(str):
    """An axis title that came from the data source (the AliasDataFrame axis
    title), not from the caller.  It travels as an ordinary string; dfdraw may
    fit its size and line breaks, never its wording (PHASE_13_114_DF)."""


def _caller_label(value):
    """True for an xlabel=/ylabel= string the caller passed (never fitted)."""
    return value is not None and not isinstance(value, _MetadataLabel)


def _full_text(text):
    """The text before any fit (PHASE_13_114_DF B114-04; S1b C04: not an old
    original once the text object shows a new text)."""
    return _tf.full_text(text)


def _mark_automatic(*texts, role=None):
    """Mark texts that dfdraw wrote itself; only these are fitted.  ``role``
    names a Figure-level text in the warning (S1b C01), for example
    'column heading 2'."""
    for text in texts:
        if text is not None:
            text._dfdraw_auto_text = True
            if role is not None:
                text._dfdraw_role = role


def _figure_text_role(fig, text):
    """What a Figure-level text is, for the warning (S1b C01)."""
    role = getattr(text, '_dfdraw_role', None)
    if role:
        return role
    for attribute, name in (('_suptitle', 'Figure title'), ('_supxlabel', 'shared x title'),
                            ('_supylabel', 'shared y title')):
        if text is getattr(fig, attribute, None):
            return name
    return 'Figure text'


def _panel_text_entries(panels):
    """(axes, text, along, role) for every non-empty automatic panel text."""
    out = []
    n = len(panels)
    for k, ax in enumerate(panels):
        for text, along, role in ((ax.title, 'x', f'panel title {k + 1} of {n}'),
                                  (ax.xaxis.label, 'x', f'x label of panel {k + 1}'),
                                  (ax.yaxis.label, 'y', f'y label of panel {k + 1}')):
            if text.get_text() and getattr(text, '_dfdraw_auto_text', False):
                out.append((ax, text, along, role))
    return out


# The one layout pass makes the panels smaller: mostly lower (room for the
# titles, the x labels and the Figure title), little narrower (the y labels
# and tick labels are there before it).  So before it a y label is fitted to
# this share of the panel height, a title or x label to the whole width;
# after it a text may only shrink (B114-01).
_PRE_LAYOUT_HEIGHT_SHARE = 0.85
_PERPENDICULAR_SHARE = 0.25


def _fit_panel_texts_before_layout(fig, panels, *, skip_x=False, skip_y=False,
                                   width_share=1.0, max_y_across_px=None):
    """PHASE_13_114_DF B114-01: before the one tight_layout, fit every
    automatic panel text along its own direction (panel width for titles and
    x labels, panel height for y labels), so the layout can make room.
    ``max_y_across_px`` (a route without a layout pass): a wrapped y label may
    be at most this wide, because nothing can widen the gutter between the
    panels."""
    policy = _tf.text_fit_policy()
    if not policy['strategy'] or not panels:
        return
    renderer = fig.canvas.get_renderer()
    for ax, text, along, _ in _panel_text_entries(panels):
        if (skip_x and text is ax.xaxis.label) or (skip_y and text is ax.yaxis.label):
            continue
        frame = ax.get_window_extent(renderer)
        limit = (_PRE_LAYOUT_HEIGHT_SHARE * frame.height if along == 'y'
                 else width_share * frame.width)
        # A wrap may not make a title taller, or a y label wider, than a
        # quarter of its panel: the one layout pass could not make that room.
        across = _PERPENDICULAR_SHARE * (frame.width if along == 'y' else frame.height)
        if along == 'y' and max_y_across_px is not None:
            across = min(across, max_y_across_px)
        _fit_text_to_extent(text, renderer, limit, along, policy=policy,
                            steps=('wrap', 'shrink'), max_perp_px=across)


def _fit_row_headings_before_layout(fig, texts, *, shared_ylabel_text=None,
                                    default_left=0.10, fontsize=10.0,
                                    max_share=0.35):
    """PHASE_13_114_DF: fit the 2-D row headings (and measure the shared Y
    title that goes left of them) before the one layout pass, and return
    ([(fitted text, size)], left edge of the layout rectangle).  The left
    edge grows from ``default_left`` only as far as the headings need, at
    most ``max_share`` of the Figure width."""
    policy = _tf.text_fit_policy()
    renderer = fig.canvas.get_renderer()
    width = fig.bbox.width
    gap = 4.0 * fig.dpi / 72.0
    fitted, widest = [], 0.0
    for text in texts:
        probe = fig.text(0, 0, text, fontsize=fontsize, ha='right', va='center')
        _fit_text_to_extent(probe, renderer, 0.25 * width, 'x', policy=policy)
        fitted.append((probe.get_text(), probe.get_fontsize()))
        widest = max(widest, probe.get_window_extent(renderer).width)
        probe.remove()
    label_width = 0.0
    if shared_ylabel_text:
        probe = fig.supylabel(shared_ylabel_text, x=0.007)
        _fit_text_to_extent(probe, renderer, 0.80 * fig.bbox.height, 'y', policy=policy)
        label_width = probe.get_window_extent(renderer).width
        probe.remove()
        fig._supylabel = None
    need = (widest + label_width + 4.0 * gap) / width
    return fitted, min(max(default_left, need), max_share)


def _text_fit_problems(fig, panels, renderer):
    """Every panel text longer than its panel, every text off the Figure, two
    texts overlapping, a y label reaching another panel.  Legends and tick
    labels are not checked (S1b C02: the one layout pass keeps them clear; a
    test measures it).  Returns [(text, role, problem, other text or None)],
    for example (t, 'column heading 2', 'is off the Figure', None)."""
    width, height = fig.bbox.width, fig.bbox.height
    items = []
    for k, ax in enumerate(panels):
        frame = ax.get_window_extent(renderer)
        for text, limit, along, role in (
                (ax.title, frame.width, 'x', f'panel title {k + 1}'),
                (ax.yaxis.label, frame.height, 'y', f'y label of panel {k + 1}'),
                (ax.xaxis.label, frame.width, 'x', f'x label of panel {k + 1}')):
            if text.get_text():
                box = text.get_window_extent(renderer)
                size = box.height if along == 'y' else box.width
                items.append((text, role, box, size > limit + 1.0, ax))
    for text in fig.texts:
        if text.get_visible() and text.get_text():
            items.append((text, _figure_text_role(fig, text),
                          text.get_window_extent(renderer), False, None))
    found = []
    for text, role, box, too_long, _ in items:
        if too_long:
            found.append((text, role, 'is longer than its panel', None))
        if box.x0 < -1 or box.x1 > width + 1 or box.y0 < -1 or box.y1 > height + 1:
            found.append((text, role, 'is off the Figure', None))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][2], items[j][2]
            if (min(a.x1, b.x1) - max(a.x0, b.x0) > 1.0
                    and min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0):
                found.append((items[i][0], items[i][1], f'overlaps {items[j][1]}',
                              items[j][0]))
                found.append((items[j][0], items[j][1], f'overlaps {items[i][1]}',
                              items[i][0]))
    for text, role, box, _, ax in items:
        if ax is not None and text is ax.yaxis.label:
            for other in panels:
                if other is not ax and box.overlaps(other.get_window_extent(renderer)):
                    found.append((text, role, 'reaches another panel', None))
    return found


def _wrap_between_tokens(line, font, renderer, limit_px):
    """PHASE_13_118_DF S3b-3: break ``line`` into lines no wider than
    ``limit_px``, only between whole tokens.  A compact fit line separates
    its fields by two spaces, so those are the breaks; a value, its error
    and a chi2/ndf stay whole.  Continuation lines are indented by two
    spaces.  None if one token alone is too wide."""
    import re as _re

    def width(text):
        return renderer.get_text_width_height_descent(text, font, False)[0]
    if width(line) <= limit_px:
        return [line]
    indent = line[:len(line) - len(line.lstrip())]
    tokens = [t for t in _re.split(r'\s{2,}', line.strip()) if t]
    if len(tokens) < 2:
        return None
    lines, current = [], indent + tokens[0]
    for token in tokens[1:]:
        candidate = current + '  ' + token
        if width(candidate) <= limit_px:
            current = candidate
        else:
            lines.append(current)
            current = indent + '  ' + token
    lines.append(current)
    return None if any(width(l) > limit_px for l in lines) else lines


def _fit_boxes_into_panels(fig, panels):
    """PHASE_13_118_DF S3b-3 (Architect decisions a-c, 2026-12-12; review
    conditions R-3/C-2/C-3 of the 13.118 proposal reviews): after the final
    layout, keep every fit box of a faceted Figure inside its panel.

    For each box that is wider than the room right of (or left of) its
    anchor, or taller than ``fit.box_max_height_fraction`` of its panel:
    break its long lines between whole tokens, then lower the font in 1 pt
    steps down to ``text_fit.min_fontsize`` (re-breaking at each size).  If
    it still does not fit: ``fit.box_overflow='note'`` (default) shows one
    line '<n> fits: see summary_fit' instead, 'keep' restores the box; both
    name the panels in one warning.  The full text stays on the text
    object (``_dfdraw_full_text``); the numbers are in stats['fit']."""
    import warnings
    from .style import get_style_value
    mode = get_style_value('fit.box_overflow', 'note')
    if mode == 'off' or not panels:
        return
    share = float(get_style_value('fit.box_max_height_fraction', 0.5))
    policy = _tf.text_fit_policy()
    min_size = policy['min_fontsize'] if 'shrink' in policy['strategy'] else None
    renderer = fig.canvas.get_renderer()
    problems = []
    for k, ax in enumerate(panels):
        boxes = [t for t in ax.texts if getattr(t, '_dfdraw_fit_textbox', False)
                 and t.get_visible() and t.get_text()]
        if not boxes:
            continue
        frame = ax.get_window_extent(renderer)
        for box in boxes:
            def extent(box=box):
                box.update_bbox_position_size(renderer)
                patch = box.get_bbox_patch()
                return (patch.get_window_extent(renderer) if patch is not None
                        else box.get_window_extent(renderer))

            # The PHASE_13_103 vector aggregate keeps all its branch labels
            # (its own contract): for it the limit is the whole panel.
            box_share = (1.0 if getattr(box, '_dfdraw_fit_box_aggregate', False)
                         else share)

            def fits(box=box, box_share=box_share):
                # Inside the panel left to right, and not taller than the
                # share of the panel.  The anchor of 'fit.position' puts the
                # box a few pixels over the panel's top edge by design, and
                # its padding a few pixels over the anchor edge (3 % of the
                # panel width).
                e = extent()
                edge = max(1.0, 0.03 * frame.width)
                return (e.x0 >= frame.x0 - edge and e.x1 <= frame.x1 + edge
                        and e.height <= box_share * frame.height + 1)
            if fits():
                continue
            full, size0 = box.get_text(), box.get_fontsize()
            e = extent()
            pad = (e.width - box.get_window_extent(renderer).width) / 2.0
            if box.get_horizontalalignment() == 'right':
                room = e.x1 - frame.x0 - 2 * pad - 2
            else:
                room = frame.x1 - e.x0 - 2 * pad - 2
            sizes = [size0]
            if min_size is not None:
                size = size0
                while size - 1.0 >= min_size - 1e-9:
                    size -= 1.0
                    sizes.append(size)
            done = False
            for size in sizes:
                box.set_fontsize(size)
                font = box.get_fontproperties()
                out = []
                for line in full.split('\n'):
                    wrapped = _wrap_between_tokens(line, font, renderer, room)
                    if wrapped is None:
                        out = None
                        break
                    out.extend(wrapped)
                if out is None:
                    continue
                _tf.set_fitted_text(box, '\n'.join(out))
                if fits():
                    done = True
                    break
            if done:
                continue
            _tf.set_fitted_text(box, full)
            box.set_fontsize(size0)
            n = getattr(box, '_dfdraw_fit_count', None) or len(full.split('\n'))
            title = ax.get_title() or f'panel {k + 1}'
            if mode == 'note':
                # The note itself must fit too: the long form, then the
                # short form, each at the box's size and at the smallest.
                fits_word = f"{n} fit{'s' if n != 1 else ''}"
                for note in (f"{fits_word}: see summary_fit", fits_word):
                    _tf.set_fitted_text(box, note)
                    for size in (sizes[0], sizes[-1]):
                        box.set_fontsize(size)
                        if fits():
                            break
                    if fits():
                        break
                box._dfdraw_fit_box_note = True
            problems.append(title)
    if problems:
        action = ('replaced by a one-line note' if mode == 'note'
                  else 'left as they are')
        warnings.warn(
            f"dfdraw: {len(problems)} fit box(es) do not fit their panel and "
            f"were {action}: {', '.join(problems)}. The fit numbers are in "
            f"stats['fit']; show them with summary_fit='figure' or 'table', "
            f"fewer fields (fit_textbox_kwargs={{'show_fields': [...]}}), or "
            f"a larger Figure. Style key fit.box_overflow: 'note' | 'keep' | "
            f"'off'.", UserWarning, stacklevel=3)


def _finish_facet_text_fit(fig, panels, *, drawn=False):
    """PHASE_13_114_DF: after the one layout pass and the positioner, measure
    every text in both directions.  A text that still collides is only
    shrunk (if 'shrink' is in text_fit.strategy) and then shortened (if
    'shorten' is its last step); never wrapped again, never a second layout
    pass.  One warning per Figure lists every text that still does not fit
    (B114-02, B114-05); it runs for every faceted Figure.  ``drawn=True``:
    the positioner has just drawn the Figure (it only moved Figure texts
    since), so no second render is needed."""
    import warnings
    policy = _tf.text_fit_policy()
    if not drawn:
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    automatic = [(t, along) for _, t, along, _ in _panel_text_entries(panels)]
    automatic += [(t, 'x') for t in fig.texts
                  if t.get_text() and getattr(t, '_dfdraw_auto_text', False)]
    later = [s for s in policy['strategy'] if s in ('shrink', 'shorten')]
    if later:
        panel_texts = {id(t) for _, t, _, _ in _panel_text_entries(panels)}
        for text, along in automatic:
            def fits(text=text):
                # A panel text must fit its own space: its panel, the
                # Figure, no other panel, no other kind of text.  Two panel
                # texts that each fit their own panel cannot overlap, so
                # their mutual overlaps are left to the final check.
                own = id(text) in panel_texts
                return not any(t is text and not (own and other is not None
                                                  and id(other) in panel_texts)
                               for t, _, _, other in
                               _text_fit_problems(fig, panels, renderer))
            if fits():
                continue
            role_texts = [t for t, _ in automatic if t is not text]

            def distinct(candidate, others=role_texts):
                return all(candidate != t.get_text() for t in others)
            before = (text.get_text(), text.get_fontsize())
            if (not _fit_text_to_extent(text, renderer, 0.0, along, policy=policy,
                                        steps=tuple(later), fits=fits,
                                        allow_shorten=distinct)
                    and id(text) not in panel_texts):
                # A Figure-level text that still collides is placed wrong
                # (for example below the Figure by tight margins); a smaller
                # font does not help it, so it keeps its text and size.  A
                # panel text keeps the smaller size: it overlaps less.
                _tf.set_fitted_text(text, before[0])
                text.set_fontsize(before[1])
    problems = _text_fit_problems(fig, panels, renderer)
    if problems:
        # S1b C01: one line per text that does not fit, with all its
        # problems; two texts with the same kind of problem are two lines.
        order, per_text = [], {}
        for text, role, problem, _ in problems:
            if id(text) not in per_text:
                per_text[id(text)] = (text, role, [])
                order.append(id(text))
            if problem not in per_text[id(text)][2]:
                per_text[id(text)][2].append(problem)
        lines = [f'  - {role} {_full_text(text)!r}: {"; ".join(found)}'
                 for text, role, found in (per_text[key] for key in order)]
        warnings.warn(
            'PHASE_13_114: some texts of this faceted Figure do not fit their space '
            f'(text_fit.strategy={policy["strategy"]}):\n' + '\n'.join(lines)
            + '\nRemedy: a larger figsize, shorter names (an alias), or add '
              "'shorten' as the last step of the style key text_fit.strategy.",
            UserWarning, stacklevel=3)


def _non_grid_axes(fig, axes_grid):
    """Visible Figure axes that are not data panels: colorbars and similar.
    Their tick labels also bound the space for Figure-level decorations."""
    panels = set(np.atleast_2d(np.asarray(axes_grid, dtype=object)).flat)
    return [ax for ax in fig.axes if ax.get_visible() and ax not in panels]


def _reserve_automatic_legend_top_room(fig, axes_grid, legend, *,
                                       margin_override=None,
                                       column_headings=(), row_headings=(),
                                       panel_headings=(), suptitle=None):
    """B3: reserve renderer-measured top space without overriding user margins.

    Only automatic Figure geometry is changed. Call before the existing
    decoration stacker; that function remains the single placement owner.
    """
    if legend is None or margin_override is not None:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes = np.atleast_2d(axes_grid)
    visible_top = [ax for ax in axes[0] if ax.get_visible()]
    if not visible_top:
        return
    bounds = [ax.get_tightbbox(renderer) for ax in visible_top]
    # PHASE_13_108: colorbar tick labels can rise above the panels.
    bounds += [ax.get_tightbbox(renderer) for ax in _non_grid_axes(fig, axes_grid)]
    top_edge = max(b.y1 for b in bounds if b is not None)
    gap = 5.0 * fig.dpi / 72.0
    height = legend.get_window_extent(renderer).height + 2 * gap
    headings = list(column_headings) + [text for text, _ in panel_headings]
    if headings:
        height += max(h.get_window_extent(renderer).height for h in headings) + gap
    if suptitle is not None:
        height += suptitle.get_window_extent(renderer).height + gap
    deficit = top_edge + height - (fig.bbox.y1 - gap)
    current_top = max(ax.get_position().y1 for ax in visible_top)
    if deficit <= 0:
        # PHASE_13_112_DF (13.107 item 6): surplus space above the stack
        # (panel headings, legend, title) was left as an empty band between
        # the legend and the title.  Give it to the panels instead, so the
        # stack sits snugly under the Figure top.  Automatic geometry only
        # (explicit figure_margins returned above).
        # The limit is the title as placed (the stacker only ever moves it
        # up), else the Figure top; the stack needs one gap per step.
        # PHASE_13_112_DF S4-A (Architect decision 2b): the gap left between
        # the legend and the title is the style key
        # legend.figure_title_gap_pt (points); the decoration stacker below
        # adds its own 4-point padding between panels and legend.
        title_gap = float(get_style_value('legend.figure_title_gap_pt', 6.0)) \
            * fig.dpi / 72.0
        stack_pad = 4.0 * fig.dpi / 72.0
        limit = (suptitle.get_window_extent(renderer).y0
                 if suptitle is not None else fig.bbox.y1 - gap)
        needed = (top_edge + legend.get_window_extent(renderer).height
                  + stack_pad + title_gap)
        if headings:
            needed += max(h.get_window_extent(renderer).height
                          for h in headings) + stack_pad
        surplus = limit - needed
        if surplus <= 1.0:
            return
        new_top = current_top + surplus / fig.bbox.height
    else:
        new_top = current_top - (deficit + gap) / fig.bbox.height
    if new_top <= min(ax.get_position().y0 for ax in axes.flat if ax.get_visible()) + .04:
        return  # Already too little Figure space; the stacker will warn.
    fig.subplots_adjust(top=new_top)
    # These Figure text artists were initially anchored to the automatic Axes
    # positions. Keep their association after the reserved band is enlarged.
    for text, ax in panel_headings:
        pos = ax.get_position()
        text.set_position(((pos.x0 + pos.x1) / 2, pos.y1 + .01))
    for j, text in enumerate(column_headings):
        pos = axes[0, j].get_position()
        text.set_position(((pos.x0 + pos.x1) / 2, pos.y1 + .012))
    for i, text in enumerate(row_headings):
        pos = axes[i, 0].get_position()
        x, _ = text.get_position()
        text.set_position((x, (pos.y0 + pos.y1) / 2))


def _position_nd_figure_decorations(fig, axes_grid, *,
                                    row_headings=(), column_headings=(),
                                    panel_headings=(), shared_xlabel=None, shared_ylabel=None,
                                    legend=None, suptitle=None,
                                    preserve_legend_placement=False,
                                    padding_pt=4.0, fit_automatic=()):
    """Place dfdraw-owned Figure annotations within the user's Axes geometry.

    This is a *one-shot initial placement*, never a draw/save callback.  It
    uses Matplotlib's actual renderer extents and does not call tight_layout,
    subplots_adjust, change font sizes, or modify any data Axes.  Subsequent
    user edits to the returned Figure remain authoritative.

    Axes/tick decorations form the inner boundary.  Row labels and the shared
    ylabel are packed outward to the left; column labels, Figure legend and
    suptitle are packed upward.  Insufficient Figure space is warned about,
    rather than silently moving the user's specified subplot margins.
    """
    import warnings

    # One actual render produces reliable glyph extents (also on Agg/TkAgg).
    # Do not register on draw_event: users must be free to adjust afterwards.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    gap = padding_pt * fig.dpi / 72.0
    axes = np.asarray(axes_grid)

    def bbox(artist):
        return artist.get_window_extent(renderer)

    def shift_x(artist, delta):
        x, y = artist.get_position()
        artist.set_position((x + delta / width, y))

    def shift_y(artist, delta):
        x, y = artist.get_position()
        artist.set_position((x, y + delta / height))

    # Tight axis bounds include tick labels and conventional axis labels.
    # Sparse 1-D facet grids hide unused cells with set_visible(False), for
    # which Matplotlib returns None from get_tightbbox().  Use the actual
    # visible outer row/column rather than assuming every grid cell renders.
    visible_bounds = []
    for i, row in enumerate(np.atleast_2d(axes)):
        for j, ax in enumerate(row):
            if not ax.get_visible():
                continue
            ax_bounds = ax.get_tightbbox(renderer)
            if ax_bounds is not None:
                visible_bounds.append((i, j, ax_bounds))
    if not visible_bounds:
        return  # No drawable panels; nothing can be positioned meaningfully.
    left_col = min(j for _, j, _ in visible_bounds)
    top_row = min(i for i, _, _ in visible_bounds)
    bottom_row = max(i for i, _, _ in visible_bounds)
    left_edge = min(b.x0 for _, j, b in visible_bounds if j == left_col)
    top_edge = max(b.y1 for i, _, b in visible_bounds if i == top_row)
    bottom_edge = min(b.y0 for i, _, b in visible_bounds if i == bottom_row)
    # PHASE_13_108: colorbars (and other non-panel axes) belong to the inner
    # boundary too; their tick labels must not touch the legend or titles.
    for extra in _non_grid_axes(fig, axes):
        extra_bounds = extra.get_tightbbox(renderer)
        if extra_bounds is not None:
            top_edge = max(top_edge, extra_bounds.y1)
            bottom_edge = min(bottom_edge, extra_bounds.y0)

    # PHASE_13_108: automatic texts (not caller strings) are fitted to their
    # span before they are placed: the shared Y title to the panel height,
    # the shared X title to the panel width, the automatic title to the
    # Figure width.
    if fit_automatic:
        frames = [ax.get_window_extent(renderer)
                  for ax in np.atleast_2d(axes).flat if ax.get_visible()]
        spans = {
            'y': max(f.y1 for f in frames) - min(f.y0 for f in frames),
            'x': max(f.x1 for f in frames) - min(f.x0 for f in frames),
            'title': width - 2 * gap,
        }
        for artist, kind in fit_automatic:
            if artist is not None:
                _fit_text_to_extent(artist, renderer, spans[kind],
                                    'y' if kind == 'y' else 'x')

    for heading in row_headings:
        # All row headings share one right-aligned horizontal guide.
        shift_x(heading, left_edge - gap - bbox(heading).x1)
    if row_headings:
        # PHASE_13_99 FP13: a long physical interval can exceed the left
        # gutter at the user's fixed subplot margins. Preserve every digit and
        # the exact interval endpoints: wrap at the existing comma instead of
        # clipping the row heading or silently changing Axes geometry/fonts.
        # Only activate this fallback if the original heading is out of bounds.
        if any(bbox(h).x0 < gap for h in row_headings):
            for heading in row_headings:
                text = heading.get_text()
                if ', ' in text and '\n' not in text:
                    # PHASE_13_114 S1b: keep the original with the new text
                    _tf.set_fitted_text(heading, text.replace(', ', ',\n', 1))
        left_edge = min(bbox(h).x0 for h in row_headings)
    if shared_ylabel is not None:
        shift_x(shared_ylabel, left_edge - gap - bbox(shared_ylabel).x1)

    for heading, cell_ax in panel_headings:
        shift_y(heading, cell_ax.get_tightbbox(renderer).y1 + gap - bbox(heading).y0)
    if panel_headings:
        top_axes = set(axes[0, :])
        top_edge = max(top_edge, *(
            bbox(heading).y1 for heading, cell_ax in panel_headings
            if cell_ax in top_axes))

    for heading in column_headings:
        shift_y(heading, top_edge + gap - bbox(heading).y0)
    if column_headings:
        top_edge = max(bbox(h).y1 for h in column_headings)

    if shared_xlabel is not None:
        shift_y(shared_xlabel, bottom_edge - gap - bbox(shared_xlabel).y1)

    if legend is not None:
        # An explicit loc/bbox_to_anchor is caller-owned. Do not reposition it
        # after the composer has constructed the Figure legend: doing so
        # violated FP06 for both scalar and N-D facet paths. Automatic legends
        # still use this one-shot decoration stacker as before.
        if not preserve_legend_placement:
            current = bbox(legend)
            anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            legend.set_bbox_to_anchor(
                (anchor.x0, anchor.y0 + (top_edge + gap - current.y0) / height),
                transform=fig.transFigure)
        top_edge = max(top_edge, bbox(legend).y1)

    if suptitle is not None:
        if bbox(suptitle).y0 < top_edge + gap:
            shift_y(suptitle, top_edge + gap - bbox(suptitle).y0)
        top_edge = max(top_edge, bbox(suptitle).y1)

    # A clear diagnostic is preferable to changing explicit margins or
    # squeezing the user's typography.  Bounds are display pixels.
    left_artists = list(row_headings)
    if shared_ylabel is not None:
        left_artists.append(shared_ylabel)
    bottom_artists = [shared_xlabel] if shared_xlabel is not None else []
    top_artists = list(column_headings)
    if legend is not None:
        top_artists.append(legend)
    if suptitle is not None:
        top_artists.append(suptitle)
    # PHASE_13_108: also a shared Y title taller than the Figure, or a shared
    # X title / suptitle wider than the Figure.
    long_artists = [(a, 'y') for a in ([shared_ylabel] if shared_ylabel
                                       is not None else [])]
    long_artists += [(a, 'x') for a in bottom_artists + ([suptitle] if suptitle
                                                         is not None else [])]
    if (any(bbox(a).x0 < gap for a in left_artists) or
            any(bbox(a).y0 < gap for a in bottom_artists) or
            any(bbox(a).y1 > height - gap for a in top_artists) or
            any((bbox(a).y0 < 0 or bbox(a).y1 > height) if d == 'y'
                else (bbox(a).x0 < 0 or bbox(a).x1 > width)
                for a, d in long_artists)):
        warnings.warn(
            'PHASE_13_93: Figure margins leave insufficient room for '
            'non-overlapping facet headings, shared labels, legend and title; '
            'increase the appropriate figure_margins or Figure size. '
            'Explicit margins, spacing and font sizes were not changed.',
            UserWarning, stacklevel=3)


def _plan_nd_scatter_color_display(df, *, color, marker, color_display,
                                   max_legend_categories, cmap=None,
                                   draw_kwargs=None):
    """Plan a Figure-wide scatter color presentation from the selected rows.

    Reuse PHASE_13_92's existing color and per-point marker evaluators rather
    than independently interpreting df.eval expressions. The returned plan
    applies unchanged to every N-D facet, including separate 3-D figures.
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from .plots.scatter import _process_color, _resolve_marker_per_point

    if color_display is None:
        return None  # exact legacy rendering when not explicitly opted in
    if color_display not in ('auto', 'legend', 'colorbar'):
        raise ValueError("color_display must be 'auto', 'legend', 'colorbar', or None")
    if (not isinstance(max_legend_categories, (int, np.integer))
            or isinstance(max_legend_categories, (bool, np.bool_))
            or max_legend_categories < 1):
        raise ValueError('max_legend_categories must be a positive integer')
    if color is None or not isinstance(color, str):
        raise ValueError('color_display requires a named or expression-based color variable')

    all_rows = np.ones(len(df), dtype=bool)
    color_array, _, unsupported_categorical = _process_color(
        df, color, cmap, all_rows, len(df))
    # PHASE_13_92 does not support string/object categorical color with
    # error bars: keep its fail-loud boundary rather than fabricate colors.
    if unsupported_categorical or not isinstance(color_array, np.ndarray):
        raise ValueError(
            'color_display legend/auto requires an evaluated numeric or boolean '
            'color array; string/object categorical scatter requires a separate '
            'verified PHASE_13_92 color owner')
    values = np.asarray(color_array, dtype=float)
    valid = np.isfinite(values)
    categories = np.unique(values[valid])
    if len(categories) == 0:
        raise ValueError('color_display found no finite color categories')
    if color_display == 'colorbar':
        return {'mode': 'colorbar'}

    if color_display == 'auto' and len(categories) > max_legend_categories:
        return {'mode': 'colorbar'}
    if len(categories) > max_legend_categories:
        raise ValueError(
            f'color_display=legend has {len(categories)} categories, exceeding '
            f'max_legend_categories={max_legend_categories}')
    if draw_kwargs and any(key in draw_kwargs for key in ('norm', 'vmin', 'vmax')):
        raise ValueError(
            'color_display=legend cannot combine automatic category mapping '
            'with explicit norm/vmin/vmax')

    # The categorical legend can reflect per-point marker encoding only when
    # the evaluated marker partition is equivalent to the color partition.
    marker_values, scalar_marker = _resolve_marker_per_point(df, marker, all_rows)
    if scalar_marker:
        common_marker = marker_values if isinstance(marker_values, str) else 'o'
        category_markers = [common_marker] * len(categories)
    else:
        markers = np.asarray(marker_values)[valid]
        color_valid = values[valid]
        category_markers = []
        for category in categories:
            present = np.unique(markers[color_valid == category])
            if len(present) != 1:
                raise ValueError(
                    'color_display=legend: marker and color partitions are '
                    'not equivalent (one color category has several markers)')
            category_markers.append(str(present[0]))
        if len(set(category_markers)) != len(category_markers):
            raise ValueError(
                'color_display=legend: marker and color partitions are not '
                'equivalent (a marker belongs to multiple color categories)')

    palette = plt.get_cmap(cmap or get_style_value('colors.palette', 'tab10'))
    n = len(categories)
    if cmap is None and getattr(palette, 'N', 0) >= n and n <= 10:
        palette_rgba = [palette(i) for i in range(n)]
    else:
        palette_rgba = [palette(i / max(1, n - 1)) for i in range(n)]
    # BoundaryNorm accepts irregular numeric categories and ensures identical
    # numeric value -> identical RGBA even if a facet has just one category.
    if n == 1:
        delta = max(0.5, abs(float(categories[0])) * 0.001)
        edges = np.array([categories[0] - delta, categories[0] + delta])
    else:
        cuts = (categories[:-1] + categories[1:]) / 2.0
        edges = np.r_[categories[0] - (cuts[0] - categories[0]),
                      cuts,
                      categories[-1] + (categories[-1] - cuts[-1])]
    return {
        'mode': 'legend',
        'values': categories.tolist(),
        'markers': category_markers,
        'rgba': palette_rgba,
        'cmap': ListedColormap(palette_rgba),
        'norm': BoundaryNorm(edges, ncolors=n),
        'title': color if isinstance(color, str) else 'color',
    }


# dfdraw-semantic kwargs: parameters with dfdraw meaning (never matplotlib
# pass-through). Used by the K-3 split: a semantic kwarg sent to a typed
# method that does not accept it RAISES (it would otherwise crash inside
# matplotlib — the pre-13.57 PathCollection.set()/Line2D.set() class);
# a semantic named param silently filtered by draw()'s per-type forwarding
# WARNS (the pre-13.57 FB-1 silent-drop class).
_DFDRAW_SEMANTIC_KWARGS = frozenset({
    'bins', 'bins2', 'quantiles', 'quantile_mode', 'quantiles_mode',
    'quantile_style', 'fit', 'summary_fit', 'fit_textbox_kwargs',
    'time_format', 'central', 'min_entries', 'normalize', 'normalize_layout',
    'norm', 'hist_norm', 'cumulative', 'weights', 'group_by_bins',
    'group_by_quantiles', 'stat_fields', 'top_k', 'return_data',
    'sort_groups', 'error',
})


def _get_suptitle(fig):
    """Phase 13.46.DF C-4: public-API suptitle text (matplotlib >= 3.8) with a
    private-attribute fallback for older matplotlib.

    Returns the suptitle string, or '' when the figure has no suptitle.
    Source-level counterpart to the test helper that already used the public
    API; replaces 9 inline ``fig._suptitle.get_text()`` expressions so the
    source no longer depends on the private ``_suptitle`` attribute.
    """
    try:
        t = fig.get_suptitle()          # public API, matplotlib >= 3.8
        return t if t else ''
    except AttributeError:
        st = getattr(fig, '_suptitle', None)
        return st.get_text() if st else ''


def _suptitle_top_for_title(title_text):
    """Phase 13.42.DF FIX2 (B6): compute a reasonable subplots_adjust top= value
    based on suptitle line count, so multi-line titles or dense facet grids
    don't overlap subplot titles.

    Production-gate B6 finding (Phase 13.42 close): single-line auto_title +
    long-facet-tuple subtitle frequently overlapped the row-0 subplot titles
    when facet_by was 2D. The fixed top=0.92 reserved 8% for the suptitle
    block, which is insufficient for 2-3 line titles.

    Returns top fraction in [0.84, 0.94] depending on the number of newlines
    in title_text. None → falls back to 0.92 (existing behavior).
    """
    if not title_text:
        return 0.92
    n_lines = str(title_text).count('\n') + 1
    # 1 line → 0.93; 2 lines → 0.89; 3 lines → 0.86; 4+ → 0.84
    return max(0.84, 0.93 - 0.035 * max(0, n_lines - 1))


def _compute_global_ranges(df, x_expr, y_expr, plot_kind):
    """For 3D share_across_figures=True, compute global x/y ranges.
    
    Phase 13.41.DF v1.2 CP1-2 — per-plot-kind logic:
      scatter:  lock both x AND y (raw data on both axes)
      hist:     lock x only; x-axis data is in y_expr (hist convention has
                x_expr=None and the histogrammed column in y_expr)
      profile:  lock x only; y is aggregate (auto-scales per figure)
      hist2d / profile2d: no global lock (per-cell auto-scale)
    
    Rationale: locking y for hist/profile would crush sparse figID values
    to invisibility when N-per-figID varies by ≥10× (common in ALICE
    cross-run comparisons).
    """
    def _eval_expr(expr):
        """Evaluate expression — column name or df.eval expression."""
        if expr is None:
            return None
        if isinstance(expr, str) and expr in df.columns:
            return df[expr].values
        if isinstance(expr, str):
            try:
                return df.eval(expr).values
            except Exception:
                return None
        return None

    def _finite_range(values):
        """(min, max) of the finite values, or None.  PHASE_13_107_DF:
        nanmin/nanmax kept +/-inf, so one infinite value made the shared
        3-D range infinite and every hist/scatter/profile 3-D facet failed
        ('supplied range ... is not finite')."""
        try:
            arr = np.asarray(values, dtype=float)
        except (ValueError, TypeError):
            return None
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return None
        return float(arr.min()), float(arr.max())

    if plot_kind == 'hist':
        # Hist convention: x_expr=None, y_expr=column being histogrammed.
        # The histogrammed column appears on the x-axis of the plot.
        data = _eval_expr(y_expr)
        if data is None or len(data) == 0:
            return None, None
        return _finite_range(data), None    # y is bin count → auto-scale per figure
    
    x_data = _eval_expr(x_expr)
    if x_data is None or len(x_data) == 0:
        return None, None
    
    x_range = _finite_range(x_data)

    if plot_kind == 'scatter':
        y_data = _eval_expr(y_expr)
        if y_data is None or len(y_data) == 0:
            return x_range, None
        return x_range, _finite_range(y_data)
    elif plot_kind == 'profile':
        return x_range, None   # x only; y aggregate auto-scales (CP1-2 design)
    else:
        return None, None       # hist2d / profile2d / unknown



def _hist_marker_levels(plot_kind, plot_kwargs):
    """PHASE_13_107_DF D-10: the quantile levels a faceted histogram draws
    (None when it draws no quantile markers)."""
    if plot_kind != 'hist':
        return None
    return plot_kwargs.get('_hist_quantiles')


def _apply_cell_legend_mode(fig, spec):
    """Apply a per-cell legend mode ('all', 'none', 'first') after a facet
    coordinator returned; 'shared' is composed and placed by the coordinator
    itself (PHASE_13_107_DF).  A 3-D facet request returns a list of
    Figures: each one gets the mode."""
    if spec is None or spec.get('mode') == 'shared':
        return
    _apply_legend_mode(fig, spec)


class DFDraw:
    """
    DataFrame drawing class with TTree::Draw-like interface.
    
    Parameters
    ----------
    data : DataFrame-like or PyArrow Table
        Input data. Accepts:
        - pandas.DataFrame
        - pyarrow.Table (Phase 13.1.DF - converted to pandas internally)
        - AliasDataFrame (uses .df attribute)
        - dict of arrays (converted to DataFrame)
    
    Examples
    --------
    >>> plotter = DFDraw(df)
    >>> fig, ax, stats = plotter.draw("y:x", color="category")
    >>> fig, ax, stats = plotter.hist("x", bins=100)
    
    # Phase 13.1.DF: PyArrow input
    >>> import pyarrow as pa
    >>> table = pa.Table.from_pandas(df)
    >>> plotter = DFDraw(table)
    >>> fig, ax, stats = plotter.hist("x", bins=100)
    
    Notes
    -----
    Phase 13.1.DF: PyArrow Tables are accepted for API compatibility with
    PyArrow-based pipelines (e.g., groupby-regression output), but are
    converted to pandas internally. This provides seamless integration
    but does not reduce memory usage within dfdraw itself. Memory
    optimization occurs upstream in groupby-regression (Phase 13.1.GB)
    and AliasDataFrame (Phase 13.3.ADF).
    """
    
    def __init__(self, data):
        self._data_source = data  # Keep reference for duck typing (axis titles)
        self._table = None  # Phase 13.1.DF: Store original PyArrow Table if provided
        self.df = self._normalize_data(data)
        # Phase 13.13.DF: Track last axes for same=True (AD-15)
        self._last_ax = None
        self._color_cycle_index = 1  # Start at 1: first plot uses index 0 (AD-16, A2)
        self._last_plot_expr = None  # Phase 13.13.DF fix: track first plot expression for retroactive label
        # PHASE_13_111_DF (CR-2, CR-6): where identity colours come from
        # ('palette' on fresh axes, 'axes' on a caller's axes that already
        # holds artists), the artists present before the current call, and
        # the artists drawn by the last non-same call.
        self._identity_colour_source = 'palette'
        self._pre_call_artist_ids = set()
        self._last_plot_artists = None
    
    def _normalize_data(self, data) -> pd.DataFrame:
        """
        Convert input to pandas DataFrame.
        
        Supports duck typing:
        - PyArrow Table: convert to DataFrame (Phase 13.1.DF)
        - DataFrame: use as-is
        - Has .df attribute: extract DataFrame (AliasDataFrame)
        - dict-like: convert to DataFrame
        """
        # Phase 13.1.DF: PyArrow Table - convert to pandas immediately
        # Note: Immediate conversion for API compatibility. dfdraw requires pandas
        # for expression evaluation (df.eval), selection, and group_by operations.
        # Memory optimization happens upstream (groupby-regression, AliasDataFrame),
        # not in dfdraw which is an end-of-pipeline visualization tool.
        if _is_pyarrow_table(data):
            self._table = data
            return data.to_pandas()
        
        # Already a DataFrame
        if isinstance(data, pd.DataFrame):
            return data
        
        # AliasDataFrame or similar (has .df attribute)
        if hasattr(data, 'df') and isinstance(data.df, pd.DataFrame):
            return data.df
        
        # Dict of arrays
        if isinstance(data, dict):
            return pd.DataFrame(data)
        
        # Has __getitem__ and keys() - dict-like
        if hasattr(data, '__getitem__') and hasattr(data, 'keys'):
            return pd.DataFrame({k: data[k] for k in data.keys()})
        
        raise TypeError(
            f"Cannot create DFDraw from {type(data).__name__}. "
            "Expected DataFrame, PyArrow Table, AliasDataFrame, or dict of arrays."
        )
    
    # =========================================================================
    # Phase 13.1.DF: Backend Detection
    # =========================================================================
    
    @property
    def backend(self) -> str:
        """
        Return storage backend type.
        
        Returns 'pyarrow' if input was PyArrow Table, 'pandas' otherwise.
        Note: Data is always converted to pandas internally for processing.
        """
        return 'pyarrow' if self._table is not None else 'pandas'
    
    def memory_info(self) -> Dict[str, Any]:
        """
        Return memory usage information.
        
        Returns
        -------
        dict
            Memory statistics including backend type and byte sizes.
            - backend: 'pyarrow' or 'pandas' (original input type)
            - nbytes: Current memory usage (always pandas internally)
            - original_nbytes: Original PyArrow size (only if PyArrow input)
            - num_rows, num_columns: Shape information
        """
        pandas_bytes = int(self.df.memory_usage(deep=True).sum())
        
        info = {
            'backend': 'pyarrow' if self._table is not None else 'pandas',
            'nbytes': pandas_bytes,  # Actual memory used (always pandas internally)
            'num_rows': len(self.df),
            'num_columns': len(self.df.columns),
        }
        
        if self._table is not None:
            info['original_nbytes'] = self._table.nbytes  # Input size before conversion
        
        return info
    
    # =========================================================================
    # Phase 13.43.DF v1.2 — Summary Fit (outer-layer consume)
    # =========================================================================

    def _maybe_attach_summary_fit(self, stats, summary_fit_spec, *,
                                  group_by=None, facet_by=None,
                                  expr_for_auto_title=None,
                                  consumed_by_normalize=False,
                                  fig=None):
        """Phase 13.43.DF v1.2 §4.2: attach summary_fit results to stats.

        Phase 13.50.DF step 5 addition: ``fig`` kwarg routes to in-slot
        rendering when ``fig._dfdraw_summary_fit_slot`` was pre-planned by
        the dispatcher (placement='pad' or 'subfigure'). When ``fig`` is
        None or the attribute is absent, the path falls through to the
        Phase 13.43 'figure' placement (separate Figure attached to
        ``stats['summary_fit']``).

        Called AT EACH return site of DFDraw.{hist,profile,scatter,draw}
        AFTER the dispatch returns. Modifies ``stats`` in place — adds
        ``stats['summary_fit']`` (dict of Figures + 'data') OR Scenario E
        empty dict + ``stats['summary_fit_note']`` diagnostic.

        Parameters
        ----------
        stats : dict
            The stats dict the outer method is about to return.
        summary_fit_spec : str | list | dict | None
            User's summary_fit= kwarg. None → no-op (Scenario A unchanged).
        group_by, facet_by : optional
            Column name(s) the call used; passed through for axis logic
            and table column-key construction.
        expr_for_auto_title : optional
            Original expression string for §3.9 auto-title.
        consumed_by_normalize : bool
            True when normalize= was active and consumed fit/summary_fit.
            Forces Scenario E with a normalize-specific note even if a
            stale stats['fit'] would otherwise look renderable.
        """
        if summary_fit_spec is None:
            return  # Scenario A: kwarg absent, no key added.

        # ------------------------------------------------------------------
        # Vector dispatch path: _draw_vector returns stats as a list of
        # per-iteration dicts (one per channel × selection × weights iter).
        # Aggregate the per-iteration stats['fit'] entries into a synthetic
        # Shape 3 dict (keyed by iteration tuple) so _flatten_to_rows
        # produces the right per-(selection × group × cell) rows, then
        # write the rendered summary_fit back into the FIRST iter dict so
        # callers can access it via stats[0]['summary_fit'].
        # CRR §2 disclosure: vector-dispatch summary_fit lives on the first
        # iter dict, not at top level — there is no top level when stats
        # is a list. This is documented in the proposal as the natural
        # location given the per-iteration list contract.
        # ------------------------------------------------------------------
        if isinstance(stats, list):
            if not stats:
                return
            aggregated_fits: Dict[Tuple[Any, ...], Any] = {}
            # BUG_dfdraw_20260910 P0-1: when BOTH vector dispatch and facet_by
            # are active, each branch's stats['fit'] is itself a Shape 3 dict
            # keyed by (facet_value,). Storing it under (branch,) would nest
            # two Shape 3 levels, and _flatten_to_rows would read the OUTER key
            # as the facet (formatting the branch index as a facet value) and
            # the INNER keys as groups — silently swapping the two dimensions
            # and inventing groups where no group_by was requested.
            #
            # Instead build ONE composite Shape 3 key carrying both dimensions,
            # (facet_value..., branch), and extend the facet column list with a
            # 'branch' axis so _format_facet_key renders both truthfully. The
            # cell value stays the per-cell fit list, which is Shape 3
            # sub-case (b) — facet, no group_by — so `group` is correctly left
            # unset unless the caller really passed group_by.
            #
            # For PLAIN vector dispatch (no facet_by) the pre-existing
            # convention of keying by (branch,) is unchanged.
            _facet_cols_in = (
                list(facet_by) if isinstance(facet_by, (list, tuple))
                else ([facet_by] if facet_by is not None else [])
            )
            _composite_facet_cols = None
            for i, iter_stats in enumerate(stats):
                if not isinstance(iter_stats, dict):
                    continue
                cell_fit = iter_stats.get('fit')
                if not cell_fit:
                    continue
                _facet_keyed = (
                    isinstance(cell_fit, dict)
                    and cell_fit
                    and isinstance(next(iter(cell_fit)), tuple)
                )
                if _facet_keyed and _facet_cols_in:
                    for _fkey, _fcell in cell_fit.items():
                        _fkey_t = _fkey if isinstance(_fkey, tuple) else (_fkey,)
                        aggregated_fits[_fkey_t + (i,)] = _fcell
                    _composite_facet_cols = _facet_cols_in + ['branch']
                else:
                    aggregated_fits[(i,)] = cell_fit
            # Render into a wrapper, then deposit on stats[0].
            wrapper: Dict[str, Any] = {'fit': aggregated_fits}
            self._maybe_attach_summary_fit(
                wrapper, summary_fit_spec,
                group_by=group_by,
                facet_by=(_composite_facet_cols
                          if _composite_facet_cols is not None else facet_by),
                expr_for_auto_title=expr_for_auto_title,
                consumed_by_normalize=consumed_by_normalize,
            )
            target = next((d for d in stats if isinstance(d, dict)), None)
            if target is not None:
                if 'summary_fit' in wrapper:
                    target['summary_fit'] = wrapper['summary_fit']
                if 'summary_fit_note' in wrapper:
                    target['summary_fit_note'] = wrapper['summary_fit_note']
            return

        if not isinstance(stats, dict):
            return  # Defensive: unexpected return shape.

        from .plots._summary_fit import (
            _normalize_summary_fit_spec,
            render_summary_fit,
        )

        try:
            spec = _normalize_summary_fit_spec(summary_fit_spec)
        except ValueError:
            raise  # §3.8 error grammar — surface to user.

        if consumed_by_normalize:
            stats['summary_fit'] = {}
            stats['summary_fit_note'] = (
                "summary_fit consumed: normalize= active. The legacy normalize "
                "dispatcher predates inline fits; fit= and summary_fit= are "
                "silently consumed. Workaround: compute normalized residuals "
                "into an alias column with adf.add_alias(), then call draw() "
                "on the alias with fit= and summary_fit=."
            )
            return

        stats_fit = stats.get('fit')
        if not stats_fit:
            stats['summary_fit'] = {}
            stats['summary_fit_note'] = (
                "summary_fit requested but stats['fit'] is empty. Causes: "
                "fit= kwarg was not provided; or quantile-band profile mode "
                "(no fit-target curves); or the combination consumed fit "
                "upstream. No figures rendered."
            )
            return

        # Normalize facet_by to a list-of-strings for display.
        if isinstance(facet_by, str):
            facet_cols = [facet_by]
        elif isinstance(facet_by, (list, tuple)):
            facet_cols = list(facet_by)
        else:
            facet_cols = None

        # Resolve data_format precedence: per-call spec > module style > default.
        from .style import get_style_value as _get_style_value
        _data_format = spec.get('data_format')
        if _data_format is None:
            _data_format = _get_style_value('summary_fit.data_format', 'dict')

        # Build a style accessor closure for render_summary_fit. The renderer
        # treats this as a mapping; get_style_value semantics give us per-key
        # default fallback.
        class _ModuleStyleProxy:
            def get(self, key, default=None):
                return _get_style_value(key, default)
            def __contains__(self, key):
                return _get_style_value(key, None) is not None
            def __getitem__(self, key):
                v = _get_style_value(key, None)
                if v is None:
                    raise KeyError(key)
                return v
        _style = _ModuleStyleProxy()

        # ------------------------------------------------------------------
        # Phase 13.50.DF step 5 — placement axis routing.
        # placement='figure' (default): falls through to render_summary_fit
        #   below (Phase 13.43 path; creates new Figure objects).
        # placement='pad' / 'subfigure': requires fig with a pre-reserved
        #   GridSpec slot (stashed on fig._dfdraw_summary_fit_slot by
        #   _dispatch_faceted_render). If no fig was passed, or no slot is
        #   present (non-faceted call path), raises a clear error so the
        #   user knows the placement requires faceted dispatch.
        # ------------------------------------------------------------------
        _placement = spec.get('placement', 'figure')
        if _placement == 'pad':
            _slot = getattr(fig, '_dfdraw_summary_fit_slot', None) if fig is not None else None
            if _slot is None:
                raise ValueError(
                    f"summary_fit placement='pad' requires a faceted "
                    f"dispatch path (group_by or facet_by) so the dispatcher "
                    f"can pre-plan a GridSpec slot before plt.subplots. "
                    f"This call did not go through _dispatch_faceted_render "
                    f"(no faceting). "
                    f"Fix: add group_by= or facet_by= to enable faceting, "
                    f"or use placement='figure' (default) for non-faceted plots."
                )
            from .plots._summary_fit import render_summary_fit_into_slot
            slot_result = render_summary_fit_into_slot(
                _slot, fig, stats_fit, spec,
                group_by_col=group_by,
                facet_by_cols=facet_cols,
                expr_for_auto_title=expr_for_auto_title,
                style=_style,
            )
            if slot_result:
                stats['summary_fit'] = slot_result
            else:
                stats['summary_fit'] = {}
                stats['summary_fit_note'] = (
                    "summary_fit placement='pad' requested but no "
                    "rows were produced. Slot reserved but unpopulated."
                )
            return

        if _placement == 'subfigure':
            # Phase 13.50.DF step 7d spec-conformance — per-panel inset
            # rendering. Each visible facet axes gets its own
            # Axes.inset_axes(inset_bbox) showing ONLY that panel's fits
            # (v2.5 §3.5 + P2-NEW-3: per-panel slices, not redundant
            # full-table copies). Requires faceted dispatch (the per-panel
            # mapping comes from ax._dfdraw_facet_key stashed by the
            # dispatcher loop).
            if fig is None or not getattr(fig, '_dfdraw_summary_fit_per_panel', False):
                raise ValueError(
                    "summary_fit placement='subfigure' requires a faceted "
                    "dispatch path (group_by or facet_by) so each facet "
                    "panel can host its per-panel inset table. This call "
                    "did not go through _dispatch_faceted_render. "
                    "Fix: add group_by= or facet_by= to enable faceting, "
                    "or use placement='figure' (default) for non-faceted plots."
                )
            from .plots._summary_fit import render_summary_fit_per_panel_insets
            inset_result = render_summary_fit_per_panel_insets(
                fig, stats_fit, spec,
                group_by_col=group_by,
                facet_by_cols=facet_cols,
                style=_style,
            )
            if inset_result:
                stats['summary_fit'] = inset_result
            else:
                stats['summary_fit'] = {}
                stats['summary_fit_note'] = (
                    "summary_fit placement='subfigure' requested but no "
                    "rows were produced. Insets not attached."
                )
            return

        figs, data, note = render_summary_fit(
            stats_fit,
            kinds=spec['kinds'],
            group_by_col=group_by,
            facet_by_cols=facet_cols,
            # PHASE_13_118_DF S3b-1: the main Figure's cell order and group
            # identities, so each point sits at its own cell and each group
            # keeps its colour and name (None: derived from the fits).
            cell_order=getattr(fig, '_dfdraw_summary_cell_order', None),
            group_order=getattr(fig, '_dfdraw_summary_group_order', None),
            group_is_interval=getattr(
                fig, '_dfdraw_summary_group_is_interval', False),
            # PHASE_13_118_DF S3b-2: exact facet edges (numeric axis), the
            # main Figure's legend title, and the grid columns.
            cell_edges=getattr(fig, '_dfdraw_summary_cell_edges', None),
            legend_title=_main_legend_title(fig),
            ncols=spec.get('ncols', 'auto'),
            params=spec.get('params'),
            mode=spec.get('mode', 'subplots'),
            annotate=spec.get('annotate', False),
            # Phase 13.50.DF step 7a [BREACH] — precision int removed;
            # replaced by value_format / error_format strings.
            value_format=spec.get('value_format', '.2g'),
            error_format=spec.get('error_format', '.1g'),
            columns=spec.get('columns'),
            data_format=_data_format,
            title=spec.get('title', 'auto'),
            title_overflow=spec.get('title_overflow', 'shrink'),
            style=_style,
            expr_for_auto_title=expr_for_auto_title,
            # Phase 13.50.DF step 7b R1 — propagate orientation to 'figure'
            # placement renderer (was undisclosed partial: step 6 honored
            # orientation only in the slot renderer).
            orientation=spec.get('orientation', 'row'),
        )

        if figs:
            stats['summary_fit'] = {**figs, 'data': data}
        else:
            stats['summary_fit'] = {}
            stats['summary_fit_note'] = note or (
                "summary_fit requested but no figures rendered."
            )

    # =========================================================================
    # Expression Parsing
    # =========================================================================
    
    def _parse_expr(self, expr: str):
        """
        Parse TTree::Draw-style expression. Supports scalar and vector forms.
        
        Scalar (backward compatible):
            "y:x"            -> ("y", "x")
            "x"              -> ("x", None)
            "max(a,b):x"     -> ("max(a,b)", "x")  (comma inside parens is safe)
        
        Vector (Phase 13.16.DF):
            "[y1,y2,y3]:x"       -> (["y1","y2","y3"], ["x","x","x"])    (N:1)
            "y:[x1,x2,x3]"       -> (["y","y","y"], ["x1","x2","x3"])    (1:N)
            "[y1,y2]:[x1,x2]"    -> (["y1","y2"], ["x1","x2"])           (N:N)
            "[y1,y2,y3]"         -> (["y1","y2","y3"], [None,None,None]) (1D)
        
        Returns
        -------
        tuple
            Scalar: (str, str|None)
            Vector: (list, list) — same length after broadcasting
        
        Raises
        ------
        ValueError
            Too many top-level ':' separators, broadcast mismatch, empty vector.
        """
        # P0-1 / P1-3: preserve existing validation — reject >1 top-level colon
        colon_count = self._count_colons_outside_brackets(expr)
        if colon_count > 1:
            raise ValueError(
                f"Invalid expression '{expr}'. "
                "Expected 'y:x' or 'x' format."
            )
        
        if colon_count == 0:
            # 1D form (may still be vector)
            return self._parse_expr_1d(expr)
        
        # colon_count == 1: 2D form, may be scalar or vector on either side
        y_part, x_part = self._split_top_level_colon(expr)
        y_list = self._parse_vector_part(y_part)
        x_list = self._parse_vector_part(x_part)
        
        if len(y_list) == 1 and len(x_list) == 1:
            # Scalar path — backward compatible
            return (y_list[0], x_list[0])
        
        # Vector path — broadcast
        ny, nx = len(y_list), len(x_list)
        if ny == 0 or nx == 0:
            raise ValueError(f"Empty vector in expression '{expr}'")
        if ny == nx:
            pass  # N:N
        elif ny == 1:
            y_list = y_list * nx  # 1:N broadcast
        elif nx == 1:
            x_list = x_list * ny  # N:1 broadcast
        else:
            raise ValueError(
                f"Cannot broadcast {ny} y-expressions with {nx} x-expressions "
                f"in '{expr}'. Need N:N, N:1, or 1:N."
            )
        return (y_list, x_list)
    
    def _parse_expr_1d(self, expr: str):
        """Parse 1D expression — scalar or vector."""
        y_list = self._parse_vector_part(expr)
        if len(y_list) == 0:
            raise ValueError(f"Empty expression: '{expr}'")
        if len(y_list) == 1:
            return (y_list[0], None)  # scalar 1D, unchanged
        return (y_list, [None] * len(y_list))  # vector 1D
    
    def _parse_vector_part(self, part: str):
        """
        Parse '[a,b,c]' -> ['a','b','c'] or 'scalar' -> ['scalar'].
        
        Only strips brackets if the ENTIRE part (after stripping whitespace)
        is wrapped in brackets. Uses paren-aware split to respect function calls.
        """
        stripped = part.strip()
        if len(stripped) >= 2 and stripped[0] == '[' and stripped[-1] == ']':
            # Ensure brackets are balanced at the outer level
            inner = stripped[1:-1]
            # Paren-aware split of inner content
            items = self._split_paren_aware(inner)
            return [item.strip() for item in items]
        return [stripped]
    
    def _split_paren_aware(self, s: str):
        """
        Split on top-level commas, respecting parenthesis and bracket depth.
        
        'max(a,b),max(c,d)' -> ['max(a,b)', 'max(c,d)']
        'y1,y2,y3'          -> ['y1', 'y2', 'y3']
        """
        parts = []
        depth = 0
        current = []
        for ch in s:
            if ch in '([{':
                depth += 1
                current.append(ch)
            elif ch in ')]}':
                depth -= 1
                current.append(ch)
            elif ch == ',' and depth == 0:
                parts.append(''.join(current))
                current = []
            else:
                current.append(ch)
        if current or (s.endswith(',')):
            parts.append(''.join(current))
        return parts
    
    def _count_colons_outside_brackets(self, expr: str) -> int:
        """Count ':' characters that are NOT inside [...] or (...)."""
        count = 0
        depth = 0
        for ch in expr:
            if ch in '([':
                depth += 1
            elif ch in ')]':
                depth -= 1
            elif ch == ':' and depth == 0:
                count += 1
        return count
    
    def _split_top_level_colon(self, expr: str):
        """Split on the single top-level ':' — assumes exactly one exists."""
        depth = 0
        for i, ch in enumerate(expr):
            if ch in '([':
                depth += 1
            elif ch in ')]':
                depth -= 1
            elif ch == ':' and depth == 0:
                return expr[:i], expr[i+1:]
        raise ValueError(f"No top-level ':' found in '{expr}'")

    def _split_top_level_colons_3(self, expr: str):
        """Split on exactly TWO top-level ':' — returns (z, y, x).

        Phase 13.39.DF: supports 'z:y:x' expressions for draw_profile2d
        (2D profile heatmap) and draw_scatter3d (3D scatter).

        Caller must verify colon_count == 2 before calling — this method
        assumes the contract.
        """
        depth = 0
        positions = []
        for i, ch in enumerate(expr):
            if ch in '([':
                depth += 1
            elif ch in ')]':
                depth -= 1
            elif ch == ':' and depth == 0:
                positions.append(i)
        if len(positions) != 2:
            raise ValueError(
                f"Expected exactly 2 top-level ':' in '{expr}', "
                f"got {len(positions)}."
            )
        p0, p1 = positions
        return expr[:p0], expr[p0+1:p1], expr[p1+1:]
    
    def _eval_column(
        self,
        expr: str,
        df: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        """
        Evaluate a column expression against the active DataFrame.

        Parameters
        ----------
        expr : str
            Direct column name or computed pandas expression.
        df : pandas.DataFrame, optional
            Evaluation frame. Defaults to ``self.df``. Facet/vector
            coordinators pass their already selected/sampled frame here so
            computed expressions preserve the exact row/index domain owned by
            that coordinator.

        Supports:
        - Direct column names: "x"
        - Computed expressions: "x + y", "x * 2"
        """
        expr = expr.strip()
        eval_df = self.df if df is None else df

        # Direct column access
        if expr in eval_df.columns:
            return eval_df[expr]

        # Computed expression via df.eval()
        try:
            return eval_df.eval(expr)
        except Exception as e:
            raise ValueError(
                f"Cannot evaluate expression '{expr}': {e}"
            )
    
    def _hist_drawn_rows(self, df, expr, selection_vector):
        """PHASE_13_107_DF S2e: boolean mask of the rows of ``df`` (already
        selected and sampled) that a histogram draws: a finite X in at least
        one expression of ``expr``, and inside at least one branch of
        ``selection_vector`` when given.  Anything that cannot be resolved
        here keeps the row (the check then stays conservative)."""
        keep = np.ones(len(df), dtype=bool)
        try:
            y_expr, _ = self._parse_expr(expr)
            parts = y_expr if isinstance(y_expr, list) else [y_expr]
            finite = np.zeros(len(df), dtype=bool)
            for part in parts:
                col = (df[part] if part in df.columns
                       else self._eval_column(part, df=df))
                values = np.asarray(col)
                if values.dtype.kind in 'biuf':
                    finite |= np.isfinite(values.astype(float))
                else:
                    finite |= np.asarray(pd.notna(col))
            keep &= finite
        except Exception:
            pass
        if selection_vector is not None and len(selection_vector) >= 1:
            try:
                inside = np.zeros(len(df), dtype=bool)
                for branch in selection_vector:
                    inside |= df.index.isin(
                        self._apply_selection(df, branch).index)
                keep &= inside
            except Exception:
                pass
        return keep

    def _apply_selection(
        self, 
        df: pd.DataFrame, 
        selection: Optional[Union[str, np.ndarray, callable]]
    ) -> pd.DataFrame:
        """
        Apply selection/cut to DataFrame.
        
        Parameters
        ----------
        df : DataFrame
            Input data.
        selection : str, array, callable, or None
            - str: pandas query string
            - array: boolean mask
            - callable: function(df) -> mask
            - None: no selection
        
        Returns
        -------
        DataFrame
            Filtered data.
        """
        if selection is None:
            return df
        
        if isinstance(selection, str):
            return df.query(selection, engine="python")
        
        if callable(selection):
            mask = selection(df)
            return df[mask]
        
        # Assume boolean mask
        return df[selection]
    
    def _apply_sampling(
        self, 
        df: pd.DataFrame, 
        sample: Optional[int]
    ) -> pd.DataFrame:
        """
        Apply random sampling if requested.
        
        Parameters
        ----------
        df : DataFrame
            Input data.
        sample : int or None
            Maximum number of points. None = no limit.
        
        Returns
        -------
        DataFrame
            Possibly sampled data.
        """
        if sample is None:
            sample = get_style_value("sample.max_points")
        
        if sample is None or len(df) <= sample:
            return df
        
        random_state = get_style_value("sample.random_state", 42)
        return df.sample(n=sample, random_state=random_state)
    
    # =========================================================================
    # Label Resolution (Duck Typing for AliasDataFrame)
    # =========================================================================
    
    def _get_label(self, varname: str):
        """
        Get display label for a variable via duck typing.
        
        Checks if data source has get_axis_title() method (duck typing).
        Returns None if no title is set, allowing underlying plot methods
        to use their own default formatting.
        
        Parameters
        ----------
        varname : str
            Column/variable name
        
        Returns
        -------
        str or None
            Display label string if set, None to use default
        """
        # Duck typing: check if data source provides axis titles
        if hasattr(self, '_data_source') and hasattr(self._data_source, 'get_axis_title'):
            title = self._data_source.get_axis_title(varname)
            if title:
                return title
        return None  # Let plot methods use their default behavior
    
    # =========================================================================
    # Phase 13.13.DF: same=True Support (AD-15 through AD-18)
    # =========================================================================
    
    def _resolve_axes(self, same: bool, ax):
        """
        Resolve axes for drawing.
        
        AD-15: self._last_ax with plt.gca() fallback.
        
        Parameters
        ----------
        same : bool
            If True, reuse last axes.
        ax : Axes or None
            Explicitly provided axes.
        
        Returns
        -------
        tuple
            (resolved_axes_or_None, is_new_figure)
            If resolved_axes is None, caller creates new figure.
        
        Notes
        -----
        For AliasDataFrame users: if AliasDataFrame creates new DFDraw on each
        draw() call, same=True will use plt.gca() fallback instead of instance-
        tracked _last_ax. AD-37 requires AliasDataFrame to cache DFDraw instance
        for safe same=True behavior.
        """
        import matplotlib.pyplot as plt
        
        if ax is not None:
            # Explicit ax= always wins (§5.4 Precedence Rule 2)
            return ax, False
        
        if same:
            if self._last_ax is not None:
                return self._last_ax, False
            else:
                # Fallback to plt.gca() (AD-15)
                current = plt.gca()
                if current.has_data() or len(current.get_children()) > 5:
                    return current, False
                # No valid axes found, create new
                return None, True
        
        # Not same=True: create new figure
        return None, True
    
    def _get_next_color(self):
        """
        Get next color from palette for same=True overlay.
        
        AD-16: Auto-increment colors from palette.
        Color cycle starts at index 1 (first plot uses index 0 via default).
        """
        import matplotlib.pyplot as plt
        palette = plt.colormaps.get_cmap(get_style_value("colors.palette", "tab10"))
        color = palette(self._color_cycle_index % 10)
        self._color_cycle_index += 1
        return color
    
    def _reset_color_cycle(self):
        """
        Reset color cycle when creating new figure.
        
        Starts at 1: first plot implicitly uses palette index 0 (matplotlib default).
        """
        self._color_cycle_index = 1
        self._identity_colour_source = 'palette'

    # ------------------------------------------------------------------
    # PHASE_13_111_DF: one identity colour per curve, fixed before drawing
    # ------------------------------------------------------------------
    @staticmethod
    def _axes_has_data(ax):
        """True when ``ax`` already holds drawn data (lines, patches,
        collections or images)."""
        return ax is not None and bool(
            ax.lines or ax.patches or ax.collections or ax.images)

    @staticmethod
    def _next_axes_colour(ax):
        """The colour Matplotlib would give the next line on ``ax``.

        Uses only public API: an empty line is added, its colour is read and
        the line is removed. The axes' line cycle advances, exactly as if the
        identity had been drawn by Matplotlib itself."""
        line, = ax.plot([], [])
        colour = line.get_color()
        line.remove()
        return colour

    def _resolve_identity_color(self, same, ax):
        """PHASE_13_111_DF CR-1/CR-2: the colour of the next curve identity.

        Called once per curve, before its first artist is drawn, only when the
        curve owns the colour channel (no ``group_by``, no explicit colour,
        no suppressed cycle).

        * First curve of a call (``same=False``): ``palette(0)`` on fresh or
          empty axes; on a caller's axes that already holds artists, the
          axes' next colour (D-5), so dfdraw curves never reuse a colour the
          caller already drew.
        * Later curves (``same=True``): ``palette(k)`` (AD-16), or the axes'
          next colour when the first curve took its colour from the axes.

        With the default style ``palette(0)`` is Matplotlib's C0, so default
        figures keep their first colour.
        """
        if same:
            # PHASE_13_112_DF F-1: a chain may continue with a new drawer
            # (AliasDataFrame.draw creates one per call); the axes carry the
            # colour state of the chain, so it does not restart at C1.
            record = self._axes_identity(ax)
            if record is not None:
                self._identity_colour_source = record['source']
                self._color_cycle_index = record['next_index']
            if (self._identity_colour_source == 'axes'
                    and ax is not None):
                colour = self._next_axes_colour(ax)
            else:
                colour = self._get_next_color()
            if record is not None:
                record['next_index'] = self._color_cycle_index
            return colour
        if self._axes_has_data(ax):
            self._identity_colour_source = 'axes'
            self._color_cycle_index = 1
            return self._next_axes_colour(ax)
        import matplotlib.pyplot as plt
        self._identity_colour_source = 'palette'
        self._color_cycle_index = 1
        palette = plt.colormaps.get_cmap(get_style_value("colors.palette", "tab10"))
        return palette(0)

    @staticmethod
    def _ordered_artists(ax):
        """Artists of ``ax`` in the order the legacy retro-label search used."""
        return (list(ax.lines) + list(ax.containers) + list(ax.patches)
                + list(ax.collections))

    _AXES_IDENTITY_ATTR = '_dfdraw_curve_identity'

    def _axes_identity(self, ax):
        """PHASE_13_112_DF F-1: the curve-identity record of a ``same=True``
        chain, kept on the axes so that every drawer continuing the chain
        sees it.

        The record holds the first call's expression and own artists, whether
        its name is still to be attached, and the colour state (source and
        next palette index).  It is valid only while the first call's
        artists are still on ``ax``; after ``ax.cla()`` or their removal the
        chain is over and the drawer's own state applies.
        """
        if ax is None:
            return None
        record = getattr(ax, self._AXES_IDENTITY_ATTR, None)
        if not record:
            return None
        first = record.get('first_artists') or []
        current = self._ordered_artists(ax)
        if not first or not all(any(a is c for c in current) for a in first):
            return None
        return record

    def _snapshot_pre_call_artists(self, ax):
        """PHASE_13_111_DF CR-6: remember what was on ``ax`` before a call."""
        self._pre_call_artist_ids = (
            {id(a) for a in self._ordered_artists(ax)} if ax is not None else set())
    
    def _auto_label(self, y_expr, x_expr=None):
        """
        Generate label from expression for legend.
        
        AD-17: Auto-generate label from expression (user can override with label=).
        
        Parameters
        ----------
        y_expr : str
            Y-axis expression name.
        x_expr : str or None
            X-axis expression name.
        
        Returns
        -------
        str
            Label string like "y vs x" or "y".
        """
        if x_expr:
            return f"{y_expr} vs {x_expr}"
        return y_expr
    
    # =========================================================================
    # Vector Expression Support (Phase 13.16.DF)
    # =========================================================================
    
    # Style channel cycles
    _LINESTYLE_CYCLE = ['-', '--', '-.', ':']
    _MARKER_CYCLE = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    _VALID_STYLE_CHANNELS = ('color', 'linestyle', 'marker')

    # =========================================================================
    # Phase 13.16.DF FIX1: Vector dispatch forwarded-name tuples.
    # 
    # Each tuple enumerates the named parameters of one method that must be
    # propagated through vector dispatch via locals().get(name, _MISSING).
    # 
    # Excluded from each tuple:
    #   - self, expr, **kwargs (handled separately)
    #   - group_by (passed as explicit named arg to _draw_vector)
    #   - facet, ncols, sharex, sharey, top_k for profile/hist/scatter
    #     (R4 fail-fast guard catches facet=True; the others are facet-only)
    #   - draw(): also excludes 'type' (consumed for routing) and 'figsize'
    #     (figure created once by draw() before dispatch; per-iteration
    #     forwarding is semantic noise per R3)
    # 
    # All entries are validated against signatures at module import via
    # _validate_forwarded_names() (see end of this file).
    # =========================================================================

    _PROFILE_FORWARDED_NAMES = (
        'selection', 'sample', 'bins', 'range', 'error', 'stats',
        'title', 'xlabel', 'ylabel', 'ax', 'save',
        'top_k',  # included: profile.draw_profile accepts top_k as scalar-mode group filter
        'return_data', 'min_entries',
        'group_by_bins', 'group_by_quantiles', 'sort_groups',
        'group_by_scope',
        'weights',
        'auto_title',
        'same',
        'stat_fields',  # Phase 13.18.DF: robust statistics groups
        'stat_list',  # PHASE_13_96 Stage D: reuse existing vector branch owner
        'quantiles', 'central', 'quantile_mode',  # Phase 13.25.DF: quantile rendering
        'quantile_style',  # Phase 13.26.DF: channel-aware quantile rendering
        'nan_policy',  # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        'facet_by',  # Phase 13.27.DF: facet routing through channel framework (AD-67)
        'facet_by_bins', 'facet_by_quantiles',  # Phase 13.32.DF Sub-fix 3 (AD-79)
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        'share_x', 'share_y', 'share_across_figures',
        'facet_label_format',  # PHASE_13_97_DF: 2-D display-only interval labels
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        'selection_vector', 'weights_vector',
        'selection_labels', 'weights_labels',
        'selection_categorical', 'weights_categorical',
        'vector_compose', 'delta_facet',
        # Phase 13.33.DF: Normalized differential profiles (AD-80/81/82)
        'normalize', 'normalize_layout',
        # Phase 13.36.DF: user style override kwargs (BUG-013 fix).
        # draw_profile() has all 3 as explicit params at lines 162-164;
        # adding to FORWARDED_NAMES lets vector-dispatch path forward them.
        'marker', 'color', 'markersize',
        # Phase 13.37.DF: per-group linestyle cycling mode flag. Explicit
        # param of draw_profile() — R6 validator passes.
        'linestyle_cycle',
        # Phase 13.39.DF: time-axis formatting (pre-conversion approach)
        'time_format',
        # Phase 13.42.DF: Inline fits
        'fit',
        # Phase 13.42.DF FIX2 (ADV-3, Sonnet55 P2-2 carry-forward): per-call
        # fit textbox formatting overrides. Pattern B (forwarded inward):
        # draw_profile() has fit_textbox_kwargs as an explicit parameter
        # since FIX1 and consumes it via render_fit_textbox.
        'fit_textbox_kwargs',
    )

    _HIST_FORWARDED_NAMES = (
        'selection', 'sample', 'bins', 'range', 'norm', 'stats',
        'title', 'xlabel', 'ylabel', 'ax', 'save',
        'top_k',  # included: histogram.draw_hist accepts top_k as scalar-mode group filter
        'auto_title',
        'same',
        'stat_fields',  # Phase 13.18.DF: robust statistics groups
        'nan_policy',  # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        'weights',  # Phase 13.27.DF Commit 2 FIX1 (§7b): column-name / expression weighting on hist
        'facet_by',  # Phase 13.32.DF Sub-fix 3: extend AD-78 column-mode facet_by to hist
        'facet_by_bins', 'facet_by_quantiles',  # Phase 13.32.DF Sub-fix 3 (AD-79)
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        'share_x', 'share_y', 'share_across_figures',
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        'selection_vector', 'weights_vector',
        'selection_labels', 'weights_labels',
        'selection_categorical', 'weights_categorical',
        'vector_compose', 'delta_facet',
        # Phase 13.35.DF: float group_by binning + per-group normalization (BUG-013 fix).
        # Without these, group_by_bins/quantiles/hist_norm/min_entries fall into
        # **kwargs → forwarded to _draw_hist_grouped() **hist_kwargs → reach
        # ax.hist() which raises AttributeError (T2/T3/T4 from v1.3 §3.2).
        'group_by_bins', 'group_by_quantiles',
        'hist_norm',
        'min_entries',
        # Phase 13.36.DF: user style override kwargs (BUG-013 fix).
        # draw_hist() has 'color' as explicit param (consumed by signature);
        # 'marker' is NOT explicit — flows through **kwargs to _draw_hist_grouped()
        # where it gets popped + a UserWarning is issued (markers are meaningless
        # for histograms).
        # NOTE: 'markersize' deliberately NOT added — draw_hist() has no
        # markersize explicit param, so adding it would let it flow to ax.hist()
        # via vector dispatch and crash (matplotlib rejects markersize). Sonet51
        # P1 from v1.2 review.
        'marker', 'color',
        # Phase 13.37.DF: hist_errors (Poisson overlay flag) + linestyle_cycle
        # (per-group linestyle mode flag). Both are explicit params of
        # draw_hist() — R6 validator passes.
        'hist_errors', 'linestyle_cycle',
        # Phase 13.39.DF: time-axis formatting (pre-conversion approach)
        'time_format',
        # Phase 13.40.DF: cumulative histogram (CDF/ECDF/survival)
        'cumulative',
        # Phase 13.42.DF: Inline fits
        'fit',
        # Phase 13.42.DF FIX2 (ADV-3, Sonnet55 P2-2 carry-forward): per-call
        # fit textbox formatting overrides. See _PROFILE_FORWARDED_NAMES note.
        'fit_textbox_kwargs',
    )

    _SCATTER_FORWARDED_NAMES = (
        'selection', 'sample', 'color', 'size', 'marker', 'stats',
        'title', 'xlabel', 'ylabel', 'ax', 'save',
        'top_k',  # included: scatter.draw_scatter accepts top_k as scalar-mode group filter
        'cmap', 'colorbar', 'clabel', 'jitter',
        'same',
        'nan_policy',  # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        'facet_by',  # Phase 13.32.DF Sub-fix 3: extend AD-78 column-mode facet_by to scatter
        'facet_by_bins', 'facet_by_quantiles',  # Phase 13.32.DF Sub-fix 3 (AD-79)
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        'share_x', 'share_y', 'share_across_figures',
        'xerr', 'yerr',  # Phase 13.38.DF: scatter error bars (column name or df.eval())
        'time_format',  # Phase 13.39.DF: time-axis formatting (pre-conversion)
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        # NB: weights_vector accepted by scatter() but the per-curve weights have no
        # effect on scatter rendering — proposal §5.5; one-time UserWarning emitted.
        'selection_vector', 'weights_vector',
        'selection_labels', 'weights_labels',
        'selection_categorical', 'weights_categorical',
        'vector_compose', 'delta_facet',
        # Phase 13.42.DF: Inline fits
        'fit',
        # Phase 13.42.DF FIX2 (ADV-3, Sonnet55 P2-2 carry-forward): per-call
        # fit textbox formatting overrides. See _PROFILE_FORWARDED_NAMES note.
        'fit_textbox_kwargs',
    )
    # (previously absent — hist2d used inline kwargs handling).
    _HIST2D_FORWARDED_NAMES = (
        'selection', 'sample', 'bins', 'range', 'norm', 'stats',
        'title', 'xlabel', 'ylabel', 'ax', 'save',
        'top_k',
        'cmap', 'colorbar', 'clabel', 'vmin', 'vmax',
        'auto_title',
        'same',
        'stat_fields',
        'nan_policy',
        'facet_by', 'facet_by_bins', 'facet_by_quantiles',
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        'share_x', 'share_y', 'share_across_figures',
    )

    _DRAW_FORWARDED_NAMES = (
        'selection', 'color', 'size', 'marker',
        'bins', 'stats', 'norm', 'title', 'ax', 'sample', 'save',
        'same',
        'nan_policy',  # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        'facet_by',  # Phase 13.32.DF Sub-fix 3: facet_by reachable from draw() dispatcher
        'facet_by_bins', 'facet_by_quantiles',  # Phase 13.32.DF Sub-fix 3 (AD-79)
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        'share_x', 'share_y', 'share_across_figures',
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        'selection_vector', 'weights_vector',
        'selection_labels', 'weights_labels',
        'selection_categorical', 'weights_categorical',
        'vector_compose', 'delta_facet',
        # Phase 13.42.DF: Inline fits
        'fit',
        # PHASE_13_103 B2b C-1: named draw() parameter must reach the vector
        # profile path just as it already reaches the scalar typed path.
        'fit_textbox_kwargs',
        # Note: 'type' consumed for routing; 'figsize' deliberately excluded
        # (figure already created); 'facet' caught by R4 guard; 'group_by'
        # passed as explicit named arg to _draw_vector.
        # Phase 13.33.DF (AD-80/81/82): normalize / normalize_layout are
        # profile-only and intentionally NOT in this tuple — auto-forwarding
        # them would leak the kwargs to hist/scatter dispatch paths (and
        # bomb on matplotlib's `ax.hist(**kwargs)` since Polygon doesn't
        # accept normalize_layout).
        # Phase 13.51 §1.2.4 (audit S-3 correction): the prior comment claimed
        # these reach profile() via **kwargs. That was wrong — named params on
        # draw() are bound by Python and NEVER appear in **kwargs. They are
        # explicitly forwarded by each branch in the scalar dispatch ladder
        # (R-2 pattern, extended in Phase 13.51 to all 4 branches: profile,
        # hist, scatter, hist2d at drawer.py:4429/4441/4453/4459).
    )

    # Private kwargs that _draw_vector injects into iter_kwargs to suppress
    # per-iteration legend/title/tight_layout in the underlying plot modules.
    _VECTOR_SUPPRESS_KWARGS = (
        '_suppress_legend', '_suppress_title', '_suppress_layout',
        '_suppress_color_cycle',
    )

    # =========================================================================
    # Phase 13.57.DF AF-2' (K-1/K-3): C-7 typo guard, factored out of draw()
    # and extended to the typed-method surface. One function = one warn site,
    # so the warnings module deduplicates the draw()->typed delegation path.
    # =========================================================================

    @classmethod
    def _c7_known_kwargs(cls):
        """Live known-kwarg set for the C-7 guard (cached on the class).

        Built from the signatures of draw() + every typed plot method, the
        _*_FORWARDED_NAMES tuples, the matplotlib pass-through vocabulary
        (P-5), the cross-surface vocabulary, and the kept-forever aliases
        (D4: quantiles_mode). Live introspection — no hand-maintained list
        to go stale (AF-4 lesson).
        """
        cached = cls.__dict__.get('_C7_KNOWN_CACHE')
        if cached is not None:
            return cached
        known = set()
        for _mname in ('draw', 'hist', 'scatter', 'profile', 'hist2d',
                       'hexbin'):
            _m = getattr(cls, _mname)
            for _pname, _p in inspect.signature(_m).parameters.items():
                if _pname == 'self':
                    continue
                if _p.kind in (_p.VAR_KEYWORD, _p.VAR_POSITIONAL):
                    continue
                known.add(_pname)
        for _tname in ('_DRAW_FORWARDED_NAMES', '_HIST_FORWARDED_NAMES',
                       '_SCATTER_FORWARDED_NAMES', '_PROFILE_FORWARDED_NAMES',
                       '_HIST2D_FORWARDED_NAMES'):
            known.update(getattr(cls, _tname, ()))
        # Phase 13.57.DF AF-2' completeness: the consumption surface also
        # includes the INNER plot-function signatures (kwargs like
        # min_entries_2d travel via **kwargs into draw_profile2d and were
        # never in any outer signature or forwarded tuple) and the
        # _draw_vector channel kwargs (vector_style/group_style). Without
        # these, the typed-surface guard raises/warns on legitimate,
        # consumed parameters (full-suite regression caught both).
        try:
            from .plots import profile as _pmod, histogram as _hmod,                 scatter as _smod
            for _fn in (getattr(_pmod, 'draw_profile', None),
                        getattr(_pmod, 'draw_profile2d', None),
                        getattr(_hmod, 'draw_hist', None),
                        getattr(_hmod, 'draw_hist2d', None),
                        getattr(_hmod, 'draw_hexbin', None),
                        getattr(_smod, 'draw_scatter', None),
                        getattr(_smod, 'draw_scatter3d', None),
                        getattr(cls, '_draw_vector', None)):
                if _fn is None:
                    continue
                for _pname, _p in inspect.signature(_fn).parameters.items():
                    if _pname == 'self':
                        continue
                    if _p.kind in (_p.VAR_KEYWORD, _p.VAR_POSITIONAL):
                        continue
                    known.add(_pname)
        except Exception:
            pass  # guard must never break drawing

        # Phase 13.55.DF: dfdraw-internal flags travelling draw_batch->draw()
        # and _draw_vector->typed methods (Phase 13.57: the typed-surface
        # guard sees the _VECTOR_SUPPRESS_KWARGS sentinels on the vector
        # route — all internal sentinels are known-by-definition).
        known.add('_suppress_layout')
        known.update(_ND_FACET_PRESENTATION_KWARGS)
        known.update(getattr(cls, '_VECTOR_SUPPRESS_KWARGS', ()))
        # Inline-consumed kwargs (kwargs.get(...) reads, invisible to
        # signature introspection). Each entry cites its consumption site.
        known.add('min_entries_2d')   # drawer.py profile 3-colon route
        # Phase 13.57.DF D4: kept-forever prefixed alias (architect-ratified).
        known.add('quantiles_mode')
        known |= _MPL_PASSTHROUGH_KWARGS
        known |= _CROSS_SURFACE_KWARGS
        cls._C7_KNOWN_CACHE = frozenset(known)
        return cls._C7_KNOWN_CACHE

    @classmethod
    def _method_accepted_kwargs(cls, method_name):
        """Live per-method accepted set: signature + its forwarded tuple."""
        cache = cls.__dict__.get('_ACCEPTED_KWARGS_CACHE')
        if cache is None:
            cache = {}
            setattr(cls, '_ACCEPTED_KWARGS_CACHE', cache)
        if method_name in cache:
            return cache[method_name]
        _m = getattr(cls, method_name)
        acc = set()
        for _pname, _p in inspect.signature(_m).parameters.items():
            if _pname == 'self':
                continue
            if _p.kind in (_p.VAR_KEYWORD, _p.VAR_POSITIONAL):
                continue
            acc.add(_pname)
        acc.update(getattr(cls, f"_{method_name.upper()}_FORWARDED_NAMES", ()))
        # Matplotlib scatter's Normalize is a real point-layer property.
        # It travels by **kwargs into draw_scatter() (not a named public
        # dfdraw normalization). Stage B reuses that existing owner.
        if method_name == 'scatter':
            acc.add('norm')
        if method_name in ('draw', 'hist', 'profile', 'scatter', 'hist2d', 'hexbin'):
            acc.update(_ND_FACET_PRESENTATION_KWARGS)
        cache[method_name] = frozenset(acc)
        return cache[method_name]

    def _kwarg_typo_guard(self, kwargs, method=None):
        """Phase 13.46.DF C-7 guard, shared (Phase 13.57.DF AF-2' extension).

        Per kwarg:
        1. Known (signatures + forwarded + P-5 pass-through + aliases): pass.
           EXCEPT: when ``method`` is given (typed-method entry) and the kwarg
           is dfdraw-semantic but NOT accepted by that method, raise a clean
           ValueError — pre-13.57 these crashed inside matplotlib
           (PathCollection.set()/Line2D.set(), K-3 GUARD half).
        2. Close match to a known kwarg: raise with the proper name
           (architect K-2 Option A: the error indicates the proper name).
        3. Genuinely unknown: warn once (matplotlib pass-through still works,
           but the user now SEES it — K-3 WARN half).
        """
        if not kwargs:
            return
        import difflib
        import warnings
        known = self._c7_known_kwargs()
        accepted = (self._method_accepted_kwargs(method)
                    if method is not None else None)
        for _name in list(kwargs):
            if _name in known:
                # Phase 13.57.DF FX-4 (panel RV-1, Fable5_1 + GPT13): the
                # D4 alias is exempt ONLY where its target is accepted —
                # i.e. quantiles_mode passes on profile() (which pops it)
                # and falls through to the K-3 raise everywhere else.
                # Unconditional exemption let the alias sail into
                # matplotlib on hist/hist2d/hexbin/scatter (Polygon.set()/
                # QuadMesh.set() crashes — the exact AF-2' class).
                _alias_ok = (_name == 'quantiles_mode'
                             and accepted is not None
                             and 'quantile_mode' in accepted)
                if (accepted is not None
                        and _name in _DFDRAW_SEMANTIC_KWARGS
                        and _name not in accepted
                        and not _alias_ok):
                    raise ValueError(
                        f"Parameter {_name!r} is not applicable to "
                        f"{method}(). It would be forwarded to matplotlib "
                        f"and fail there. Remove it, or use the plot type "
                        f"that consumes it (dfdraw Phase 13.57.DF K-3 "
                        f"guard)."
                    )
                continue
            _near = difflib.get_close_matches(_name, known, n=1, cutoff=0.8)
            if _near:
                raise ValueError(
                    f"Unknown keyword argument {_name!r}. "
                    f"Did you mean {_near[0]!r}? "
                    f"(dfdraw Phase 13.46.DF C-7 typo guard.)"
                )
            warnings.warn(
                f"Unknown keyword argument {_name!r} — forwarded to "
                f"matplotlib or ignored. If this is a dfdraw typo, "
                f"check the API.",
                UserWarning, stacklevel=3,
            )

    # =========================================================================
    # Phase 13.32.DF Sub-fix 3 (AD-79): shared validation
    # for facet_by_bins/facet_by_quantiles. Used by profile()/hist()/hist2d()/
    # scatter() at entry. Ensures the binning kwargs are consistent with the
    # facet_by tagged union (must be column-mode, must not collide).
    # =========================================================================

    @staticmethod
    def _validate_facet_by_binning(facet_by, facet_by_bins, facet_by_quantiles, df):
        """Validate facet_by_bins/_quantiles inputs at plot-method entry.

        Raises ValueError on:
          - facet_by_bins/_quantiles set without facet_by= (orphan binning)
          - both facet_by_bins AND facet_by_quantiles set (mutex)
          - boolean True passed (must be integer, per AD-40 pattern)
          - facet_by is not a column name (e.g. channel enum 'group_by')
        
        Phase 13.41.DF v1.3 CP1-1 (Sonnet54 P1-A): list-form facet_by is
        validated by _normalize_facet_args in _dispatch_faceted_render.
        This str-only validator must early-return on list input to avoid
        `facet_by not in df.columns` raising TypeError: unhashable type 'list'.
        """
        # Phase 13.41.DF v1.3 CP1-1: list-form deferred to _normalize_facet_args
        if isinstance(facet_by, list):
            return
        
        if facet_by_bins is None and facet_by_quantiles is None:
            return
        if facet_by is None:
            raise ValueError(
                "facet_by_bins/facet_by_quantiles requires facet_by= to be set"
            )
        if facet_by_bins is not None and facet_by_quantiles is not None:
            raise ValueError(
                "Cannot specify both facet_by_bins and facet_by_quantiles"
            )
        if isinstance(facet_by_bins, bool) and facet_by_bins:
            raise ValueError(
                "facet_by_bins must be an integer (number of bins), not True. "
                "Example: facet_by_bins=5"
            )
        if isinstance(facet_by_quantiles, bool) and facet_by_quantiles:
            raise ValueError(
                "facet_by_quantiles must be an integer (number of quantile "
                "bins), not True. Example: facet_by_quantiles=5"
            )
        if df is None or facet_by not in df.columns:
            raise ValueError(
                f"facet_by_bins/facet_by_quantiles requires facet_by to be a "
                f"DataFrame column name (got facet_by={facet_by!r} which is a "
                f"channel name or not in df.columns)"
            )

    # =========================================================================
    # Phase 13.27.DF Commit 2 (Phase D, v1.2 §5.2 + §4.4): helpers for
    # selection_vector / weights_vector composition. Used by _draw_vector to
    # build per-curve iter_kwargs.
    # =========================================================================

    @staticmethod
    def _compute_vector_iteration_indices(n_y, selection_vector, weights_vector,
                                          vector_compose):
        """Phase 13.27.DF Commit 2 (v1.2 §4.2 + §5.2): compute the per-curve
        index triples (y_idx, sel_idx, w_idx) for the _draw_vector loop.

        Returns a list of length n_curves. Each entry is a 3-tuple of indices:
            y_idx   — index into y_list / x_list (always set)
            sel_idx — index into selection_vector (None if not active)
            w_idx   — index into weights_vector (None if not active)

        When both selection_vector and weights_vector are None or have length
        <= 1 (per AD-67: 1-element silently degrades to scalar), the result is
        bit-identical to the pre-Commit-2 zip(y_list, x_list) iteration:
            [(0, None, None), (1, None, None), ..., (n_y-1, None, None)]

        Raises ValueError per proposal §4.2 edge cases:
          - empty list anywhere
          - inner with mismatched lengths
          - invalid vector_compose value
        """
        # AD-67: 1-element silently degrades to scalar (cost-0 channel).
        # Treat as if the vector were None for iteration-count purposes.
        n_s = 0 if not selection_vector else len(selection_vector)
        n_w = 0 if not weights_vector else len(weights_vector)

        # §4.2.2 edge case — empty list raises
        if selection_vector is not None and n_s == 0:
            raise ValueError("selection_vector must be non-empty (use None to omit)")
        if weights_vector is not None and n_w == 0:
            raise ValueError("weights_vector must be non-empty (use None to omit)")

        # 1-element degrades — treat as "not active" for cardinality purposes
        sel_active = n_s >= 2
        w_active = n_w >= 2

        # No active list-valued channels → backward-compat zip behavior
        if not sel_active and not w_active:
            return [(i, None, None) for i in range(n_y)]

        if vector_compose == "inner":
            # All active axes must match length (n_y is always active)
            active_lengths = {n_y}
            if sel_active:
                active_lengths.add(n_s)
            if w_active:
                active_lengths.add(n_w)
            if len(active_lengths) > 1:
                raise ValueError(
                    f"3-axis inner requires equal lengths: vector={n_y}, "
                    f"selection_vector={n_s or 'unused'}, "
                    f"weights_vector={n_w or 'unused'}"
                )
            n_curves = n_y
            return [
                (i,
                 i if sel_active else None,
                 i if w_active else None)
                for i in range(n_curves)
            ]
        elif vector_compose == "outer":
            # Cross-product over active axes; 1-element degrades to a single
            # "None" index for that dimension.
            sel_range = range(n_s) if sel_active else [None]
            w_range = range(n_w) if w_active else [None]
            out = []
            for y_i in range(n_y):
                for s_i in sel_range:
                    for w_i in w_range:
                        out.append((y_i, s_i, w_i))
            return out
        else:
            raise ValueError(
                f"vector_compose must be 'inner' or 'outer', got "
                f"{vector_compose!r}"
            )

    @staticmethod
    def _combine_selections(global_sel, per_curve_sel):
        """Phase 13.27.DF Commit 2 (v1.2 §4.4): logical-AND composition of
        global `selection` with per-curve `selection_vector[i]`.

        Returns a string expression suitable for df.eval (per Class-1 contract).
        None propagates: combine(None, None) → None; combine(s, None) → s.
        """
        if global_sel and per_curve_sel:
            return f"({global_sel}) & ({per_curve_sel})"
        return global_sel or per_curve_sel  # None-safe

    @staticmethod
    def _combine_weights(global_w, per_curve_w):
        """Phase 13.27.DF Commit 2 (v1.2 §4.4): multiplicative composition of
        global `weights` with per-curve `weights_vector[i]`.

        Returns a string expression suitable for df.eval. None propagates.
        """
        if global_w and per_curve_w:
            return f"({global_w}) * ({per_curve_w})"
        return global_w or per_curve_w

    @classmethod
    def _lower_singleton_vectors(
        cls, *, selection=None, weights=None,
        selection_vector=None, weights_vector=None,
        selection_labels=None, weights_labels=None,
    ):
        """Lower AD-67 one-element vectors to their scalar semantics.

        A one-element list-valued channel has zero vector-channel cost but its
        sole semantic effect must survive.  Selection composes with the scalar
        selection by logical AND; weights compose multiplicatively, reusing
        the existing scalar/vector composition owners.

        Empty vectors retain the existing fail-loud contract.  Singleton
        vector labels currently have no scalar-label owner, so refuse them
        explicitly rather than silently discarding the user's label.
        """
        if selection_vector is not None:
            n_selection = len(selection_vector)
            if n_selection == 0:
                raise ValueError(
                    "selection_vector must be non-empty (use None to omit)"
                )
            if n_selection == 1:
                if selection_labels is not None:
                    if len(selection_labels) != 1:
                        raise ValueError(
                            "selection_labels length must match "
                            "selection_vector length"
                        )
                    raise ValueError(
                        "selection_labels is not applicable to a one-element "
                        "selection_vector: AD-67 lowers the vector to scalar "
                        "selection semantics. Omit selection_labels (or use "
                        "the plot's scalar label= where applicable)."
                    )
                selection = cls._combine_selections(
                    selection, selection_vector[0]
                )
                selection_vector = None

        if weights_vector is not None:
            n_weights = len(weights_vector)
            if n_weights == 0:
                raise ValueError(
                    "weights_vector must be non-empty (use None to omit)"
                )
            if n_weights == 1:
                if weights_labels is not None:
                    if len(weights_labels) != 1:
                        raise ValueError(
                            "weights_labels length must match "
                            "weights_vector length"
                        )
                    raise ValueError(
                        "weights_labels is not applicable to a one-element "
                        "weights_vector: AD-67 lowers the vector to scalar "
                        "weights semantics. Omit weights_labels (or use the "
                        "plot's scalar label= where applicable)."
                    )
                weights = cls._combine_weights(weights, weights_vector[0])
                weights_vector = None

        return (
            selection, weights, selection_vector, weights_vector,
            selection_labels, weights_labels,
        )

    # =========================================================================
    # Phase 13.30.DF v1.0 — Class-2 column-reference parameter tuples.
    # (RESTORED in Phase 13.31 after the initial Phase 13.31 patch was
    # generated from a pre-Phase-13.30 source snapshot and accidentally
    # clobbered this block. See Phase 13.31 lesson note in the commit msg.)
    #
    # Mirror of _*_FORWARDED_NAMES discipline: single source of truth + one
    # validation loop per plot type. plots/_validation.py iterates these to
    # enforce that string-valued column-reference parameters name real columns,
    # raising ValueError instead of silently falling back to ungrouped mode.
    #
    # Parameter class taxonomy (Phase 13.30 proposal §3):
    #   Class 2 — column reference (strict): listed here.
    #     Examples: group_by (today); selection_vector, weights_vector
    #     (Phase 13.27 Commit 2 — anticipated by *_COLUMN_REFERENCE_LISTS).
    #   Class 4 — expression-or-column (permissive): NOT listed here.
    #     Examples: weights (handled by _eval_weights with df.eval fallback).
    #
    # Phase 13.31.DF (AD-78) NOTE: 'facet_by' is a tagged union (channel-name
    # enum OR DataFrame column name) and is therefore NOT a Class-2 parameter.
    # 'facet_by' must NOT be added to these tuples — Sonnet P1 catch in AD-78
    # cross-review. facet_by validation lives in _dispatch_faceted_render()
    # via the AD-78 §2 disambiguation algorithm.
    #
    # Adding a Class-4 parameter here would break the existing
    # expression-accepting contract.
    #
    # Validated at module import by _validate_forwarded_names() (extended for
    # this phase): every entry must be a real parameter of the target method.
    # =========================================================================

    _PROFILE_COLUMN_REFERENCES = ('group_by',)
    _HIST_COLUMN_REFERENCES    = ('group_by',)
    _SCATTER_COLUMN_REFERENCES = ('group_by',)
    _DRAW_COLUMN_REFERENCES    = ('group_by',)
    # hist2d / hexbin have no group_by parameter — empty tuples document that
    # explicitly. Adding group_by to those plot types in a future phase requires
    # also appending here.
    _HIST2D_COLUMN_REFERENCES  = ()
    _HEXBIN_COLUMN_REFERENCES  = ()

    # Reserved for Phase 13.27.DF Commit 2 (selection_vector / weights_vector).
    # Each entry names a parameter that is List[str] of column references.
    # Empty for v1.0 of Phase 13.30; Commit 2 fills them and adds a list-aware
    # validator overload.
    _PROFILE_COLUMN_REFERENCE_LISTS = ()
    _HIST_COLUMN_REFERENCE_LISTS    = ()
    _SCATTER_COLUMN_REFERENCE_LISTS = ()

    def _resolve_vector_channel_assignment(
        self, n_vector, group_by=None, group_style='color', vector_style=None,
        selection_vector=None, weights_vector=None,
        selection_categorical=False, weights_categorical=False,
        quantiles=None, quantile_mode='auto', quantile_style=None,
    ):
        """Resolve the visual-channel assignment for one logical vector plot.

        BUG_dfdraw_20260910_vector_facet_channel_assignment_fit_aggregation
        (BUG-A). Sole owner of the Algorithm A entry point for vector
        dispatch: builds the DataChannel list and calls ``assign_channels()``
        exactly once.

        Extracted from ``_draw_vector`` so a faceted vector plot can resolve
        channels ONCE for the whole figure and reuse the same assignment in
        every facet panel. Resolving per panel would let the same vector
        branch pick a different colour/linestyle/marker in different panels,
        and would break the ``assign_channels <= 1 per logical plot``
        invariant locked by
        ``test_IAP_5_facet_dispatch_idempotent``.

        Returns
        -------
        dict
            ``{'assignment': {channel_name: visual_channel},
               'has_quantile_channel': bool}``
            ``assignment`` is the raw Algorithm A output; callers derive
            ``vector_style`` / ``group_style`` / ``quantile_style`` from it.
        """
        from .channels import DataChannel, assign_channels

        # Determine quantile channel cost (Step 0 — zero-cost modes consume
        # no visual channel slot). The actual quantile_mode resolution lives
        # in plots/profile.py:_detect_quantile_mode; we mirror its decision
        # here only to know whether quantiles add a channel.
        _has_quantile_channel = False
        _q_card = 0
        if quantiles is not None and len(quantiles) > 0:
            _resolved_mode = quantile_mode
            if _resolved_mode == 'auto':
                from .plots.profile import _detect_quantile_mode
                _resolved_mode = _detect_quantile_mode(list(quantiles))
            if _resolved_mode == 'discrete':
                _has_quantile_channel = True
                _q_card = len(quantiles)

        # Build DataChannel list (vector is always present; group_by and
        # quantile are optional cost-bearing channels).
        _channels = [
            DataChannel(
                'vector',
                is_categorical=True,
                cardinality=n_vector,
                requested_style=vector_style,
                cost=1,
            ),
        ]
        if group_by is not None:
            _g_card = get_style_value("channels.cycles.color_count", 10)
            _channels.append(DataChannel(
                'group_by',
                is_categorical=True,
                cardinality=_g_card,
                requested_style=group_style,
                cost=1,
            ))
        if _has_quantile_channel:
            _channels.append(DataChannel(
                'quantiles',
                is_categorical=False,
                cardinality=_q_card,
                requested_style=quantile_style,
                cost=1,
            ))

        # Phase 13.27.DF Commit 2 (v1.2 §3.1): selection_delta / weights_delta
        # channels. AD-67: 1-element list silently degrades to scalar (cost 0,
        # not added). AD-61: is_categorical controlled by the categorical kwarg.
        if selection_vector is not None and len(selection_vector) >= 2:
            _channels.append(DataChannel(
                'selection_delta',
                is_categorical=selection_categorical,
                cardinality=len(selection_vector),
                requested_style=None,
                cost=1,
            ))
        if weights_vector is not None and len(weights_vector) >= 2:
            _channels.append(DataChannel(
                'weights_delta',
                is_categorical=weights_categorical,
                cardinality=len(weights_vector),
                requested_style=None,
                cost=1,
            ))

        return {
            'assignment': assign_channels(_channels),
            'has_quantile_channel': _has_quantile_channel,
        }

    def _draw_vector(self, y_list, x_list, draw_method,
                     vector_style=None, group_style='color',
                     group_by=None, **kwargs):
        """
        Draw multiple (y, x) pairs overlaid on one axes (Phase 13.16.DF).
        
        Parameters
        ----------
        y_list, x_list : list
            Parallel lists from _parse_expr (already broadcast to same length).
        draw_method : bound method
            One of self.profile, self.hist, self.scatter.
        vector_style : str, optional
            Channel distinguishing vector curves: 'color', 'linestyle', 'marker'.
            Context-dependent default:
                - Without group_by: 'color' (existing same=True cycle)
                - With group_by:    'linestyle' (color reserved for groups)
        group_style : str, default 'color'
            Channel distinguishing groups (when group_by is set).
        group_by : str, optional
            Grouping column, passed through to each iteration.
        **kwargs
            All other parameters passed to draw_method.
        
        Returns
        -------
        (fig, ax, stats_list)
            stats_list is list[dict] — one entry per (y_i, x_i) pair.
        """
        # P0-4: extract 'same' from outer kwargs to avoid collision
        outer_same = kwargs.pop('same', False)

        # =====================================================================
        # Phase 13.27.DF Commit 2 (Phase D, v1.2 §5.2): extract list-valued
        # selection/weights kwargs and per-curve label management kwargs.
        # These never propagate as scalar kwargs to draw_method — they govern
        # the per-iteration composition (see §4.2 + §4.4).
        # =====================================================================
        _selection_vector  = kwargs.pop('selection_vector',  None)
        _weights_vector    = kwargs.pop('weights_vector',    None)
        _selection_labels  = kwargs.pop('selection_labels',  None)
        _weights_labels    = kwargs.pop('weights_labels',    None)
        _selection_categorical = kwargs.pop('selection_categorical', False)
        _weights_categorical   = kwargs.pop('weights_categorical',   False)
        _vector_compose    = kwargs.pop('vector_compose',    'inner')
        _delta_facet       = kwargs.pop('delta_facet',       None)
        _stagef_token = kwargs.pop('_stagef_singleton_std_nd', None)
        if _stagef_token is not None and _stagef_token is not _STAGEF_SINGLETON_STD_TOKEN:
            raise TypeError("_stagef_singleton_std_nd is an internal dfdraw parameter")
        _stagef_singleton_std_nd = (_stagef_token is _STAGEF_SINGLETON_STD_TOKEN)

        # NB: scatter() emits UserWarning + drops weights_vector at its method
        # entry (proposal §5.5). By the time we get here in scatter's vector
        # path, weights_vector has already been forced to None. No additional
        # check needed in _draw_vector.

        # P1-1 + GPT5 fix: only reset color cycle when NOT chaining onto existing overlay
        if not outer_same:
            self._reset_color_cycle()
        # else: continue existing cycle (preserves SAME.axes_reuse contract)
        
        # P1-10 / architect Q4: auto_title defaults True for vector mode
        # BUT only for methods that actually accept auto_title (profile, hist)
        # Scatter does not have auto_title in its signature.
        import inspect
        try:
            sig_params = inspect.signature(draw_method).parameters
            supports_auto_title = 'auto_title' in sig_params
        except (TypeError, ValueError):
            supports_auto_title = False
        if supports_auto_title and 'auto_title' not in kwargs:
            kwargs['auto_title'] = True
        # If the caller passed auto_title but the method doesn't support it,
        # strip it to avoid matplotlib TypeError.
        if not supports_auto_title:
            kwargs.pop('auto_title', None)
        
        # Phase 13.16.DF FIX1 + 13.26.DF Phase B contract:
        # Reject obvious user-vs-user channel collisions before Algorithm A,
        # preserving the existing error message ("cannot both use ..."). This
        # short-circuit only fires when the user explicitly set
        # vector_style == group_style; downstream Algorithm A still handles
        # subtler collisions (e.g., per-call kwarg vs style.default).
        if (group_by is not None
            and vector_style is not None
            and vector_style == group_style):
            raise ValueError(
                f"vector_style and group_style cannot both use {vector_style!r}. "
                f"Choose different channels from {self._VALID_STYLE_CHANNELS}."
            )

        # BUG-A: channel resolution is owned by
        # _resolve_vector_channel_assignment. A faceted vector plot resolves
        # ONCE at the coordinator and passes the result in via
        # _resolved_channel_assignment, so assign_channels() is not re-entered
        # per facet panel (IAP-5 invariant) and every panel uses the same
        # branch -> visual channel mapping.
        # Locally-needed activity flags (used further down this method).
        _sel_active = _selection_vector is not None and len(_selection_vector) >= 2
        _w_active   = _weights_vector   is not None and len(_weights_vector)   >= 2

        # Consumed from a private instance attribute rather than a kwarg,
        # so the public profile()/hist()/scatter() kwarg surface is
        # unchanged and no unknown-keyword warning is emitted.
        _resolved = getattr(self, '_pending_channel_assignment', None)
        if _resolved is not None:
            self._pending_channel_assignment = None
        if _resolved is None:
            _resolved = self._resolve_vector_channel_assignment(
                n_vector=len(y_list),
                group_by=group_by,
                group_style=group_style,
                vector_style=vector_style,
                selection_vector=_selection_vector,
                weights_vector=_weights_vector,
                selection_categorical=_selection_categorical,
                weights_categorical=_weights_categorical,
                quantiles=kwargs.get('quantiles'),
                quantile_mode=kwargs.get('quantile_mode', 'auto'),
                quantile_style=kwargs.get('quantile_style'),
            )
        _assignment = _resolved['assignment']
        _has_quantile_channel = _resolved['has_quantile_channel']

        # PHASE_13_96 Stage D: reserve marker identity for the independent
        # statistic dimension. The existing vector/selection/weight resolver
        # stays the sole owner of B; refuse a channel collision before the
        # first curve is drawn, rather than silently replacing branch markers.
        _stat_vector = kwargs.get('stat_list') if draw_method == self.profile else None
        if _stat_vector is not None:
            if (('median' in _stat_vector or 'quantiles' in _stat_vector)
                    and (kwargs.get('weights') is not None or _w_active)):
                raise NotImplementedError(
                    "statistic vector with median or quantiles and weights "
                    "is unsupported: weighted median/quantiles have no "
                    "validated estimator; choose mean/std/sem")
            if _stagef_singleton_std_nd:
                if list(_stat_vector) != ['std']:
                    raise NotImplementedError(
                        "PHASE_13_96 Stage F private route supports only stat_list=['std']")
                if _has_quantile_channel:
                    raise NotImplementedError(
                        "PHASE_13_96 Stage F does not compose discrete quantile channels")
            else:
                if 'marker' in _assignment.values():
                    raise NotImplementedError(
                        "statistic marker channel unavailable: existing vector "
                        "branches already use marker. Reduce vector dimensions "
                        "or render statistics in separate calls")
                if _has_quantile_channel:
                    raise NotImplementedError(
                        "statistic and discrete quantile channels exceed the "
                        "current visual-channel capacity; use a quantile band "
                        "or separate plots")
                if kwargs.get('color') is not None and (
                        len(y_list) > 1 or _sel_active or _w_active):
                    raise ValueError(
                        "statistic vector requires distinct branch colors; "
                        "omit explicit color= or plot branches separately")

        # Resolve scalar styles from the assignment.
        vector_style = _assignment.get('vector', vector_style or 'color')
        if group_by is not None:
            group_style = _assignment.get('group_by', group_style)
        if _has_quantile_channel:
            kwargs['quantile_style'] = _assignment.get('quantiles')
        
        # Validate channel names
        if vector_style not in self._VALID_STYLE_CHANNELS:
            raise ValueError(
                f"vector_style must be one of {self._VALID_STYLE_CHANNELS}, "
                f"got {vector_style!r}"
            )
        if group_style not in self._VALID_STYLE_CHANNELS:
            raise ValueError(
                f"group_style must be one of {self._VALID_STYLE_CHANNELS}, "
                f"got {group_style!r}"
            )
        
        # Channel collision check (only meaningful when group_by is set)
        if group_by is not None and vector_style == group_style:
            raise ValueError(
                f"vector_style and group_style cannot both use {vector_style!r}. "
                f"Choose different channels from {self._VALID_STYLE_CHANNELS}."
            )
        
        # PHASE_13_100: Figure-level pair bin ranges, resolved before
        # partitioning into ordinary facet cells. Private one-shot state on
        # the per-cell drawer avoids widening the public profile() signature.
        _paired_x_ranges = getattr(self, '_pending_pairwise_x_ranges', None)
        _paired_x_strategies = getattr(self, '_pending_pairwise_x_strategies', None)
        if _paired_x_ranges is not None:
            self._pending_pairwise_x_ranges = None
            self._pending_pairwise_x_strategies = None
            if (len(_paired_x_ranges) != len(y_list)
                    or _paired_x_strategies is None
                    or len(_paired_x_strategies) != len(y_list)):
                raise RuntimeError('paired X range metadata must match vector branches')
        # PHASE_13_103 B2: only the ordinary ungrouped vector-profile
        # overlay owns a consolidated fit annotation.  Keep each scalar
        # branch fit and its overlay unchanged; aggregate the retained
        # fit payloads for one call to the existing textbox renderer.
        _b2_vector_fit = (draw_method == self.profile
                          and kwargs.get('fit') is not None
                          and len(y_list) > 1 and group_by is None)
        _b2_fit_curves = []
        _b2_fit_results = []
        stats_list = []
        _stat_branch_visuals = []  # branch identity and factored legend
        per_curve_sanitize = []  # Phase 13.27.DF Commit 2 v1.2 §5.2.1
        fig, ax = None, None

        # Phase 13.27.DF Commit 2 (v1.2 §5.2): compute iteration indices.
        # When selection_vector/weights_vector are None or 1-element, this is
        # bit-identical to the pre-Commit-2 zip(y_list, x_list) iteration:
        # [(0, None, None), (1, None, None), ..., (n_y-1, None, None)].
        iteration_indices = self._compute_vector_iteration_indices(
            n_y=len(y_list),
            selection_vector=_selection_vector,
            weights_vector=_weights_vector,
            vector_compose=_vector_compose,
        )
        n_iter = len(iteration_indices)

        # Phase 13.27.DF Commit 2 (v1.2 §3.1): assigned visual channels for
        # the per-curve delta channels. None when the channel is not active.
        _selection_visual = _assignment.get('selection_delta')
        _weights_visual   = _assignment.get('weights_delta')

        for i, (y_idx, sel_idx, w_idx) in enumerate(iteration_indices):
            y = y_list[y_idx]
            x = x_list[y_idx]
            expr = f"{y}:{x}" if x is not None else y
            iter_kwargs = dict(kwargs)
            if _paired_x_ranges is not None:
                iter_kwargs['range'] = _paired_x_ranges[y_idx]

            # Phase 13.42.DF FIX1 (D5/R2): vector fit pairing. v1.0 passed the
            # full fit list to each Y-channel iteration ⇒ compound-broadcast
            # on every curve, deviating from v1.4 §6.3 verbatim spec. Per
            # architect 2026-05-26 ("Pairs yes or vector-scalar"): slice the
            # fit list per channel (pairing); scalar broadcasts to all
            # channels (v1.0 behavior preserved for scalar input).
            _user_fit = iter_kwargs.get('fit', None)
            if _user_fit is not None and isinstance(_user_fit, list):
                n_channels = len(y_list)
                if len(_user_fit) != n_channels:
                    raise ValueError(
                        f"[vector_fit] length mismatch: {len(_user_fit)} fits "
                        f"vs {n_channels} channels. Fix: provide list of length "
                        f"{n_channels} (per-channel pairing) or a single fit "
                        f"(broadcast)."
                    )
                # D5/I-2 (v1.1): nested-list form e.g. fit=[[a],[b,c]] is
                # explicitly NOT in FIX1 scope; defer to FIX2. Each pairing
                # slot is one fit spec.
                _slot = _user_fit[y_idx]
                if isinstance(_slot, list):
                    raise ValueError(
                        "[vector_fit] nested list fit spec (e.g. "
                        "[[fit_a],[fit_b,fit_c]]) is not supported in FIX1. "
                        "Fix: use scalar fit (broadcast) or flat list of "
                        "length N (pairing). FIX2 may add nested-list compound."
                    )
                iter_kwargs['fit'] = _slot
            # Scalar (str/dict/callable) → keep as-is; downstream broadcasts.

            # Phase 13.27.DF Commit 2 (v1.2 §4.4): logical AND composition of
            # global selection with per-curve selection_vector[sel_idx];
            # multiplicative composition of global weights with per-curve
            # weights_vector[w_idx]. Done at string level — draw_method sees
            # a single composed selection/weights string per iteration.
            if _sel_active and sel_idx is not None:
                iter_kwargs['selection'] = self._combine_selections(
                    kwargs.get('selection'), _selection_vector[sel_idx]
                )
            if _w_active and w_idx is not None:
                iter_kwargs['weights'] = self._combine_weights(
                    kwargs.get('weights'), _weights_vector[w_idx]
                )

            # Apply vector style channel for this iteration.
            # Phase 13.16.DF FIX1 B1b: use setdefault so user-supplied
            # linestyle/marker survives instead of being clobbered.
            # Phase 13.26.DF Phase B: cycles read from style keys
            # (channels.cycles.linestyle / channels.cycles.marker), replacing
            # the _LINESTYLE_CYCLE / _MARKER_CYCLE class constants.
            # Phase 13.27.DF Commit 2: use y_idx (NOT loop counter i) for the
            # cycle position — preserves bit-identical behavior in the no-vec
            # case (y_idx == i then) and produces stable styling per y in the
            # outer-compose case.
            if vector_style == 'linestyle':
                _ls_cycle = get_style_value(
                    "channels.cycles.linestyle",
                    list(self._LINESTYLE_CYCLE),
                )
                iter_kwargs.setdefault(
                    'linestyle',
                    _ls_cycle[y_idx % len(_ls_cycle)],
                )
                # P1-2: suppress same=True color cycle so group_by colors are preserved
                if group_by is not None:
                    iter_kwargs['_suppress_color_cycle'] = True
            elif vector_style == 'marker':
                _mk_cycle = get_style_value(
                    "channels.cycles.marker",
                    list(self._MARKER_CYCLE),
                )
                iter_kwargs.setdefault(
                    'marker',
                    _mk_cycle[y_idx % len(_mk_cycle)],
                )
                if group_by is not None:
                    iter_kwargs['_suppress_color_cycle'] = True
            # vector_style == 'color': rely on existing same=True color cycle

            # Phase 13.27.DF Commit 2 (v1.2 §3.1): apply selection_delta /
            # weights_delta visual channels independently. Algorithm A
            # guarantees disjoint visual assignments — these branches never
            # clobber the vector_style branch above.
            if _sel_active and sel_idx is not None:
                if _selection_visual == 'linestyle':
                    _ls_cycle = get_style_value(
                        "channels.cycles.linestyle",
                        list(self._LINESTYLE_CYCLE),
                    )
                    iter_kwargs.setdefault(
                        'linestyle',
                        _ls_cycle[sel_idx % len(_ls_cycle)],
                    )
                elif _selection_visual == 'marker':
                    _mk_cycle = get_style_value(
                        "channels.cycles.marker",
                        list(self._MARKER_CYCLE),
                    )
                    iter_kwargs.setdefault(
                        'marker',
                        _mk_cycle[sel_idx % len(_mk_cycle)],
                    )
                # 'color' relies on same=True color cycle (advances per-iteration)
            if _w_active and w_idx is not None:
                if _weights_visual == 'linestyle':
                    _ls_cycle = get_style_value(
                        "channels.cycles.linestyle",
                        list(self._LINESTYLE_CYCLE),
                    )
                    iter_kwargs.setdefault(
                        'linestyle',
                        _ls_cycle[w_idx % len(_ls_cycle)],
                    )
                elif _weights_visual == 'marker':
                    _mk_cycle = get_style_value(
                        "channels.cycles.marker",
                        list(self._MARKER_CYCLE),
                    )
                    iter_kwargs.setdefault(
                        'marker',
                        _mk_cycle[w_idx % len(_mk_cycle)],
                    )

            if group_by is not None:
                iter_kwargs['group_by'] = group_by

            if _stat_vector is not None:
                if _stagef_singleton_std_nd:
                    # Stage F singleton std consumes no visual channel. Group
                    # color remains owned by the globally classified group and
                    # the two expression branches keep their vector markers.
                    iter_kwargs['_suppress_color_cycle'] = True
                    _stat_branch_visuals.append({
                        'expression': expr, 'color': 'black',
                        'marker': iter_kwargs.get('marker'),
                        'linestyle': iter_kwargs.get('linestyle', 'none'),
                        'selection_index': sel_idx,
                        'weights_index': w_idx,
                        'selection': (None if sel_idx is None else _selection_vector[sel_idx]),
                        'weights': (None if w_idx is None else _weights_vector[w_idx]),
                    })
                    iter_kwargs['_stagef_singleton_std_nd'] = _STAGEF_SINGLETON_STD_TOKEN
                else:
                    # One branch color for all of its statistic curves. Reuse the
                    # resolved color owner (not the statistic index) so B × S does
                    # not reset its visual identity for each S member.
                    _color_owner = next((key for key in (
                        'vector', 'selection_delta', 'weights_delta')
                        if _assignment.get(key) == 'color'), 'vector')
                    _color_idx = {'vector': y_idx,
                                  'selection_delta': sel_idx or 0,
                                  'weights_delta': w_idx or 0}[_color_owner]
                    import matplotlib.pyplot as _plt
                    _palette = _plt.colormaps.get_cmap(
                        get_style_value('colors.palette', 'tab10'))
                    iter_kwargs['color'] = _palette(_color_idx % 10)
                    iter_kwargs['_suppress_color_cycle'] = True
                    _stat_branch_visuals.append({
                        'expression': expr, 'color': iter_kwargs['color'],
                        'marker': iter_kwargs.get('marker'),
                        'linestyle': iter_kwargs.get('linestyle', '-'),
                        'selection_index': sel_idx,
                        'weights_index': w_idx,
                        'selection': (None if sel_idx is None else _selection_vector[sel_idx]),
                        'weights': (None if w_idx is None else _weights_vector[w_idx]),
                    })

            # First iteration uses outer same; subsequent always same=True
            iter_kwargs['same'] = outer_same if i == 0 else True

            # Phase 13.16.DF FIX1 (B2-B5): suppress per-iteration legend / title /
            # tight_layout in the underlying plot modules. We perform a single
            # post-loop pass below for legend and layout.
            # Title: suppress on iterations 0..N-2; let the LAST iteration's
            # title through (the plot module's auto_title logic handles it
            # correctly for the final y-var). Post-loop helper may override
            # with a better common-prefix title if the auto_title import works.
            iter_kwargs['_suppress_legend'] = True
            iter_kwargs['_suppress_title'] = (i < n_iter - 1)
            iter_kwargs['_suppress_layout'] = True

            # B1: attach scientific expression identity to the *rendered*
            # singleton-std curve.  The existing shared facet legend composer
            # can then factor expression colors without guessing a proxy.
            _prior_line_count = len(iter_kwargs['ax'].lines) if (
                _stat_vector is not None and list(_stat_vector) == ['std']
                and group_by is None and iter_kwargs.get('ax') is not None
            ) else 0
            # Identify fit textboxes present before this scalar branch.
            # With same=True, earlier unrelated fit annotations must survive.
            _b2_axis_before = iter_kwargs.get('ax')
            if (_b2_vector_fit and _b2_axis_before is None
                    and iter_kwargs['same']):
                # same=True may reuse the previous axes without an explicit
                # ax= argument; do not remove its pre-existing fit annotation.
                _b2_axis_before = getattr(self, '_last_ax', None)
                if _b2_axis_before is None:
                    # B2b C-2: a new DFDraw instance still reuses pyplot's
                    # active axes for same=True. Snapshot previous artists
                    # from that same axes before rendering scalar branches.
                    import matplotlib.pyplot as _b2_plt
                    if _b2_plt.get_fignums():
                        _b2_axis_before = _b2_plt.gca()
            _b2_prior_fit_boxes = (
                {t for t in _b2_axis_before.texts
                 if getattr(t, '_dfdraw_fit_textbox', False)}
                if _b2_vector_fit and _b2_axis_before is not None else set()
            )
            _b2_prior_line_count = (
                len(_b2_axis_before.lines) if _b2_vector_fit
                and _b2_axis_before is not None else 0
            )
            fig, ax, stats = draw_method(expr, **iter_kwargs)
            if _b2_vector_fit and ax is not None:
                # A first profile with implicit matplotlib color can consume
                # the C0 cycle, while its fit overlay advances to C1. Match
                # each newly rendered fit overlay to that branch's first
                # existing profile line without refitting or recoloring data.
                _b2_added_lines = ax.lines[_b2_prior_line_count:]
                _b2_successful_fits = (
                    sum(r.get('fit_status') == 'ok' and
                        r.get('function') is not None
                        for group in stats.get('fit', []) for r in group)
                    if isinstance(stats, dict) else 0
                )
                if (_b2_successful_fits and
                        len(_b2_added_lines) > _b2_successful_fits):
                    _b2_profile_color = _b2_added_lines[0].get_color()
                    for _fit_line in _b2_added_lines[-_b2_successful_fits:]:
                        _fit_line.set_color(_b2_profile_color)
                # Remove only NEW boxes from this iteration, never titles,
                # quantile labels, or boxes from an earlier same=True call.
                for _textbox in tuple(ax.texts):
                    if (getattr(_textbox, '_dfdraw_fit_textbox', False)
                            and _textbox not in _b2_prior_fit_boxes):
                        _textbox.remove()
                if isinstance(stats, dict) and stats.get('fit'):
                    _b2_fit_curves.append({'label': str(y_list[y_idx])})
                    # Reuse already-fitted branch results; no re-fitting.
                    _b2_fit_results.append(stats['fit'][0])
            if (_stat_vector is not None and list(_stat_vector) == ['std']
                    and group_by is None and ax is not None):
                for _line in ax.lines[_prior_line_count:]:
                    _line._dfdraw_facet_semantic = {
                        'kind': 'expression', 'expression': str(y_list[y_idx])
                    }
            if _paired_x_strategies is not None and isinstance(stats, dict):
                # Preserve the truthful user-requested autorange strategy.
                # The scalar renderer receives the pre-resolved (lo, hi)
                # and would otherwise report it as an 'explicit' range.
                stats['autorange_strategy'] = _paired_x_strategies[y_idx]
            if _stat_vector is not None:
                # Deterministic, programmatic (branch, statistic) identity;
                # numeric arrays remain in stats['statistic_curves'].
                stats['statistic_branch'] = {
                    'index': i,
                    'expression': expr,
                    'expression_index': y_idx,
                    'selection_index': sel_idx,
                    'weights_index': w_idx,
                    'selection': _stat_branch_visuals[-1]['selection'],
                    'weights': _stat_branch_visuals[-1]['weights'],
                }
            stats_list.append(stats)

            # Phase 13.27.DF Commit 2 v1.2 §5.2.1: aggregate per-curve sanitize stats
            if isinstance(stats, dict) and 'sanitize_stats' in stats:
                per_curve_sanitize.append(stats['sanitize_stats'])
        
        if _b2_vector_fit and ax is not None and _b2_fit_results:
            from .plots._fit_render import render_fit_textbox
            # Use the existing formatter and explicit caller overrides.
            # Compact default prevents a four-branch textbox from becoming
            # four full-height multiline blocks in small ordinary facets.
            _b2_textbox_options = dict(kwargs.get('fit_textbox_kwargs') or {})
            _b2_textbox_options.setdefault('format', 'compact')
            render_fit_textbox(
                ax, _b2_fit_curves, _b2_fit_results,
                facet_mode=bool(kwargs.get('_facet_mode', False)),
                textbox_kwargs=_b2_textbox_options,
                wrap_to_axes=True,  # B2b: bounded four-branch fit presentation
            )

        if _stat_vector is not None and ax is not None:
            from matplotlib.lines import Line2D
            # Two independent legend factors (B + S entries, never B × S).
            # Artist labels remain statistic-owned for numerical inspection.
            proxies, labels = [], []
            for i, item in enumerate(_stat_branch_visuals):
                tag = item['expression']
                if item['selection'] is not None:
                    _selection_tag = (str(_selection_labels[item['selection_index']])
                        if _selection_labels is not None else item['selection'])
                    tag += f" | selection={_selection_tag}"
                if item['weights'] is not None:
                    _weights_tag = (str(_weights_labels[item['weights_index']])
                        if _weights_labels is not None else item['weights'])
                    tag += f" | weights={_weights_tag}"
                if _stagef_singleton_std_nd:
                    proxies.append(Line2D([0], [0], color='black',
                                           marker=item.get('marker'), linestyle='None'))
                else:
                    proxies.append(Line2D([0], [0], color=item['color'],
                                           linestyle=item['linestyle']))
                labels.append(tag)
            if not _stagef_singleton_std_nd:
                _stat_markers = {'mean': kwargs.get('marker') or 'o', 'median': 'D',
                                 'std': '^', 'sem': 'v', 'quantiles': None}
                for name in _stat_vector:
                    proxies.append(Line2D([0], [0], color='black',
                        marker=_stat_markers[name], linestyle='-' if name=='quantiles' else 'None'))
                    labels.append(name)
            _legend_spec = kwargs.get('legend')
            _explicit_hide = (kwargs.get('show_legend') is False
                              or _legend_spec is False
                              or _legend_spec == 'none')
            if _explicit_hide:
                # The historical same=True overlay helper installs a
                # legend during each branch, even though our local renderer
                # suppressed legend. Respect explicit legend=False here.
                old_legend = ax.get_legend()
                if old_legend is not None:
                    old_legend.remove()
            else:
                ax.legend(proxies, labels,
                          loc=get_style_value('legend.loc', 'best'),
                          fontsize=get_style_value('legend.fontsize', 9),
                          title='Branches / Statistics')

        # Phase 13.16.DF FIX1 (B2): post-loop main-group legend dedup.
        # Underlying plot modules collected handles via ax.scatter/plot label= but
        # we suppressed their legend calls. Now build a deduplicated legend.
        if group_by is not None and ax is not None:
            self._add_vector_main_legend_dedup(ax)
        
        # P1-6: secondary legend for vector + group_by (existing behavior)
        if group_by is not None and ax is not None and vector_style != 'color':
            self._add_vector_legend(ax, y_list, x_list, vector_style)
        
        # Phase 13.16.DF FIX1 (B3+B4): post-loop title.
        # Only needed when group_by is set — each iteration produces a group-specific
        # title that needs dedup. Without group_by, the last iteration's title
        # (produced by _suppress_title=False on the final iteration) is correct.
        if group_by is not None and ax is not None:
            self._set_vector_title_with_groupby(
                ax, y_list, x_list,
                explicit_title=kwargs.get('title'),
                auto_title=kwargs.get('auto_title', False),
                group_by=group_by,
                selection=kwargs.get('selection'),
                weights=kwargs.get('weights'),
            )
        
        # PHASE_13_116_DF D116-01 (Architect decision 3 and option (a) of
        # 2026-11-25): the title of several expressions on one Axes names
        # every expression once.  Before, the titles appended per branch by
        # same=True dropped the first branch ('rA0 vs x\nrA1 vs x' for
        # [rC,rA0,rA1]) and were appended after a caller's title=.  The
        # automatic title now has the style of the faceted title: "[a,b,c]"
        # for a histogram, "[a,b,c] vs x" for a profile, plus the selection
        # line once; a caller's title= wins and stands alone.
        # Branches that differ by selection_vector/weights_vector keep their
        # per-branch selection subtitles: those name what tells the branches
        # apart (their legend entries repeat the expression, KD-12).
        _vector_hist = draw_method == self.hist and group_by is None
        _vector_title = (draw_method in (self.hist, self.profile)
                         and group_by is None and ax is not None
                         and not (_sel_active or _w_active))
        if _vector_title and (kwargs.get('title') or kwargs.get('auto_title')):
            _at116 = None
            if not kwargs.get('title'):
                try:
                    from .plots._auto_title import (
                        parse_auto_title_parts, build_auto_title, apply_auto_title,
                        resolve_auto_title)
                    _at116 = resolve_auto_title(kwargs.get('auto_title'))
                except ImportError:
                    _at116 = None
            if kwargs.get('title') or _at116:
                # remove the appended per-branch titles and selection
                # subtitles (the selection appeared once per branch)
                ax.set_title('')
                for _t116 in list(ax.texts):
                    if getattr(_t116, '_is_auto_subtitle', False):
                        _t116.remove()
            if kwargs.get('title'):
                ax.set_title(kwargs['title'])
            elif _at116:
                _ys116 = '[' + ','.join(dict.fromkeys(map(str, y_list))) + ']'
                _xs116 = [str(x) for x in dict.fromkeys(x_list or []) if x is not None]
                if _vector_hist or not _xs116:
                    _main116 = (_ys116, None)
                else:
                    _main116 = (_xs116[0] if len(_xs116) == 1
                                else '[' + ','.join(_xs116) + ']', _ys116)
                apply_auto_title(ax, build_auto_title(
                    _main116[0], _main116[1],
                    selection=kwargs.get('selection'),
                    weights=kwargs.get('weights'),
                    parts=parse_auto_title_parts(_at116)))

        # Phase 13.16.DF FIX1: auto_title failsafe for no-group_by case.
        # If auto_title was requested and the axes still have no title after
        # the loop (can happen if apply_auto_title from the plot module didn't
        # persist across same=True iterations), build a minimal title here.
        if (ax is not None and kwargs.get('auto_title')
                and not kwargs.get('title') and not ax.get_title()):
            # Build a simple title from y expressions + x
            unique_ys = list(dict.fromkeys(y_list))
            # Common-prefix y name like "y*" if common prefix ≥ 2 chars, else list
            import os.path as _ospath
            prefix = _ospath.commonprefix(unique_ys) if len(unique_ys) > 1 else unique_ys[0]
            if len(unique_ys) > 1 and len(prefix) >= 2:
                y_label = f"{prefix}*"
            elif len(unique_ys) == 1:
                y_label = unique_ys[0]
            else:
                y_label = "[" + ",".join(unique_ys) + "]"
            x_label = x_list[0] if x_list and x_list[0] is not None else None
            if x_label:
                ax.set_title(f"{y_label} vs {x_label}")
            else:
                ax.set_title(y_label)
        
        # P1-8: deterministic y-axis label for vector (existing behavior).
        # PHASE_13_112_DF O-5/13.108: a ylabel= the user gave wins.
        # PHASE_13_116_DF D116-01: for a histogram the expression list is the
        # X title (the Y title stays Count/Probability/Density, as drawn by
        # draw_hist); one AliasDataFrame axis title shared by every
        # expression is used instead of the list.
        if _vector_hist and ax is not None:
            if kwargs.get('xlabel') is None:
                _md116 = [self._get_label(str(y)) for y in y_list]
                if _md116 and _md116[0] is not None and len(set(_md116)) == 1:
                    ax.set_xlabel(_MetadataLabel(_md116[0]))
                else:
                    _list116 = self._vector_list_label(y_list,
                                                       prefix_rule=False)
                    if _list116 is not None:
                        ax.set_xlabel(_list116)
        elif ax is not None and kwargs.get('ylabel') is None:
            self._set_vector_ylabel(ax, y_list, x_list)
        
        # Phase 13.16.DF FIX1 (B5): single tight_layout call at end.
        # Phase 13.16.DF FIX1 (B5): single tight_layout call at end.
        # Suppressed when called from draw_batch (constrained_layout=True).
        if fig is not None and not kwargs.get('_suppress_layout', False):
            try:
                import matplotlib.pyplot as _plt
                _plt.tight_layout()
            except Exception:
                pass  # tight_layout warnings are non-fatal
        
        return fig, ax, stats_list
    
    # =========================================================================
    # Phase 13.16.DF FIX1 helpers (B2, B3+B4)
    # =========================================================================
    
    def _add_vector_main_legend_dedup(self, ax):
        """
        Phase 13.16.DF FIX1 (B2): Build deduplicated main group legend.
        
        After the vector loop, the axes hold N×N_groups labeled artists (one
        labeled artist per group, per vector iteration). This collapses them
        to N_groups by keeping only the first occurrence of each label.
        
        Called only when group_by is set; ignored otherwise (the secondary
        Variable legend is still added by _add_vector_legend below).
        """
        handles, labels = ax.get_legend_handles_labels()
        # Deduplicate while preserving order
        seen = set()
        unique = [(h, l) for h, l in zip(handles, labels)
                  if not (l in seen or seen.add(l))]
        if unique:
            uh, ul = zip(*unique)
            ax.legend(uh, ul, loc=get_style_value("legend.loc", "best"))
    
    def _set_vector_title_with_groupby(self, ax, y_list, x_list,
                                       explicit_title=None,
                                       auto_title=False,
                                       group_by=None,
                                       selection=None,
                                       weights=None):
        """
        Phase 13.16.DF FIX1 (B3+B4): Build a single title for the vector plot.
        
        Resolution order:
          1. explicit_title (user passed title='...')                 → use as-is
          2. auto_title truthy + axes already has title from suppress → leave it
          3. auto_title truthy                                        → build via build_auto_title
          4. otherwise                                                → no title
        
        The reason (3) re-builds rather than letting plot modules build it
        per-iteration is that per-iteration titles use a single y-name; the
        vector title should reflect the common prefix (handled by callers
        of build_auto_title via parts/group_by).
        """
        if explicit_title:
            ax.set_title(explicit_title)
            return
        if not auto_title:
            return
        # Use common-prefix y_name for vector
        # The auto_title helpers live in plots._auto_title (sibling to drawer.py).
        try:
            from .plots._auto_title import (
                parse_auto_title_parts, build_auto_title, apply_auto_title,
            )
        except ImportError:
            return  # auto_title module not available; leave title blank
        # Pick representative names
        x_name = x_list[0] if x_list and x_list[0] is not None else None
        # Common-prefix y name (mirror _set_vector_ylabel)
        common = self._common_prefix(y_list) if y_list else None
        y_name = common if common else (y_list[0] if y_list else None)
        try:
            parts = parse_auto_title_parts(auto_title)
            td = build_auto_title(
                x_name, y_name, group_by=group_by,
                selection=selection, weights=weights, parts=parts,
            )
            apply_auto_title(ax, td)
        except Exception:
            # Title building failed (e.g. unusual signature); silent fallback
            pass
    
    @staticmethod
    def _common_prefix(strings):
        """Return longest common prefix of a list of strings (or None if empty)."""
        if not strings:
            return None
        shortest = min(strings, key=len)
        for i, ch in enumerate(shortest):
            if any(s[i] != ch for s in strings):
                return shortest[:i] if i > 0 else None
        return shortest
    
    def _add_vector_legend(self, ax, y_list, x_list, vector_style):
        """
        Add a secondary legend identifying vector channel meaning.
        
        When group_by is set, the main legend shows groups (colors).
        This adds a small secondary legend showing which linestyle/marker
        corresponds to which y expression. P1-6.
        """
        from matplotlib.lines import Line2D
        
        unique_pairs = []
        seen = set()
        for y, x in zip(y_list, x_list):
            key = (y, x)
            if key not in seen:
                seen.add(key)
                unique_pairs.append(key)
        
        proxies = []
        labels = []
        for i, (y, x) in enumerate(unique_pairs):
            label = f"{y} vs {x}" if x is not None else str(y)
            if vector_style == 'linestyle':
                # Phase 13.26.DF Phase B: read cycle from style
                _ls_cycle = get_style_value(
                    "channels.cycles.linestyle",
                    list(self._LINESTYLE_CYCLE),
                )
                ls = _ls_cycle[i % len(_ls_cycle)]
                proxies.append(Line2D([0], [0], color='black', linestyle=ls))
            elif vector_style == 'marker':
                _mk_cycle = get_style_value(
                    "channels.cycles.marker",
                    list(self._MARKER_CYCLE),
                )
                mk = _mk_cycle[i % len(_mk_cycle)]
                proxies.append(Line2D([0], [0], color='black', marker=mk,
                                     linestyle='', markerfacecolor='black'))
            else:
                continue
            labels.append(label)
        
        if not proxies:
            return
        
        # Preserve existing group-legend by re-adding it as a secondary artist
        first_legend = ax.get_legend()
        second_legend = ax.legend(proxies, labels, loc='lower right',
                                  title='Variable', fontsize='small',
                                  framealpha=0.8)
        if first_legend is not None:
            ax.add_artist(first_legend)
    
    def _set_vector_ylabel(self, ax, y_list, x_list):
        """
        Deterministic y-axis label for vector plots. P1-8.
        
        Rule:
          1. Dedupe y expressions (preserve order)
          2. If all share a common prefix of length >= 2: use "{prefix}*"
          3. Otherwise: bracket-list notation, truncated if >40 chars
        """
        text = self._vector_list_label(y_list)
        if text is not None:
            ax.set_ylabel(text)

    @staticmethod
    def _vector_list_label(y_list, prefix_rule=True):
        """The axis title of several expressions (P1-8 rule, shared by the
        profile Y title and, PHASE_13_116_DF, the histogram X title); None
        for a single expression.  PHASE_13_116_DF S2: the histogram X title
        passes prefix_rule=False and always lists the expressions (decision
        3); the "<prefix>*" form gave "log(*" for log(...) expressions."""
        import os.path
        unique_ys = list(dict.fromkeys(y_list))  # preserve order, dedupe
        if len(unique_ys) <= 1:
            return None  # nothing to override

        prefix = os.path.commonprefix(unique_ys)
        if prefix_rule and len(prefix) >= 2:
            return f"{prefix}*"
        joined = ", ".join(unique_ys)
        if len(joined) > 40:
            # PHASE_13_112_DF F-2: "(+n more)" only when names are
            # really left out; up to three names are all shown, one
            # per line.
            if len(unique_ys) > 3:
                joined = (", ".join(unique_ys[:3])
                          + f", ... (+{len(unique_ys) - 3} more)")
            else:
                joined = ",\n".join(unique_ys)
        return f"[{joined}]"
    
    def _handle_same_post(self, ax, same, auto_title, selection, y_name,
                          x_name=None, group_by=None, weights=None):
        """
        Post-draw handling for same=True: title append and legend.
        
        Called after the underlying draw_* function returns.
        
        Parameters
        ----------
        ax : Axes
            The axes that was drawn on.
        same : bool
            Whether same=True was used.
        auto_title : bool or str
            Auto-title setting from caller.
        selection : str or None
            Selection string for auto-title.
        y_name, x_name : str
            Expression names for auto-title.
        group_by : str or None
            Group-by column name.
        weights : str or None
            Weights column name.
        """
        from .plots._auto_title import (
            build_auto_title, append_auto_title, apply_auto_title,
            parse_auto_title_parts, resolve_auto_title
        )
        
        # Store axes for next same=True call
        self._last_ax = ax
        
        if not same:
            # Store expression for retroactive labeling when same=True arrives
            self._last_plot_expr = (y_name, x_name)
            # PHASE_13_111_DF CR-6: keep the artists this call drew, so the
            # later name lands on this curve, never on another curve's artist.
            _pre = getattr(self, '_pre_call_artist_ids', set()) or set()
            self._last_plot_artists = [
                a for a in self._ordered_artists(ax) if id(a) not in _pre]
            # PHASE_13_112_DF F-1: publish the chain's identity on the axes.
            if ax is not None and self._last_plot_artists:
                setattr(ax, self._AXES_IDENTITY_ATTR, {
                    'first_expr': (y_name, x_name),
                    'first_artists': list(self._last_plot_artists),
                    'label_pending': True,
                    'source': self._identity_colour_source,
                    'next_index': self._color_cycle_index,
                })
            return

        # PHASE_13_112_DF F-1: a new drawer continuing the chain takes the
        # first call's name and artists from the axes record.
        _record = self._axes_identity(ax)
        if (self._last_plot_expr is None and _record is not None
                and _record.get('label_pending')):
            self._last_plot_expr = _record['first_expr']
            self._last_plot_artists = _record['first_artists']

        # Phase 13.13.DF fix: retroactively label first plot when first same=True arrives
        if self._last_plot_expr is not None:
            first_y, first_x = self._last_plot_expr
            first_label = self._auto_label(first_y, first_x)
            # Find unlabeled artists (matplotlib default labels start with '_' or are None)
            # Check lines (profiles), containers (bar charts), patches (histograms), collections (scatter)
            # PHASE_13_111_DF CR-6: search only the first call's own artists.
            _own = getattr(self, '_last_plot_artists', None)
            _candidates = (
                [a for a in self._ordered_artists(ax) if any(a is o for o in _own)]
                if _own else
                ax.lines + list(ax.containers) + list(ax.patches) + ax.collections)
            # PHASE_13_116_DF: a histogram curve is its patch; the invisible
            # data line of its error bars comes first in the artist order and
            # took the name, so the legend showed an error-bar line for the
            # first expression and boxes for the others.
            from matplotlib.patches import Patch as _Patch116
            if any(isinstance(a, _Patch116) for a in _candidates):
                _candidates = ([a for a in _candidates if isinstance(a, _Patch116)]
                               + [a for a in _candidates if not isinstance(a, _Patch116)])
            for artist in _candidates:
                label = artist.get_label()
                if label is None or (isinstance(label, str) and label.startswith('_')):
                    artist.set_label(first_label)
                    break  # Only label the first unlabeled artist
            self._last_plot_expr = None  # Only do this once
            if _record is not None:
                _record['label_pending'] = False
        
        # AD-18: Append to title when same=True + auto_title=True
        auto_title = resolve_auto_title(auto_title)
        if auto_title:
            parts = parse_auto_title_parts(auto_title)
            td = build_auto_title(
                x_name or y_name, y_name if x_name else None,
                group_by=group_by, selection=selection,
                weights=weights, parts=parts
            )
            if ax.get_title():
                append_auto_title(ax, td)
            else:
                apply_auto_title(ax, td)
        
        # Show legend when overlaying
        ax.legend(loc=get_style_value("legend.loc", "best"))
        # PHASE_13_111_DF D-1: one grey sample per shared quantile level.
        _neutralise_quantile_legend(ax)
    
    # =========================================================================
    # Phase 13.33.DF: Normalized differential profile dispatch (AD-80/81/82)
    # =========================================================================
    # Two-pass orchestrator — fundamentally different from _draw_vector's
    # iterate-and-render: we must complete BOTH curves before computing the
    # differential transform that drives the bottom panel.
    #
    # M1 scope: exactly 2 curves (validated at entry in profile()); no group_by
    # or facet_by composition (M2). Supports overlay+diff and diff_only layouts.

    def _build_normalize_axes(self, normalize_layout: str, figsize, ax=None):
        """Build or embed the normalize layout.

        PHASE_13_84_DF introduced this as the single layout owner shared by
        profile and histogram normalization. PHASE_13_89_DF extends only the
        plain-profile caller-axis contract:

        * ``ax is None`` preserves the historical standalone behavior.
        * ``diff_only`` renders into the exact supplied Axes.
        * ``overlay+diff`` replaces one empty subplot-backed placeholder slot
          with a nested 2x1 grid in the same caller-owned Figure.

        Histogram normalization keeps its public ``ax=`` refusal, so the
        optional target reaches this helper only from the plain profile owner.
        """
        from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
        from .style import get_style_value

        if ax is None:
            if normalize_layout == "overlay+diff":
                fig = plt.figure(figsize=figsize)
                gs = GridSpec(
                    2, 1,
                    height_ratios=get_style_value(
                        "normalize.panel.height_ratio", [3, 1]
                    ),
                    hspace=get_style_value("normalize.panel.hspace", 0.05),
                )
                ax_top = fig.add_subplot(gs[0])
                ax_diff = fig.add_subplot(gs[1], sharex=ax_top)
                plt.setp(ax_top.get_xticklabels(), visible=False)
            else:  # 'diff_only' (validated at entry)
                fig, ax_diff = plt.subplots(figsize=figsize)
                ax_top = None
            return fig, ax_top, ax_diff

        # Caller-owned embedding: capture/validate ownership before mutation.
        fig = getattr(ax, "figure", None)
        if fig is None or ax not in getattr(fig, "axes", ()):
            raise ValueError(
                "normalize ax= must be an Axes attached to its caller-owned Figure"
            )

        if normalize_layout == "diff_only":
            # A single Axes is sufficient; no subplot slot replacement is needed.
            return fig, None, ax

        # overlay+diff needs an embeddable, empty subplot slot.
        get_subplotspec = getattr(ax, "get_subplotspec", None)
        subplot_spec = get_subplotspec() if callable(get_subplotspec) else None
        if subplot_spec is None:
            raise ValueError(
                "normalize_layout='overlay+diff' cannot embed into ax=: "
                "the supplied Axes has no usable subplot slot; use diff_only "
                "or provide an empty subplot-backed Axes"
            )
        if ax.has_data() or len(ax.texts) or len(ax.containers):
            raise ValueError(
                "normalize_layout='overlay+diff' requires an empty replaceable "
                "subplot Axes when ax= is supplied"
            )

        height_ratios = get_style_value("normalize.panel.height_ratio", [3, 1])
        hspace = get_style_value("normalize.panel.hspace", 0.05)

        # All preflight above is complete. Only now replace the target slot.
        ax.remove()
        gs = GridSpecFromSubplotSpec(
            2, 1,
            subplot_spec=subplot_spec,
            height_ratios=height_ratios,
            hspace=hspace,
        )
        ax_top = fig.add_subplot(gs[0])
        ax_diff = fig.add_subplot(gs[1], sharex=ax_top)
        plt.setp(ax_top.get_xticklabels(), visible=False)
        return fig, ax_top, ax_diff

    # PHASE_13_84_DF: 1D histogram ratio normalization.
    #
    # Plain-language contract (ratified for this phase): a histogram request
    # with exactly two resolved branches (from weights_vector, selection_vector
    # or a two-element bracket expression) and normalize="ratio" draws the two
    # histograms in the upper panel and a lower panel with branch0 / branch1,
    # using the SAME arithmetic, undefined-bin convention and panel rendering
    # as the profile normalize path. Nothing is re-implemented: the histogram
    # owner supplies the per-bin values/errors it already computes
    # (plots.histogram._hist_bin_values_and_errors), the profile owner supplies
    # the transform (plots.profile._compute_normalize_transform) and the panel
    # (plots.profile._render_normalize_panel), and the layout comes from
    # _build_normalize_axes. Everything outside that domain refuses loudly and
    # names PHASE_13_82 as the phase that generalizes it.

    _HIST_NORMALIZE_MODES = ("ratio",)

    def _dispatch_hist_normalize_render(
        self,
        y_list,
        *,
        normalize,
        normalize_layout,
        selection,
        sample,
        selection_vector,
        weights_vector,
        selection_labels,
        weights_labels,
        vector_compose,
        weights,
        bins,
        range,
        norm,
        hist_norm,
        hist_errors,
        nan_policy,
        title,
        xlabel,
        ylabel,
        auto_title,
        save,
        color,
        linestyle_cycle,
        passthrough,
    ):
        from .plots.histogram import draw_hist
        from .plots.profile import (
            _compute_normalize_transform, _render_normalize_panel,
        )
        from .style import get_style_value

        # --- 1. Supported domain (loud refusal outside it) -------------------
        if not isinstance(normalize, str) or normalize not in self._HIST_NORMALIZE_MODES:
            raise NotImplementedError(
                f"hist normalize={normalize!r} is not supported in PHASE_13_84; "
                f"the supported histogram normalization modes are "
                f"{list(self._HIST_NORMALIZE_MODES)}. Other modes and callables "
                f"are generalized in PHASE_13_82."
            )
        if normalize_layout not in ("overlay+diff", "diff_only"):
            raise ValueError(
                f"normalize_layout must be 'overlay+diff' or 'diff_only', "
                f"got {normalize_layout!r}"
            )
        n_y = len(y_list)
        indices = self._compute_vector_iteration_indices(
            n_y, selection_vector, weights_vector, vector_compose
        )
        if len(indices) != 2:
            raise ValueError(
                f"hist normalize={normalize!r} requires exactly 2 resolved "
                f"histogram branches (signal, reference); got {len(indices)}. "
                f"Use two weights_vector entries, two selection_vector entries "
                f"or a two-element [a,b] expression with vector_compose='outer'."
            )

        # --- 2. Common frame ---------------------------------------------------
        df_full = self._apply_selection(self.df, selection)
        df_full = self._apply_sampling(df_full, sample)

        # --- 3. Resolve one shared histogram range before branch splitting -------
        # PHASE_13_88 Bug A: ratio branches must share exactly one bin domain.
        # Preserve an explicit numeric range unchanged.  Automatic/named ranges
        # are resolved once from the union of all participating expressions on
        # the common pre-branch frame, using the same canonical owner and style
        # policy as an ordinary 1-D histogram.
        shared_range = range
        if range is None or isinstance(range, str):
            from .plots._autorange import resolve_range_1d

            pooled_values = []
            participating_y_indices = []
            for y_idx, _, _ in indices:
                if y_idx not in participating_y_indices:
                    participating_y_indices.append(y_idx)

            for y_idx in participating_y_indices:
                x_expr = y_list[y_idx]
                if isinstance(x_expr, str) and x_expr in df_full.columns:
                    values = df_full[x_expr]
                else:
                    values = self._eval_column(x_expr, df=df_full)
                values = np.asarray(values)
                if passthrough.get("time_format") is not None:
                    from .plots._time_coords import to_date_coords
                    values = to_date_coords(values)
                else:
                    values = values.astype(float, copy=False)
                values = values[np.isfinite(values)]
                if values.size:
                    pooled_values.append(values)

            if pooled_values:
                pooled = np.concatenate(pooled_values)
                shared_range, _ = resolve_range_1d(
                    range,
                    pooled,
                    style_strategy=get_style_value("autorange.strategy", "hybrid"),
                    style_k_robust=get_style_value("autorange.k_robust", 4.0),
                    style_k_outlier=get_style_value("autorange.k_outlier", 1.5),
                    style_percentile=get_style_value(
                        "autorange.percentile", (1.0, 99.0)
                    ),
                )
            else:
                # Match draw_hist's established empty-input 1-D fallback.
                shared_range = (0.0, 1.0)

        # --- 4. Layout (shared with profile) -------------------------------------
        figsize = passthrough.pop('figsize', None) or get_style_value("figure.figsize", (8, 6))
        fig, ax_top, ax_diff = self._build_normalize_axes(normalize_layout, figsize)
        self._reset_color_cycle()

        # --- 5. Draw each branch with the histogram owner ------------------------
        # Each branch gets its own colour so the two upper histograms can be
        # told apart (the vector path gets this from the channel machinery;
        # here we call the histogram owner directly). Mirrors the grouped
        # path's BUG-014 rule: for histtype="step" the outline is the edge,
        # so the branch colour is also used as edgecolor unless the user
        # passed one explicitly. A user-supplied color= applies to both.
        _cycle_colors = plt.rcParams['axes.prop_cycle'].by_key().get(
            'color', ['C0', 'C1'])
        _user_edgecolor = passthrough.get('edgecolor')
        _histtype = passthrough.get('histtype') or get_style_value("hist.histtype", "bar")
        per_branch_stats = []
        branch_data = []
        _branch_quantiles = {}   # PHASE_13_107_DF: markers per input branch
        for branch_idx, (y_idx, sel_idx, w_idx) in enumerate(indices):
            branch_color = (color if color is not None
                            else _cycle_colors[branch_idx % len(_cycle_colors)])
            branch_kwargs = dict(passthrough)
            if _histtype == "step" and _user_edgecolor is None:
                branch_kwargs['edgecolor'] = branch_color
            x_expr = y_list[y_idx]
            branch_sel = None
            if sel_idx is not None and selection_vector is not None:
                branch_sel = selection_vector[sel_idx]
            branch_weights = weights
            if w_idx is not None and weights_vector is not None:
                branch_weights = weights_vector[w_idx]
            branch_df = df_full
            if branch_sel is not None:
                branch_df = self._apply_selection(branch_df, branch_sel)
            role = "signal" if branch_idx == 0 else "reference"
            # Label: user label if given, else the branch expression, else role.
            branch_label = None
            if sel_idx is not None and selection_labels is not None:
                branch_label = selection_labels[sel_idx]
            elif w_idx is not None and weights_labels is not None:
                branch_label = weights_labels[w_idx]
            if branch_label is None:
                if branch_sel is not None:
                    branch_label = branch_sel
                elif w_idx is not None and weights_vector is not None:
                    branch_label = f"w={weights_vector[w_idx]}"
                else:
                    branch_label = f"{x_expr} ({role})"
            target_ax = ax_top
            _local_fig = None
            if target_ax is None:  # diff_only: histogram drawn off-screen
                _local_fig, target_ax = plt.subplots()
            # PHASE_13_88_DF real-use follow-up: the histogram normalize
            # owner must preserve the ordinary vector-expression contract.
            # draw_hist's string path expects a materialized column, so resolve
            # a computed branch expression on this exact active branch frame
            # before delegating to the existing low-level histogram owner.
            branch_x_expr = x_expr
            if isinstance(branch_x_expr, str) and branch_x_expr not in branch_df.columns:
                branch_df = branch_df.copy()
                branch_df[branch_x_expr] = self._eval_column(
                    branch_x_expr, df=branch_df
                )

            _, _, sd = draw_hist(
                branch_df, branch_x_expr,
                ax=target_ax,
                bins=bins, range=shared_range, norm=norm,
                weights=branch_weights,
                hist_errors=hist_errors,
                hist_norm=hist_norm,
                nan_policy=nan_policy,
                label=branch_label,
                color=branch_color,
                linestyle_cycle=linestyle_cycle,
                title=None, xlabel=None, ylabel=None,
                _suppress_legend=True,
                _suppress_title=True,
                _suppress_layout=True,
                _return_bin_data=True,
                **branch_kwargs
            )
            if 'hist_quantiles' in sd:
                # PHASE_13_107_DF (decision D-7): the two input
                # distributions carry markers in the overlay panel; the
                # ratio/difference panel is not a distribution and has none.
                if _local_fig is not None:   # diff_only: nothing is shown
                    sd['hist_quantiles']['marker_visible'] = [
                        False] * len(sd['hist_quantiles']['levels'])
                _branch_quantiles[branch_label] = sd['hist_quantiles']
            if _local_fig is not None:
                plt.close(_local_fig)
            hd = sd.get('hist_data')
            if hd is None:
                raise RuntimeError(
                    "_dispatch_hist_normalize_render: hist_data missing despite "
                    "_return_bin_data=True — implementation bug in draw_hist?"
                )
            branch_data.append(hd)
            # Map the histogram's (value, error) onto the profile transform's
            # (central, sigma, counts): with counts=1 the transform's per-bin
            # variance sigma**2/counts equals error**2, so the ratio and its
            # propagated error are exactly the profile convention:
            #   r = v0/v1,  err(r) = |r| * sqrt(e0^2/v0^2 + e1^2/v1^2)
            per_branch_stats.append({
                'bin_centers': hd['x_center'].to_numpy(),
                'central':     hd['value'].to_numpy(),
                'sigma':       hd['error'].to_numpy(),
                'counts':      np.ones(len(hd), dtype=float),
            })

        # Both branches must be on identical bins (same bins/range → always
        # true for the histogram owner; asserted so the ratio can never be
        # taken between misaligned edges).
        e0 = branch_data[0][['x_low', 'x_high']].to_numpy()
        e1 = branch_data[1][['x_low', 'x_high']].to_numpy()
        if e0.shape != e1.shape or not np.allclose(e0, e1):
            raise RuntimeError(
                "_dispatch_hist_normalize_render: the two histogram branches "
                "were binned on different edges; ratio is undefined."
            )

        # --- 6. Transform and lower panel (profile owners) -----------------------
        values, errors, mask_undef = _compute_normalize_transform(
            per_branch_stats[0], per_branch_stats[1],
            mode=normalize, central='mean',
            stats_list=per_branch_stats,
        )
        _render_normalize_panel(
            ax_diff,
            bin_centers=per_branch_stats[0]['bin_centers'],
            values=values, errors=errors,
            mode=normalize,
            label=None,
        )
        ax_diff.set_ylabel({'ratio': 'signal / reference'}.get(normalize, 'normalize'))
        if xlabel is not None:
            ax_diff.set_xlabel(xlabel)
        elif isinstance(y_list[0], str):
            ax_diff.set_xlabel(y_list[0])
        if ax_top is not None:
            # PHASE_13_107_DF: name the normalization the panel draws.
            _top_norm = hist_norm or norm
            ax_top.set_ylabel(ylabel if ylabel is not None else
                              {'density': 'Density',
                               'probability': 'Probability'}.get(_top_norm, 'Count'))
            if ax_top.get_legend_handles_labels()[1]:
                ax_top.legend(loc='best', fontsize=get_style_value('legend.fontsize', 10))
        _title_ax = ax_top if ax_top is not None else ax_diff
        if title is not None:
            _title_ax.set_title(title)
        elif auto_title:
            # Same auto-title as a plain histogram of the same variable and
            # selection (the histogram owner's own helpers), so a normalized
            # histogram is titled exactly like an unnormalized one.
            from .plots._auto_title import (
                build_auto_title, apply_auto_title, parse_auto_title_parts,
                resolve_auto_title,
            )
            _at = resolve_auto_title(auto_title)
            if _at:
                parts = parse_auto_title_parts(_at)
                td = build_auto_title(str(y_list[0]), y=None, group_by=None,
                                      selection=selection, parts=parts)
                apply_auto_title(_title_ax, td)

        # --- 7. Payload: same schema as the profile normalize path ----------------
        stats_dict: Dict[str, Any] = {
            'normalize_mode': normalize,
            'normalize_layout': normalize_layout,
            'n_masked_bins': int(mask_undef.sum()),
            'n_total_bins': int(len(values)),
            'ax_diff': ax_diff,
            'normalize_data': pd.DataFrame({
                'x_center':     per_branch_stats[0]['bin_centers'],
                'value':        values,
                'error':        errors if errors is not None else np.full_like(values, np.nan),
                'mask_undefined': mask_undef.astype(bool),
                'signal_central':    per_branch_stats[0]['central'],
                'signal_sigma':      per_branch_stats[0]['sigma'],
                'signal_count':      per_branch_stats[0]['counts'],
                'reference_central': per_branch_stats[1]['central'],
                'reference_sigma':   per_branch_stats[1]['sigma'],
                'reference_count':   per_branch_stats[1]['counts'],
            }),
            # Histogram-specific additions (edges and sufficient accumulators
            # per branch) — the same per-bin table the histogram owner drew.
            'hist_branch_data': branch_data,
        }
        if _branch_quantiles:
            stats_dict['hist_quantiles'] = _branch_quantiles
        if save:
            fig.savefig(save)
        return fig, (ax_top if ax_top is not None else ax_diff), stats_dict

    def _resolve_profile_normalize_shared_range(self, df, x_list, x_range):
        """Resolve one canonical x range for all normalized-profile curves.

        PHASE_13_88_DF Bug B/F7: the normalize dispatchers must not derive
        branch-local raw min/max ranges.  Automatic and named strategies use
        the same ``resolve_range_1d`` owner and style defaults as ordinary
        profiles, evaluated on the common pre-branch frame.  Explicit numeric
        ranges are preserved exactly.
        """
        if x_range is not None and not isinstance(x_range, str):
            return x_range

        from .plots._autorange import resolve_range_1d
        from .style import get_style_value

        exprs = x_list if isinstance(x_list, (list, tuple)) else [x_list]
        # Preserve order while avoiding duplicate evaluation of the shared x
        # expression emitted by the bracket-vector grammar.
        exprs = list(dict.fromkeys(exprs))
        pooled_parts = []
        for expr in exprs:
            values = (df[expr] if expr in df.columns
                      else self._eval_column(expr, df=df))
            arr = pd.Series(values).to_numpy()
            arr = arr[np.isfinite(arr)]
            if arr.size:
                pooled_parts.append(np.asarray(arr, dtype=float))

        if not pooled_parts:
            return (0.0, 1.0)

        pooled = np.concatenate(pooled_parts)
        resolved, _ = resolve_range_1d(
            x_range, pooled,
            style_strategy=get_style_value("autorange.strategy", "hybrid"),
            style_k_robust=get_style_value("autorange.k_robust", 4.0),
            style_k_outlier=get_style_value("autorange.k_outlier", 1.5),
            style_percentile=get_style_value("autorange.percentile", (1.0, 99.0)),
        )
        return resolved

    def _materialize_profile_normalize_expressions(self, curve_df, x_expr, y_expr):
        """Materialize computed positional expressions on one active curve frame.

        Reuses ``_eval_column`` and gives the existing low-level profile owner
        real DataFrame columns without introducing a second expression parser.
        The input frame is never mutated in place.
        """
        resolved_df = curve_df
        x_name = x_expr.strip() if isinstance(x_expr, str) else x_expr
        y_name = y_expr.strip() if isinstance(y_expr, str) else y_expr

        for expr in (x_name, y_name):
            if isinstance(expr, str) and expr not in resolved_df.columns:
                values = self._eval_column(expr, df=resolved_df)
                resolved_df = resolved_df.assign(**{expr: values})

        return resolved_df, x_name, y_name

    def _dispatch_normalize_render(
        self,
        y_list,
        x_list,
        *,
        normalize,
        normalize_layout,
        # Per-curve composition inputs (already validated to yield exactly 2)
        selection,
        sample,
        selection_vector,
        weights_vector,
        vector_compose,
        # Profile-specific inputs (forwarded to draw_profile per curve)
        bins,
        x_range,
        error,
        central,
        title,
        xlabel,
        ylabel,
        weights,
        nan_policy,
        ax=None,
        # Pass-through bag for less-common kwargs
        **passthrough,
    ):
        """Phase 13.33.DF — two-pass orchestrator for normalize-mode profile().

        Renders signal and reference profiles on the top panel, computes the
        differential transform per v1.1 §3.3, then renders the bottom panel.

        Returns ``(fig, ax_top, stats_dict)``. ``stats_dict['ax_diff']`` is the
        bottom panel Axes (or None for ``normalize_layout='diff_only'`` where
        the diff IS the only panel and the user reads it as the returned
        ``ax_top``-equivalent slot — see AD-81 stats contract).
        """
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from .plots.profile import (
            draw_profile, _compute_normalize_transform, _render_normalize_panel,
            _compute_per_bin_mad_sigma, NORMALIZE_MODES,
        )
        from .style import get_style_value

        # --- 1. Resolve the 2-curve iteration plan -------------------------------
        n_y = len(y_list)
        indices = self._compute_vector_iteration_indices(
            n_y, selection_vector, weights_vector, vector_compose
        )
        if len(indices) < 2:  # PHASE 13.63 §8.2: was !=2; N>=2 for f(S)
            # Defensive — entry validation should have caught this.
            raise ValueError(
                f"normalize= requires at least 2 curves; got {len(indices)}. "
                f"(This is a logic bug — entry validation should have raised first.)"
            )

        # --- 2. Apply the outer selection + sampling (same as scalar path) ------
        df_full = self._apply_selection(self.df, selection)
        df_full = self._apply_sampling(df_full, sample)

        # --- 3. Determine one canonical common x_range --------------------------
        # PHASE_13_88_DF F7: ordinary profiles and normalized profiles must use
        # the same autorange policy. Resolve before per-curve filtering so every
        # signal/reference branch uses identical bin edges.
        x_range = self._resolve_profile_normalize_shared_range(
            df_full, x_list, x_range
        )

        # --- 4. Build figure with gridspec layout -------------------------------
        figsize = passthrough.pop('figsize', None) or get_style_value("figure.figsize", (8, 6))
        # PHASE_13_84_DF: the layout block moved verbatim into
        # _build_normalize_axes so the histogram normalization dispatcher
        # shares one layout owner. Behaviour here is unchanged.
        _embedded_in_caller = ax is not None
        fig, ax_top, ax_diff = self._build_normalize_axes(
            normalize_layout, figsize, ax=ax
        )

        # --- 5. Loop the 2 curves: render top panel + capture per-bin stats ----
        # Reset color cycle so signal and reference get curve-cycle colors 0/1.
        self._reset_color_cycle()
        per_curve_stats = []

        for curve_idx, (y_idx, sel_idx, w_idx) in enumerate(indices):
            y_expr = y_list[y_idx]
            x_expr = x_list[y_idx]

            # Resolve per-curve selection (compose outer selection ∧ vector entry).
            curve_sel = None
            if sel_idx is not None and selection_vector is not None:
                curve_sel = selection_vector[sel_idx]

            # Resolve per-curve weights expression.
            curve_weights = weights
            if w_idx is not None and weights_vector is not None:
                curve_weights = weights_vector[w_idx]

            # Filter for this curve.
            curve_df = df_full
            if curve_sel is not None:
                curve_df = self._apply_selection(curve_df, curve_sel)

            # Materialize computed x/y expressions on this exact active frame
            # before entering the low-level profile owner.
            curve_df, x_expr, y_expr = self._materialize_profile_normalize_expressions(
                curve_df, x_expr, y_expr
            )

            # Per-curve label: AD-80 — signal first, reference second.
            role = "signal" if curve_idx == 0 else "reference"
            curve_label = curve_sel if curve_sel is not None else f"{y_expr} ({role})"

            # Render on top panel (skipped for diff_only layout).
            target_ax = ax_top  # may be None
            f_local, ax_returned, sd = draw_profile(
                curve_df, x_expr, y_expr,
                ax=target_ax,
                bins=bins, x_range=x_range, error=error,
                title=None,  # title applied to fig at end
                xlabel=xlabel, ylabel=ylabel,
                label=curve_label,
                return_data=True,  # M1 §10.2 directive #5: force capture
                central=central,
                weights=curve_weights,
                nan_policy=nan_policy,
                _suppress_legend=True,  # legend drawn once at fig level
                _suppress_title=True,
                _suppress_layout=True,
            )

            # If target_ax was None (diff_only), close the figure draw_profile
            # opened so it doesn't leak. Per-bin stats are still in sd.
            if target_ax is None and f_local is not None:
                plt.close(f_local)

            # Extract per-bin arrays from profile_data DataFrame.
            df_bin = sd.get('profile_data')
            if df_bin is None:
                raise RuntimeError(
                    "_dispatch_normalize_render: profile_data missing despite "
                    "return_data=True — implementation bug in draw_profile?"
                )

            # For central='median', y_mean column carries the medians (existing
            # profile.py contract); std/sem are mean-based and would be wrong
            # for the normalize error formula. Compute MAD-sigma separately.
            if central == 'median':
                # Need raw arrays to compute MAD per bin. Pull from curve_df.
                x_raw = (curve_df[x_expr].to_numpy()
                         if x_expr in curve_df.columns
                         else self._eval_column(x_expr, df=curve_df).to_numpy())
                y_raw = (curve_df[y_expr].to_numpy()
                         if y_expr in curve_df.columns
                         else self._eval_column(y_expr, df=curve_df).to_numpy())
                # Drop NaN/inf jointly (mirrors draw_profile's sanitize step).
                finite_mask = np.isfinite(x_raw) & np.isfinite(y_raw)
                x_raw = x_raw[finite_mask]
                y_raw = y_raw[finite_mask]
                mad_sig = _compute_per_bin_mad_sigma(
                    x_raw, y_raw, bins=len(df_bin), x_range=x_range
                )
                sigma_arr = mad_sig
            else:
                sigma_arr = df_bin['y_std'].to_numpy()

            per_curve_stats.append({
                'bin_centers': df_bin['x_center'].to_numpy(),
                'central':     df_bin['y_mean'].to_numpy(),
                'sigma':       sigma_arr,
                'counts':      df_bin['count'].to_numpy(),
            })

        # --- 6. Compute the normalize transform --------------------------------
        values, errors, mask_undef = _compute_normalize_transform(
            per_curve_stats[0], per_curve_stats[1],
            mode=normalize, central=(central or 'mean'),
            stats_list=per_curve_stats,  # PHASE 13.63 §8.1: full list to f(S)
        )

        # --- 7. Render bottom panel --------------------------------------------
        _render_normalize_panel(
            ax_diff,
            bin_centers=per_curve_stats[0]['bin_centers'],
            values=values, errors=errors,
            mode=normalize,
            label=None,
        )

        # Bottom panel labelling: y-axis name derived from mode.
        diff_ylabel_map = {
            'delta':     'Δ (signal − reference)',
            'ratio':     'signal / reference',
            'log_ratio': 'ln(signal / reference)',
            'pull':      '(s − r) / σ',
        }
        ax_diff.set_ylabel(
            diff_ylabel_map.get(normalize, 'normalize')
            if isinstance(normalize, str) else 'normalize(s, r)'
        )
        # The x-axis label goes on the bottom panel (it's the visible row).
        if xlabel is not None:
            ax_diff.set_xlabel(xlabel)

        # --- 8. Figure-level adornments -----------------------------------------
        # Top panel: legend (signal vs reference), ylabel.
        if ax_top is not None:
            if ylabel is not None:
                ax_top.set_ylabel(ylabel)
            # Show legend on top panel only.
            if ax_top.get_legend_handles_labels()[1]:
                ax_top.legend(loc='best', fontsize=get_style_value('legend.fontsize', 10))
        if title is not None:
            (ax_top if ax_top is not None else ax_diff).set_title(title)

        # Phase 13.34.DF FIX1 BUG-010: figure-level suptitle when auto_title=True
        # for normalize= single-curve path. Same bug class as Phase 13.32 FIX1
        # BUG-002 (faceted path); different dispatcher.
        # Pattern copied from BUG-002 fix in _dispatch_faceted_render
        # (drawer.py:2736-2774). Verifications applied:
        #   - dispatcher local vars: y_list/x_list (not y_expr/x_expr),
        #     passthrough (not plot_kwargs), selection is explicit arg.
        #   - group_by=None (single-curve normalize has no group_by param).
        #   - top=0.92 (matches BUG-002, not 0.88 from initial bug report).
        #   - _auto_title.py:97 return dict keys: 'main'/'sub' (no 'title').
        _auto_title_val = passthrough.get('auto_title', False)
        if _auto_title_val and not title:
            try:
                from .plots._auto_title import (
                    parse_auto_title_parts, build_auto_title, resolve_auto_title,
                    fit_auto_title_to_figure, apply_auto_title,
                )
                _at = resolve_auto_title(_auto_title_val)
                if _at:
                    parts = parse_auto_title_parts(_at)
                    _y_str = (y_list if isinstance(y_list, str)
                              else (str(y_list[0]) if y_list else ''))
                    _x_str = (x_list if isinstance(x_list, str)
                              else (str(x_list[0]) if x_list else ''))
                    td = build_auto_title(
                        _x_str, _y_str,
                        group_by=None,
                        selection=selection,
                        weights=None,
                        parts=parts,
                    )
                    _title_fontsize = get_style_value("axes.titlesize", 14)
                    td = fit_auto_title_to_figure(
                        fig, td, sub_fontsize=_title_fontsize
                    )
                    if _embedded_in_caller:
                        # Caller owns the Figure; title only the local plot slot.
                        apply_auto_title(
                            ax_top if ax_top is not None else ax_diff, td
                        )
                    else:
                        _main = td.get('main', '')
                        _sub = td.get('sub')
                        fig.suptitle(
                            f"{_main}\n{_sub}" if _sub else _main,
                            fontsize=_title_fontsize,
                        )
                        plt.subplots_adjust(
                            top=_suptitle_top_for_title(_get_suptitle(fig) or None)
                        )
            except Exception:
                _y_str = (y_list if isinstance(y_list, str)
                          else f"[{','.join(map(str, y_list))}]")
                _x_str = (x_list if isinstance(x_list, str)
                          else str(x_list[0] if x_list else ''))
                if _embedded_in_caller:
                    (ax_top if ax_top is not None else ax_diff).set_title(
                        f"{_y_str} vs {_x_str}"
                    )
                else:
                    fig.suptitle(
                        f"{_y_str} vs {_x_str}",
                        fontsize=get_style_value("axes.titlesize", 14),
                    )
                    plt.subplots_adjust(
                        top=_suptitle_top_for_title(_get_suptitle(fig) or None)
                    )

        # --- 9. Build stats dict (M1 scope per v1.1 §7) ------------------------
        # Drop profile_data from user-facing stats — internal-only.
        # Provide normalize-specific keys per the AD-81 stats contract.
        stats_dict: Dict[str, Any] = {
            'normalize_mode': normalize if isinstance(normalize, str) else 'callable',
            'normalize_layout': normalize_layout,
            'n_masked_bins': int(mask_undef.sum()),
            'n_total_bins': int(len(values)),
            'ax_diff': ax_diff,
            # Per-bin differential data as DataFrame (parallel to profile_data).
            'normalize_data': pd.DataFrame({
                'x_center':     per_curve_stats[0]['bin_centers'],
                'value':        values,
                'error':        errors if errors is not None else np.full_like(values, np.nan),
                'mask_undefined': mask_undef.astype(bool),
                'signal_central':    per_curve_stats[0]['central'],
                'signal_sigma':      per_curve_stats[0]['sigma'],
                'signal_count':      per_curve_stats[0]['counts'],
                'reference_central': per_curve_stats[1]['central'],
                'reference_sigma':   per_curve_stats[1]['sigma'],
                'reference_count':   per_curve_stats[1]['counts'],
            }),
        }

        # M1 closing — return signal panel as the "top" ax (for diff_only this
        # is ax_diff itself, matching the AD-81 contract that the returned
        # ax is the panel the user reads as primary).
        return fig, (ax_top if ax_top is not None else ax_diff), stats_dict

    # =========================================================================
    # Phase 13.33.DF M2: group_by composition (AD-81)
    # =========================================================================
    # Per-group differential — each group gets its own 2-curve render and its
    # own differential curve. All groups share one ax_top + one ax_diff, with
    # colors distinguishing groups and linestyles distinguishing signal/ref
    # within group.
    #
    # M2 design choice: separate method instead of refactoring the M1 path.
    # The two paths share ~40 lines of inner curve-loop logic — this is
    # accepted duplication for M2 in exchange for not perturbing the
    # panel-approved M1 implementation. A unifying refactor is a candidate
    # for a later structural fix-up phase (flagged in CRR §11).

    def _dispatch_normalize_grouped_render(
        self,
        y_list,
        x_list,
        *,
        normalize,
        normalize_layout,
        group_by,
        selection,
        sample,
        selection_vector,
        weights_vector,
        vector_compose,
        bins,
        x_range,
        error,
        central,
        title,
        xlabel,
        ylabel,
        weights,
        nan_policy,
        **passthrough,
    ):
        """Phase 13.33.DF M2 — group_by + normalize composition."""
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from .plots.profile import (
            draw_profile, _compute_normalize_transform,
            _render_normalize_panel, _compute_per_bin_mad_sigma,
        )
        from .style import get_style_value

        # --- 1. Resolve 2-curve plan (same as M1) ------------------------------
        n_y = len(y_list)
        indices = self._compute_vector_iteration_indices(
            n_y, selection_vector, weights_vector, vector_compose
        )
        if len(indices) < 2:  # PHASE 13.63 §8.2: was !=2; N>=2 for f(S)
            raise ValueError(
                f"normalize= requires at least 2 curves; got {len(indices)}."
            )

        # --- 2. Outer selection + sampling -------------------------------------
        df_outer = self._apply_selection(self.df, selection)
        df_outer = self._apply_sampling(df_outer, sample)

        # --- 3. Resolve one canonical x_range across groups + curves -----------
        x_range = self._resolve_profile_normalize_shared_range(
            df_outer, x_list, x_range
        )

        # --- 4. Determine groups (preserved order) -----------------------------
        if group_by not in df_outer.columns:
            raise ValueError(
                f"group_by={group_by!r} not in DataFrame columns "
                f"(got {list(df_outer.columns)[:10]}...)"
            )
        # P2 perf fix (Sonnet53_R2): pd.unique() is O(N) in C and preserves
        # first-appearance order — semantically equivalent to the previous
        # Python-level seen-list loop, ~100x faster on ITS-scale DataFrames
        # (4M rows × K groups → 12M Python comparisons -> single C pass).
        group_values = list(pd.unique(df_outer[group_by]))
        if len(group_values) == 0:
            raise ValueError(
                f"group_by={group_by!r}: no groups found in DataFrame"
            )

        # --- 5. Build figure ---------------------------------------------------
        figsize = passthrough.pop('figsize', None) or get_style_value("figure.figsize", (8, 6))
        if normalize_layout == "overlay+diff":
            fig = plt.figure(figsize=figsize)
            gs = GridSpec(
                2, 1,
                height_ratios=get_style_value("normalize.panel.height_ratio", [3, 1]),
                hspace=get_style_value("normalize.panel.hspace", 0.05),
            )
            ax_top = fig.add_subplot(gs[0])
            ax_diff = fig.add_subplot(gs[1], sharex=ax_top)
            plt.setp(ax_top.get_xticklabels(), visible=False)
        else:  # diff_only
            fig, ax_diff = plt.subplots(figsize=figsize)
            ax_top = None

        # --- 6. Resolve color cycle for groups ---------------------------------
        # One color per group; signal/ref distinguished by linestyle within group.
        import itertools
        cycle = plt.rcParams['axes.prop_cycle'].by_key().get(
            'color', ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']
        )
        group_colors = list(itertools.islice(itertools.cycle(cycle), len(group_values)))

        per_group_stats = {}  # group_value → stats_dict

        # --- 7. Loop groups ----------------------------------------------------
        for g_idx, g_val in enumerate(group_values):
            g_color = group_colors[g_idx]
            df_group = df_outer[df_outer[group_by] == g_val]

            # Inner 2-curve loop (mirrors M1 _dispatch_normalize_render step 5)
            per_curve_stats = []
            for curve_idx, (y_idx, sel_idx, w_idx) in enumerate(indices):
                y_expr = y_list[y_idx]
                x_expr = x_list[y_idx]

                curve_sel = None
                if sel_idx is not None and selection_vector is not None:
                    curve_sel = selection_vector[sel_idx]
                curve_weights = weights
                if w_idx is not None and weights_vector is not None:
                    curve_weights = weights_vector[w_idx]

                curve_df = df_group
                if curve_sel is not None:
                    curve_df = self._apply_selection(curve_df, curve_sel)

                curve_df, x_expr, y_expr = self._materialize_profile_normalize_expressions(
                    curve_df, x_expr, y_expr
                )

                # Per-curve label: "{group_value} signal/ref"
                role = "signal" if curve_idx == 0 else "ref"
                curve_label = f"{g_val} {role}"
                # Signal solid, reference dashed; group color shared.
                curve_linestyle = "-" if curve_idx == 0 else "--"

                target_ax = ax_top
                # Use ax.errorbar directly for fine color/linestyle control
                # rather than draw_profile, since draw_profile is more rigid
                # about color cycle. We still call draw_profile via ax= to
                # capture per-bin stats, then re-style the rendered artists.
                f_local, ax_ret, sd = draw_profile(
                    curve_df, x_expr, y_expr,
                    ax=target_ax,
                    bins=bins, x_range=x_range, error=error,
                    title=None,
                    xlabel=None, ylabel=None,
                    label=curve_label,
                    return_data=True,
                    central=central,
                    weights=curve_weights,
                    nan_policy=nan_policy,
                    color=g_color,
                    linestyle=curve_linestyle,
                    _suppress_legend=True,
                    _suppress_title=True,
                    _suppress_layout=True,
                )
                if target_ax is None and f_local is not None:
                    plt.close(f_local)

                df_bin = sd.get('profile_data')
                if df_bin is None:
                    raise RuntimeError(
                        "_dispatch_normalize_grouped_render: profile_data "
                        "missing despite return_data=True"
                    )

                if central == 'median':
                    x_raw = (curve_df[x_expr].to_numpy()
                             if x_expr in curve_df.columns
                             else self._eval_column(x_expr, df=curve_df).to_numpy())
                    y_raw = (curve_df[y_expr].to_numpy()
                             if y_expr in curve_df.columns
                             else self._eval_column(y_expr, df=curve_df).to_numpy())
                    finite_mask = np.isfinite(x_raw) & np.isfinite(y_raw)
                    x_raw = x_raw[finite_mask]
                    y_raw = y_raw[finite_mask]
                    sigma_arr = _compute_per_bin_mad_sigma(
                        x_raw, y_raw, bins=len(df_bin), x_range=x_range
                    )
                else:
                    sigma_arr = df_bin['y_std'].to_numpy()

                per_curve_stats.append({
                    'bin_centers': df_bin['x_center'].to_numpy(),
                    'central':     df_bin['y_mean'].to_numpy(),
                    'sigma':       sigma_arr,
                    'counts':      df_bin['count'].to_numpy(),
                })

            # Compute transform for this group
            values, errors, mask_undef = _compute_normalize_transform(
                per_curve_stats[0], per_curve_stats[1],
                mode=normalize, central=(central or 'mean'),
            stats_list=per_curve_stats,  # PHASE 13.63 §8.1: full list to f(S)
            )

            # Render this group's diff curve on shared ax_diff with group color
            ax_diff.errorbar(
                per_curve_stats[0]['bin_centers'], values,
                yerr=errors if errors is not None else None,
                fmt='o', markersize=get_style_value("profile.markersize", 6),
                capsize=get_style_value("profile.capsize", 3),
                color=g_color, label=str(g_val),
                zorder=3,
            )

            per_group_stats[str(g_val)] = {
                'values': values,
                'errors': errors if errors is not None else np.full_like(values, np.nan),
                'mask_undefined': mask_undef,
                'n_masked_bins': int(mask_undef.sum()),
                'bin_centers': per_curve_stats[0]['bin_centers'],
                'signal_central':    per_curve_stats[0]['central'],
                'signal_sigma':      per_curve_stats[0]['sigma'],
                'signal_count':      per_curve_stats[0]['counts'],
                'reference_central': per_curve_stats[1]['central'],
                'reference_sigma':   per_curve_stats[1]['sigma'],
                'reference_count':   per_curve_stats[1]['counts'],
            }

        # --- 8. Render bands + reference line (ONCE across all groups) ---------
        # Pull mode: bands. All modes: reference line.
        if normalize == "pull":
            a1 = get_style_value("normalize.pull.band_1sigma_alpha", 0.15)
            a2 = get_style_value("normalize.pull.band_2sigma_alpha", 0.08)
            ax_diff.axhspan(-1.0,  1.0, alpha=a1, color="gray", zorder=0)
            ax_diff.axhspan(-2.0, -1.0, alpha=a2, color="gray", zorder=0)
            ax_diff.axhspan( 1.0,  2.0, alpha=a2, color="gray", zorder=0)
        if get_style_value("normalize.panel.reference_line", True):
            ref_y = 1.0 if normalize == "ratio" else 0.0
            ax_diff.axhline(
                ref_y,
                color=get_style_value("normalize.panel.ref_line_color", "gray"),
                linestyle=get_style_value("normalize.panel.ref_line_style", "--"),
                linewidth=1.0, zorder=1,
            )

        # --- 9. Bottom panel labelling ----------------------------------------
        diff_ylabel_map = {
            'delta':     'Δ (signal − reference)',
            'ratio':     'signal / reference',
            'log_ratio': 'ln(signal / reference)',
            'pull':      '(s − r) / σ',
        }
        ax_diff.set_ylabel(
            diff_ylabel_map.get(normalize, 'normalize')
            if isinstance(normalize, str) else 'normalize(s, r)'
        )
        if xlabel is not None:
            ax_diff.set_xlabel(xlabel)

        # --- 10. Figure-level adornments --------------------------------------
        if ax_top is not None:
            if ylabel is not None:
                ax_top.set_ylabel(ylabel)
            if ax_top.get_legend_handles_labels()[1]:
                ax_top.legend(loc='best', fontsize=get_style_value('legend.fontsize', 10))
        # Bottom panel: small legend for the differential per group
        if len(group_values) > 1:
            ax_diff.legend(loc='best', fontsize=get_style_value('legend.fontsize', 9),
                           title=group_by)
        if title is not None:
            (ax_top if ax_top is not None else ax_diff).set_title(title)

        # Phase 13.34.DF FIX1 BUG-010: figure-level suptitle for normalize+group_by.
        # Same pattern as fix in _dispatch_normalize_render (single-curve) and
        # in _dispatch_faceted_render (BUG-002). Difference: group_by IS a
        # parameter of this dispatcher, so pass it to build_auto_title.
        _auto_title_val = passthrough.get('auto_title', False)
        if _auto_title_val and not title:
            try:
                from .plots._auto_title import (
                    parse_auto_title_parts, build_auto_title, resolve_auto_title,
                    fit_auto_title_to_figure
                )
                _at = resolve_auto_title(_auto_title_val)
                if _at:
                    parts = parse_auto_title_parts(_at)
                    _y_str = (y_list if isinstance(y_list, str)
                              else (str(y_list[0]) if y_list else ''))
                    _x_str = (x_list if isinstance(x_list, str)
                              else (str(x_list[0]) if x_list else ''))
                    td = build_auto_title(
                        _x_str, _y_str,
                        group_by=group_by,
                        selection=selection,
                        weights=None,
                        parts=parts,
                    )
                    _title_fontsize = get_style_value("axes.titlesize", 14)
                    td = fit_auto_title_to_figure(
                        fig, td, sub_fontsize=_title_fontsize
                    )
                    _main = td.get('main', '')
                    _sub = td.get('sub')
                    fig.suptitle(
                        f"{_main}\n{_sub}" if _sub else _main,
                        fontsize=_title_fontsize,
                    )
                    plt.subplots_adjust(top=_suptitle_top_for_title(_get_suptitle(fig) or None))
            except Exception:
                _y_str = (y_list if isinstance(y_list, str)
                          else f"[{','.join(map(str, y_list))}]")
                _x_str = (x_list if isinstance(x_list, str)
                          else str(x_list[0] if x_list else ''))
                fig.suptitle(f"{_y_str} vs {_x_str}",
                             fontsize=get_style_value("axes.titlesize", 14))
                plt.subplots_adjust(top=_suptitle_top_for_title(_get_suptitle(fig) or None))

        # --- 11. Build stats dict (M2 grouped contract) -----------------------
        stats_dict: Dict[str, Any] = {
            'normalize_mode': normalize if isinstance(normalize, str) else 'callable',
            'normalize_layout': normalize_layout,
            'group_by': group_by,
            'n_groups': len(group_values),
            'n_masked_bins': int(sum(s['n_masked_bins'] for s in per_group_stats.values())),
            'ax_diff': ax_diff,
            'normalize_data_grouped': per_group_stats,  # dict by group value
        }
        return fig, (ax_top if ax_top is not None else ax_diff), stats_dict

    # =========================================================================
    # Phase 13.33.DF M2: facet_by composition — K×2 grid (AD-81)
    # =========================================================================
    # Each facet gets its own (top, diff) panel pair. Facets share x-axis
    # within their column; the diff panels share y-axis across columns for
    # easier cross-facet comparison.

    def _dispatch_normalize_faceted_render(
        self,
        y_list,
        x_list,
        *,
        normalize,
        normalize_layout,
        facet_by,
        facet_by_bins,
        facet_by_quantiles,
        selection,
        sample,
        selection_vector,
        weights_vector,
        vector_compose,
        bins,
        x_range,
        error,
        central,
        title,
        xlabel,
        ylabel,
        weights,
        nan_policy,
        ncols=None,
        **passthrough,
    ):
        """Phase 13.33.DF M2 — facet_by + normalize composition (K×2 grid)."""
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
        from .plots.profile import (
            draw_profile, _compute_normalize_transform,
            _render_normalize_panel, _compute_per_bin_mad_sigma,
        )
        from .style import get_style_value

        # --- 1. Resolve 2-curve plan ------------------------------------------
        n_y = len(y_list)
        indices = self._compute_vector_iteration_indices(
            n_y, selection_vector, weights_vector, vector_compose
        )
        if len(indices) < 2:  # PHASE 13.63 §8.2: was !=2; N>=2 for f(S)
            raise ValueError(
                f"normalize= requires at least 2 curves; got {len(indices)}."
            )

        # --- 2. Outer selection + sampling ------------------------------------
        df_outer = self._apply_selection(self.df, selection)
        df_outer = self._apply_sampling(df_outer, sample)

        # --- 3. Resolve one canonical x_range across facets + curves -----------
        x_range = self._resolve_profile_normalize_shared_range(
            df_outer, x_list, x_range
        )

        # --- 4. Resolve facet bin edges + labels via the existing helper -----
        if facet_by not in df_outer.columns:
            raise ValueError(
                f"facet_by={facet_by!r} not in DataFrame columns"
            )
        # For M2 simplicity, use a 'column' facet — facet_by is a column name
        # whose unique values define the K facets. (Other facet_by modes —
        # 'group_by' / 'vector' / 'quantiles' — composing with normalize are
        # NOT supported in M2 v1.0 and raise at the public entry. v1.1 §3.7
        # specifies these as Phase 13.33.DF + future-phase scope.)
        if facet_by_bins is not None or facet_by_quantiles is not None:
            raise NotImplementedError(
                "facet_by_bins / facet_by_quantiles composing with normalize= "
                "is not yet supported in Phase 13.33.DF v1.0 (M2). "
                "Workaround: use a categorical facet_by column directly "
                "(pre-bin the facet variable into a discrete column on the "
                "DataFrame, then pass facet_by='<that column>' without "
                "facet_by_bins / facet_by_quantiles). The auto-binning "
                "composition is reserved for a future fix-up phase."
            )
        # P2 perf fix (Sonnet53_R2): pd.unique() — see _dispatch_normalize_grouped_render
        # for rationale. Same O(N) C-level path, same first-appearance order.
        facet_values = list(pd.unique(df_outer[facet_by]))
        K = len(facet_values)
        if K == 0:
            raise ValueError(f"facet_by={facet_by!r}: no facet values found")

        # --- 5. Build figure with K columns, 2 rows (top + diff) --------------
        # Figsize scales with K.
        default_fig = get_style_value("figure.figsize", (8, 6))
        figsize = (default_fig[0] * K, default_fig[1])
        fig = plt.figure(figsize=figsize)
        if normalize_layout == "diff_only":
            gs = GridSpec(1, K, hspace=0.05, wspace=0.2)
            ax_tops = [None] * K
            # P2 cleanup (Sonnet52_R1, Sonnet53_R2): sharey is applied
            # explicitly in the loop below across all K diff panels (not
            # just the first). The previous ternary was dead code (both
            # branches yielded None).
            ax_diffs = [fig.add_subplot(gs[0, i]) for i in range(K)]
        else:  # overlay+diff
            gs = GridSpec(
                2, K,
                height_ratios=get_style_value("normalize.panel.height_ratio", [3, 1]),
                hspace=get_style_value("normalize.panel.hspace", 0.05),
                wspace=0.2,
            )
            ax_tops, ax_diffs = [], []
            for i in range(K):
                ax_top_i = fig.add_subplot(gs[0, i])
                ax_diff_i = fig.add_subplot(gs[1, i], sharex=ax_top_i)
                plt.setp(ax_top_i.get_xticklabels(), visible=False)
                ax_tops.append(ax_top_i)
                ax_diffs.append(ax_diff_i)

        # Share y-axis across all diff panels for easier cross-facet comparison.
        for j in range(1, K):
            ax_diffs[j].sharey(ax_diffs[0])

        # --- 6. Loop facets ----------------------------------------------------
        per_facet_stats = {}
        for f_idx, f_val in enumerate(facet_values):
            ax_top_i = ax_tops[f_idx]
            ax_diff_i = ax_diffs[f_idx]
            df_facet = df_outer[df_outer[facet_by] == f_val]

            # Inner 2-curve loop (M1 pattern, scoped to this facet)
            per_curve_stats = []
            for curve_idx, (y_idx, sel_idx, w_idx) in enumerate(indices):
                y_expr = y_list[y_idx]
                x_expr = x_list[y_idx]

                curve_sel = None
                if sel_idx is not None and selection_vector is not None:
                    curve_sel = selection_vector[sel_idx]
                curve_weights = weights
                if w_idx is not None and weights_vector is not None:
                    curve_weights = weights_vector[w_idx]

                curve_df = df_facet
                if curve_sel is not None:
                    curve_df = self._apply_selection(curve_df, curve_sel)

                curve_df, x_expr, y_expr = self._materialize_profile_normalize_expressions(
                    curve_df, x_expr, y_expr
                )

                role = "signal" if curve_idx == 0 else "reference"
                curve_label = curve_sel if curve_sel is not None else f"{y_expr} ({role})"

                target_ax = ax_top_i
                f_local, _, sd = draw_profile(
                    curve_df, x_expr, y_expr,
                    ax=target_ax,
                    bins=bins, x_range=x_range, error=error,
                    title=None,
                    xlabel=None, ylabel=None,
                    label=curve_label,
                    return_data=True,
                    central=central,
                    weights=curve_weights,
                    nan_policy=nan_policy,
                    _suppress_legend=True,
                    _suppress_title=True,
                    _suppress_layout=True,
                )
                if target_ax is None and f_local is not None:
                    plt.close(f_local)

                df_bin = sd.get('profile_data')
                if df_bin is None:
                    raise RuntimeError(
                        "_dispatch_normalize_faceted_render: profile_data "
                        "missing despite return_data=True"
                    )

                if central == 'median':
                    x_raw = (curve_df[x_expr].to_numpy()
                             if x_expr in curve_df.columns
                             else self._eval_column(x_expr, df=curve_df).to_numpy())
                    y_raw = (curve_df[y_expr].to_numpy()
                             if y_expr in curve_df.columns
                             else self._eval_column(y_expr, df=curve_df).to_numpy())
                    finite_mask = np.isfinite(x_raw) & np.isfinite(y_raw)
                    sigma_arr = _compute_per_bin_mad_sigma(
                        x_raw[finite_mask], y_raw[finite_mask],
                        bins=len(df_bin), x_range=x_range
                    )
                else:
                    sigma_arr = df_bin['y_std'].to_numpy()

                per_curve_stats.append({
                    'bin_centers': df_bin['x_center'].to_numpy(),
                    'central':     df_bin['y_mean'].to_numpy(),
                    'sigma':       sigma_arr,
                    'counts':      df_bin['count'].to_numpy(),
                })

            # Compute transform for this facet
            values, errors, mask_undef = _compute_normalize_transform(
                per_curve_stats[0], per_curve_stats[1],
                mode=normalize, central=(central or 'mean'),
            stats_list=per_curve_stats,  # PHASE 13.63 §8.1: full list to f(S)
            )

            # Render facet's diff panel
            _render_normalize_panel(
                ax_diff_i,
                bin_centers=per_curve_stats[0]['bin_centers'],
                values=values, errors=errors,
                mode=normalize, label=None,
            )

            # Per-facet title (small) — only on top panel
            if ax_top_i is not None:
                ax_top_i.set_title(f"{facet_by}={f_val}",
                                   fontsize=get_style_value('axes.titlesize', 10))
            # x-label on diff panel
            if xlabel is not None:
                ax_diff_i.set_xlabel(xlabel)

            per_facet_stats[str(f_val)] = {
                'values': values,
                'errors': errors if errors is not None else np.full_like(values, np.nan),
                'mask_undefined': mask_undef,
                'bin_centers': per_curve_stats[0]['bin_centers'],
            }

        # --- 7. Y-labels: only on leftmost column to avoid clutter ------------
        diff_ylabel_map = {
            'delta':     'Δ',
            'ratio':     'ratio',
            'log_ratio': 'ln-ratio',
            'pull':      'pull',
        }
        ax_diffs[0].set_ylabel(
            diff_ylabel_map.get(normalize, 'normalize')
            if isinstance(normalize, str) else 'normalize(s, r)'
        )
        if ylabel is not None and ax_tops[0] is not None:
            ax_tops[0].set_ylabel(ylabel)

        # Figure-level title spans all facets
        if title is not None:
            fig.suptitle(title)

        # Phase 13.34.DF FIX1 BUG-010: figure-level suptitle for normalize+facet_by.
        # Same pattern as fixes in _dispatch_normalize_render and
        # _dispatch_normalize_grouped_render. Note: this dispatcher ALREADY
        # had fig.suptitle(title) for explicit title (line above) — auto_title
        # block runs only when title is None. group_by=None: each facet is its
        # own panel, facet identity is in subplot titles via subplot_titles,
        # not folded into the figure-level suptitle.
        _auto_title_val = passthrough.get('auto_title', False)
        if _auto_title_val and title is None:
            try:
                from .plots._auto_title import (
                    parse_auto_title_parts, build_auto_title, resolve_auto_title,
                    fit_auto_title_to_figure
                )
                _at = resolve_auto_title(_auto_title_val)
                if _at:
                    parts = parse_auto_title_parts(_at)
                    _y_str = (y_list if isinstance(y_list, str)
                              else (str(y_list[0]) if y_list else ''))
                    _x_str = (x_list if isinstance(x_list, str)
                              else (str(x_list[0]) if x_list else ''))
                    td = build_auto_title(
                        _x_str, _y_str,
                        group_by=None,  # facet_by is in subplot titles, not figure title
                        selection=selection,
                        weights=None,
                        parts=parts,
                    )
                    _title_fontsize = get_style_value("axes.titlesize", 14)
                    _sub_whole = td.get('sub')
                    td = fit_auto_title_to_figure(
                        fig, td, sub_fontsize=_title_fontsize
                    )
                    # PHASE_13_114_DF B114-06: no '...' unless the style asks.
                    _kept_whole = ('shorten' not in _tf.text_fit_policy()['strategy']
                                   and td.get('sub') != _sub_whole)
                    if _kept_whole:
                        td['sub'] = _sub_whole
                    _main = td.get('main', '')
                    _sub = td.get('sub')
                    fig.suptitle(
                        f"{_main}\n{_sub}" if _sub else _main,
                        fontsize=_title_fontsize,
                    )
                    _fit_whole_selection_title(fig, fig._suptitle, _kept_whole)
                    plt.subplots_adjust(top=_suptitle_top_for_title(_get_suptitle(fig) or None))
            except Exception:
                _y_str = (y_list if isinstance(y_list, str)
                          else f"[{','.join(map(str, y_list))}]")
                _x_str = (x_list if isinstance(x_list, str)
                          else str(x_list[0] if x_list else ''))
                fig.suptitle(f"{_y_str} vs {_x_str}",
                             fontsize=get_style_value("axes.titlesize", 14))
                plt.subplots_adjust(top=_suptitle_top_for_title(_get_suptitle(fig) or None))

        # --- 8. Stats dict ----------------------------------------------------
        # PHASE_13_114_DF: this route has no layout pass (fixed GridSpec);
        # its automatic panel texts are fitted and checked like the others.
        _panels_114 = [a for a in list(ax_tops) + list(ax_diffs)
                       if a is not None and a.get_visible()]
        for _a114 in _panels_114:
            _mark_automatic(_a114.title)
            if not _caller_label(xlabel):
                _mark_automatic(_a114.xaxis.label)
            if not _caller_label(ylabel) or _a114 is not ax_tops[0]:
                _mark_automatic(_a114.yaxis.label)
        # A wrapped y label may use at most half of the narrowest gap
        # between two panel columns (the tick labels need the rest; the
        # final check still rejects a label that reaches the next panel).
        _r114 = fig.canvas.get_renderer()
        _cols_114 = sorted({(round(a.get_window_extent(_r114).x0, 1),
                             round(a.get_window_extent(_r114).x1, 1))
                            for a in _panels_114})
        _gaps_114 = [b[0] - a[1] for a, b in zip(_cols_114, _cols_114[1:])] or [
            _cols_114[0][0]]
        _fit_panel_texts_before_layout(fig, _panels_114,
                                       max_y_across_px=max(min(_gaps_114), 0.0) / 2.0)
        _finish_facet_text_fit(fig, _panels_114)

        stats_dict: Dict[str, Any] = {
            'normalize_mode': normalize if isinstance(normalize, str) else 'callable',
            'normalize_layout': normalize_layout,
            'facet_by': facet_by,
            'n_facets': K,
            'ax_diffs': ax_diffs,  # list, one per facet
            'normalize_data_faceted': per_facet_stats,
        }
        # M2 contract: when faceted, the returned ax_top is a LIST (one per
        # facet) instead of a single axes. Caller can iterate.
        returned_top = ax_tops if normalize_layout == "overlay+diff" else ax_diffs
        return fig, returned_top, stats_dict

    # =========================================================================
    # Phase 13.27.DF (Phase D): Faceted rendering dispatch
    # =========================================================================
    
    # Valid facet_by values for Phase 13.27 Commit 1.
    # Commit 2 will add 'selection_delta' and 'weights_delta'.
    _VALID_FACET_BY_VALUES_COMMIT1 = ('group_by', 'vector', 'quantiles')

    def _dispatch_faceted_render(
        self,
        df: pd.DataFrame,
        x_expr: str,
        y_expr: Union[str, list],
        facet_by,                            # Phase 13.41.DF v1.6: Union[str, List[str]]
        plot_kind: str,
        ncols: Optional[int] = None,
        sharex: bool = True,
        sharey: bool = True,
        title: Optional[str] = None,
        group_by: Optional[str] = None,
        top_k: Optional[int] = None,
        quantiles: Optional[list] = None,
        quantile_mode: str = "auto",
        # Phase 13.41.DF v1.6: N-D faceting (list-form facet_by) params
        share_x: str = 'all',                # 'all' | 'row' | 'col' | 'none'
        share_y: str = 'all',                # same
        share_across_figures: bool = True,   # 3D only
        facet_label_format=_FACET_LABEL_FORMAT_UNSET,  # PHASE_13_97_DF
        **plot_kwargs
    ) -> Tuple[plt.Figure, np.ndarray, Union[Dict[str, Any], List[Dict[str, Any]]]]:
        """
        Coordinate faceted rendering: validate facet_by, build subplot grid,
        per-subplot recursion into the appropriate plot module.

        Return shape (two cases — BUG-B contract):

        * ordinary (non-vector) facet -> ``dict``: the established faceted
          stats dict (``groups`` / ``per_group`` / ``n_total`` / ``faceted`` /
          ``facet_by`` / ``facet_mode``, plus ``fit`` when requested).
        * vector x facet (``selection_vector`` or ``weights_vector`` with >= 2
          branches, profile or histogram) -> ``list[dict]``: one complete faceted
          stats dict PER VECTOR BRANCH, in vector iteration order. Each branch
          dict carries the same keys as the ordinary case, including its own
          per-branch ``fit``. This matches the existing vector-dispatch
          convention of one stats object per branch.

        Note that for vector dispatch the rendered ``summary_fit`` lands on the
        FIRST branch (``stats[0]['summary_fit']``) — see
        ``_maybe_attach_summary_fit``; there is no top level when stats is a
        list.

        Phase 13.27.DF (Phase D), §5.4 of v1.1 proposal.

        Parameters
        ----------
        df : DataFrame
            Pre-filtered, pre-sampled DataFrame (selection/sample applied
            by caller).
        x_expr, y_expr : str or list
            Column expressions. y_expr may be list (vector y).
        facet_by : str
            One of {'group_by', 'vector', 'quantiles'} for Commit 1.
            Commit 2 extends to {'selection_delta', 'weights_delta'}.
        plot_kind : str
            Plot module to dispatch ('profile' for Commit 1; 'hist'/'scatter'
            in Commit 2).
        ncols, sharex, sharey, title : standard facet kwargs
        group_by, top_k, quantiles, quantile_mode : forwarded to per-subplot calls
        **plot_kwargs : forwarded to per-subplot draw_* call

        Returns
        -------
        (fig, axes_flat, combined_stats_dict)
            stats_dict format:
                {'n_groups': int, 'groups': list, 'per_group': {...},
                 'n_total': int, 'faceted': True, 'facet_by': str}

        Raises
        ------
        ValueError
            - On invalid facet_by name
            - On capacity overflow (when channels.overflow='error')
            - On 'group_by' facet without group_by parameter set
            - On 'vector' facet without list-valued y_expr
            - On 'quantiles' facet without quantile_mode='discrete'
        """
        # PHASE_13_95: effective policy depends only on established API route,
        # never data values. Explicit global works on scalar 1-D/2-D profiles.
        group_display_name = group_by
        group_scope = plot_kwargs.pop('group_by_scope', 'auto')
        if group_scope not in ('auto', 'global', 'facet'):
            raise ValueError('invalid group_by_scope')
        # PHASE_13_112_DF S4-A (Architect decision 1, 2026-11-20): one shared
        # legend needs one set of group intervals.  Decided from the call's
        # arguments alone, before anything is drawn:
        # * bins given as a count (group_by_bins=N / group_by_quantiles=N)
        #   with group_by_scope='auto' on a profile or (PHASE_13_116_DF S3)
        #   a histogram -> computed once for the whole Figure (global scope);
        # * bins given as explicit edges -> the same in every cell, allowed;
        # * explicit group_by_scope='facet', 3-level facets or top_k (no
        #   global scope there) -> refused here, before drawing.
        _req_legend = plot_kwargs.get('_facet_legend_spec')
        _gb_bins = plot_kwargs.get('group_by_bins')
        _gb_quant = plot_kwargs.get('group_by_quantiles')
        _binned_by_count = (
            (_gb_quant is not None)
            or (_gb_bins is not None
                and isinstance(_gb_bins, (int, np.integer))
                and not isinstance(_gb_bins, bool)))
        if (group_by is not None and _binned_by_count
                and isinstance(_req_legend, dict)
                and _req_legend.get('mode') == 'shared'):
            _levels = len(facet_by) if isinstance(facet_by, list) else 1
            # PHASE_13_116_DF S3 (BUG_DFDRAW_20261210 GHB-02): faceted
            # histograms take the global intervals as profiles do.
            if (plot_kind in ('profile', 'hist') and group_scope == 'auto'
                    and _levels in (1, 2) and top_k is None):
                group_scope = 'global'
            elif group_scope != 'global':
                raise ValueError(
                    "legend='shared' needs one set of group intervals for the "
                    "whole Figure, but group_by_bins/group_by_quantiles given "
                    "as a count are computed separately in each facet cell "
                    + ("(group_by_scope='facet' was requested). "
                       if group_scope == 'facet' else
                       "(global bins are available only for profiles and "
                       "histograms with 1 or 2 facet levels and without "
                       "top_k). ")
                    + "Use group_by_scope='global', give the bins "
                    "as explicit edges (group_by_bins=[e0, e1, ...]), or a "
                    "legend mode other than 'shared' (dfdraw PHASE_13_112 F-5).")
        nd_vector = (plot_kind == 'profile' and isinstance(y_expr, list)
                     and isinstance(facet_by, list) and len(facet_by) == 2)
        global_scope = (plot_kind == 'profile' and
                        (group_scope == 'global' or (group_scope == 'auto' and nd_vector)))
        # PHASE_13_116_DF S3 (BUG_DFDRAW_20261210): a faceted histogram with
        # global scope resolves its group intervals once for the whole
        # Figure, in _hist_global_group_edges: the same domain rule as the
        # profile's _scope_group_domain (the selected, sampled rows with a
        # finite group value; the histogram range= plays no part), but its
        # own implementation, because the histogram cells need edges, not
        # labels.  Every cell then runs the existing explicit-edges route,
        # which gives each interval one colour in every cell.
        hist_global_scope = (plot_kind == 'hist' and group_scope == 'global'
                             and group_by is not None)
        global_groups = None
        _nd98_group_is_binned = False
        if global_scope and group_by is None and (
            plot_kwargs.get('group_by_bins') is not None or
            plot_kwargs.get('group_by_quantiles') is not None
        ):
            raise ValueError('group_by_bins/group_by_quantiles require group_by')
        if global_scope and group_by is not None:
            group_bins = plot_kwargs.pop('group_by_bins', None)
            group_quantiles = plot_kwargs.pop('group_by_quantiles', None)
            _nd98_group_is_binned = (group_bins is not None or
                                     group_quantiles is not None)
            # PHASE_13_112_DF F-7: the cells' group legends show '(a, b]'.
            if _nd98_group_is_binned:
                plot_kwargs['_group_is_interval'] = True
            df, group_by, global_groups = _scope_group_domain(
                df, group_by, bins=group_bins, quantiles=group_quantiles)
            # PHASE_13_113_DF F112-02: the legend title names the number of
            # bins the binning produced (duplicate quantile edges collapse),
            # set here, before the Figure legend is built and placed.
            _parts = getattr(self, '_group_legend_title_parts', None)
            if _nd98_group_is_binned and _parts is not None:
                self._group_legend_title_default = _group_legend_title(
                    n_defined=len(global_groups or []), **_parts)
        if hist_global_scope:
            _hist_global_group_edges(self, df, group_by, plot_kwargs)
        if global_scope and plot_kwargs.get('stat_list') is not None:
            # Stable physical color identity across sparse facet cells.
            plot_kwargs['_stat_group_order'] = global_groups or []
        # PHASE_13_111_DF CR-1 (S-8): a categorical group means the same in
        # every cell, so its colour must not depend on which groups a cell
        # happens to hold. Give every cell the ordered group identities of the
        # whole call. Group intervals computed per cell (group_by_bins /
        # group_by_quantiles, 13.108 R2) keep their per-cell colours.
        # PHASE_13_113_DF F112-01: faceted scatter plots get the same ordered
        # group identities, so a group has one colour in every cell and the
        # shared legend is true for every cell.
        if (group_by is not None and not global_scope
                and plot_kind in ('profile', 'hist', 'scatter')
                and group_scope in ('auto',)
                and plot_kwargs.get('group_by_bins') is None
                and plot_kwargs.get('group_by_quantiles') is None
                and '_stat_group_order' not in plot_kwargs
                and isinstance(group_by, str) and group_by in df.columns):
            plot_kwargs['_stat_group_order'] = sorted(
                df[group_by].dropna().unique(), key=_interval_sort_key)
        if global_scope and isinstance(facet_by, list) and len(facet_by) == 2:
            plot_kwargs['_nd94_group_identity'] = global_groups or []
        if nd_vector and group_scope == 'facet':
            plot_kwargs['_nd95_preserve_cell_legend'] = True
        if global_scope and (not isinstance(facet_by, list) or len(facet_by) == 1):
            # A 1-D facet has no N-D presentation owner; attach its global
            # identity in the established 1-D coordinator after rendering.
            plot_kwargs['_nd95_global_groups'] = global_groups or []

        # PHASE_13_97_DF: formatting is a 2-D Figure display control.  Explicit
        # legacy is harmless on historical scalar/1-D paths; explicit non-legacy
        # requests must fail rather than leak to an artist or be silently ignored.
        if not isinstance(facet_by, list) and facet_label_format is not _FACET_LABEL_FORMAT_UNSET:
            _flf_scalar_spec = normalize_facet_label_format(facet_label_format)
            if not facet_label_format_is_legacy(_flf_scalar_spec):
                raise ValueError(
                    "facet_label_format non-legacy formatting requires exactly "
                    "two facet dimensions")

        # PHASE_13_99: scalar 1-D facets now share the Figure presentation
        # controls with N-D facets. Scatter-only options and facet_order remain
        # outside this bounded 1-D implementation.
        _facet_legend_spec = plot_kwargs.pop('_facet_legend_spec', None)
        # FP10: Figure dimensions are an outer facet-coordinator option.
        # Accept the established draw(figsize=...) entry without allocating
        # a throwaway Axes, and consume it before any per-cell renderer.
        _requested_figsize = plot_kwargs.pop('figsize', None)
        if _requested_figsize is not None and (
                not isinstance(_requested_figsize, (tuple, list))
                or len(_requested_figsize) != 2
                or not all(isinstance(v, (int, float)) and np.isfinite(v)
                           and v > 0 for v in _requested_figsize)):
            raise ValueError('figsize must be a pair of positive finite numbers')
        _one_dim_options = {}
        if not isinstance(facet_by, list):
            for key in _ND_FACET_PRESENTATION_KWARGS:
                if key in plot_kwargs:
                    if key in ('color_display', 'max_legend_categories', 'facet_order'):
                        raise ValueError(f"{key} requires multi-dimensional faceting")
                    _one_dim_options[key] = plot_kwargs.pop(key)
            if _one_dim_options.get('facet_labels') not in (None, 'outer'):
                raise ValueError("facet_labels must be 'outer' or None")
            for key in ('shared_xlabel', 'shared_ylabel'):
                value = _one_dim_options.get(key)
                if value is not None and not isinstance(value, (bool, str)):
                    raise ValueError(f'{key} must be bool, str, or None')
            margins = _one_dim_options.get('figure_margins')
            if margins is not None and (
                    not isinstance(margins, (tuple, list)) or len(margins) != 4
                    or not all(isinstance(v, (int, float)) and np.isfinite(v)
                               for v in margins)
                    or not (0 <= margins[0] < margins[1] <= 1)
                    or not (0 <= margins[3] < margins[2] <= 1)):
                raise ValueError('figure_margins must be [left, right, top, bottom] in [0,1]')
            spacing = _one_dim_options.get('subplot_spacing')
            if spacing is not None and (
                    not isinstance(spacing, (tuple, list)) or len(spacing) != 2
                    or not all(isinstance(v, (int, float)) and np.isfinite(v) and v >= 0
                               for v in spacing)):
                raise ValueError('subplot_spacing must be [wspace, hspace] >= 0')

        # PHASE_13_100: ordinary-facet pairwise X/Y vectors own separate
        # Figure-level X ranges, computed on the selected/sampled data before
        # any facet partitions. The scalar renderer keeps its existing
        # estimator and binning implementation inside each cell.
        _paired_x_ranges = None
        _paired_x_strategies = None
        if (plot_kind == 'profile' and isinstance(y_expr, list)
                and isinstance(x_expr, list)):
            if len(x_expr) != len(y_expr):
                raise ValueError('paired X/Y vectors require equal lengths')
            if not isinstance(facet_by, str) or facet_by in (
                    'vector', 'group_by', 'quantiles'):
                raise NotImplementedError(
                    'paired X/Y profile vectors currently support ordinary '
                    'single-column facets only')
            if plot_kwargs.get('selection_vector') is not None or plot_kwargs.get('weights_vector') is not None:
                raise NotImplementedError(
                    'paired X/Y ordinary facets with selection_vector or '
                    'weights_vector require a separate validated composition')
            if plot_kwargs.get('time_format') is not None:
                raise NotImplementedError(
                    'paired X/Y ordinary facets with time_format are not yet validated')
            from .plots._autorange import resolve_range_1d
            from .plots.profile import _eval_weights
            weights_spec = plot_kwargs.get('weights')
            finite_weights = None
            if weights_spec is not None:
                finite_weights = np.isfinite(_eval_weights(df, weights_spec))
            _paired_x_ranges = []
            _paired_x_strategies = []
            for _x, _y in zip(x_expr, y_expr):
                x_values = df[_x].to_numpy(dtype=float)
                y_values = df[_y].to_numpy(dtype=float)
                valid = np.isfinite(x_values) & np.isfinite(y_values)
                if finite_weights is not None:
                    valid &= finite_weights
                if valid.any():
                    used_range, used_strategy = resolve_range_1d(
                        plot_kwargs.get('x_range'), x_values[valid],
                        style_strategy=get_style_value('autorange.strategy', 'hybrid'),
                        style_k_robust=get_style_value('autorange.k_robust', 4.0),
                        style_k_outlier=get_style_value('autorange.k_outlier', 1.5),
                        style_percentile=get_style_value('autorange.percentile', (1., 99.)))
                else:
                    used_range = (0., 1.)
                    _requested = plot_kwargs.get('x_range')
                    used_strategy = ('explicit' if isinstance(_requested, (tuple, list))
                                     else _requested if _requested not in (None, 'auto')
                                     else get_style_value('autorange.strategy', 'hybrid'))
                _paired_x_ranges.append(used_range)
                _paired_x_strategies.append(used_strategy)

        # =====================================================================
        # Phase 13.41.DF v1.6 — N-D faceting entry point
        # =====================================================================
        # Convention LOCKED: facet_by[0]=row, [1]=col, [2]=figID (numpy shape)
        # 
        # List-form facet_by routing:
        #   length 1 (or str) → unwrap to scalar, fall through to 1D path
        #                       (Phase 13.32 backward compat, byte-identical)
        #   length 2          → 2D row × col grid (NEW)
        #   length 3          → 3D via figID multi-figure (NEW)
        #   length 4+         → NotImplementedError via _normalize_facet_args
        # =====================================================================
        if isinstance(facet_by, list):
            _facet_by_bins_raw = plot_kwargs.get('facet_by_bins')
            _facet_by_quantiles_raw = plot_kwargs.get('facet_by_quantiles')
            facet_list, bins_list, quantiles_list = _normalize_facet_args(
                facet_by, _facet_by_bins_raw, _facet_by_quantiles_raw)
            
            # Validate share_x / share_y
            _validate_share_axis_value(share_x, 'share_x')
            _validate_share_axis_value(share_y, 'share_y')
            
            # Phase 13.41.DF v1.6: pop outer-only kwargs that conflict with
            # inner call signatures or N-D dispatch semantics. User-supplied
            # range/x_range stay in plot_kwargs and are reconciled inside
            # _dispatch_inner_per_cell via user_range / user_x_range pop.
            plot_kwargs.pop('ncols', None)
            plot_kwargs.pop('sharex', None)
            plot_kwargs.pop('sharey', None)
            plot_kwargs.pop('facet', None)
            # auto_title: scatter doesn't accept it (drawer.py:1198), so always
            # pop and re-add per plot_kind inside _dispatch_inner_per_cell.
            # Phase 13.41 FIX1 (Sonnet54 P2): capture user's choice; default
            # False matches the DFDraw.hist/profile defaults. v1.6 hardcoded
            # False unconditionally — user's auto_title=True was silently dropped.
            _user_auto_title = plot_kwargs.pop('auto_title', False)
            
            # Phase 13.93 Stage A: consume Figure-only presentation controls
            # before any per-cell renderer is invoked. In particular, these
            # options must never leak through to ax.scatter/ax.hist.
            _nd_options = {
                key: plot_kwargs.pop(key, None)
                for key in _ND_FACET_PRESENTATION_KWARGS
            }
            _order = _nd_options['facet_order']
            if _order is not None:
                if not isinstance(_order, dict) or any(
                    key not in facet_list for key in _order
                ):
                    raise ValueError(
                        f"facet_order must map names from facet_by={facet_list!r} "
                        "to ordered category lists")
                for dim, ordered in _order.items():
                    dim_i = facet_list.index(dim)
                    _resolve_facet_values(
                        df, dim, bins_list[dim_i], quantiles_list[dim_i],
                        facet_order=ordered)
            if _nd_options['facet_labels'] not in (None, 'outer'):
                raise ValueError("facet_labels must be 'outer' or None")
            for _label_key in ('shared_xlabel', 'shared_ylabel'):
                _label = _nd_options[_label_key]
                if not (isinstance(_label, (bool, str)) or _label is None):
                    raise ValueError(f"{_label_key} must be bool, str, or None")
            _margins = _nd_options['figure_margins']
            if _margins is not None:
                if (not isinstance(_margins, (list, tuple)) or len(_margins) != 4
                        or not all(isinstance(v, (int, float)) and np.isfinite(v)
                                   for v in _margins)
                        or not (0 <= _margins[0] < _margins[1] <= 1)
                        or not (0 <= _margins[3] < _margins[2] <= 1)):
                    raise ValueError("figure_margins must be [left, right, top, bottom] in [0,1]")
            _spacing = _nd_options['subplot_spacing']
            if _spacing is not None:
                if (not isinstance(_spacing, (list, tuple)) or len(_spacing) != 2
                        or not all(isinstance(v, (int, float)) and np.isfinite(v)
                                   and v >= 0 for v in _spacing)):
                    raise ValueError("subplot_spacing must be [wspace, hspace] >= 0")

            # Stage B: the selected full-Figure domain owns categorical
            # colors, even when individual facets contain just one class.
            _display = _nd_options['color_display']
            _maximum = _nd_options['max_legend_categories']
            if _display is None and _maximum is not None:
                raise ValueError('max_legend_categories requires color_display')
            if _display is not None:
                if plot_kind != 'scatter':
                    raise ValueError('color_display/max_legend_categories require scatter')
                if group_by is not None:
                    # The grouped scatter renderer owns a separate group color
                    # cycle; an independent color= legend would be untruthful.
                    raise ValueError(
                        'color_display with group_by scatter is unsupported: '
                        'a Figure-global color-to-point owner is required')
                _color_plan = _plan_nd_scatter_color_display(
                    df, color=plot_kwargs.get('color'),
                    marker=plot_kwargs.get('marker'),
                    color_display=_display,
                    max_legend_categories=8 if _maximum is None else _maximum,
                    cmap=plot_kwargs.get('cmap'), draw_kwargs=plot_kwargs)
                if _color_plan is not None:
                    plot_kwargs['_nd_color_plan'] = _color_plan

            _outer_names_116 = False
            # PHASE_13_94: bind physical group identity once on the
            # selected/sampled Figure domain. Do not modify scalar N-D paths.
            if plot_kind == 'profile' and isinstance(y_expr, list):
                # Group classification was resolved by the common Figure
                # scope owner above. Under explicit facet scope, pass each
                # cell its original group_by_bins/quantiles to resolve locally.
                # One logical Figure has one channel assignment, even when
                # missing groups change the contents of individual cells.
                plot_kwargs['_nd94_channel_assignment'] = (
                    self._resolve_vector_channel_assignment(
                        n_vector=len(y_expr), group_by=group_by,
                        group_style=plot_kwargs.get('group_style', 'color'),
                        vector_style=plot_kwargs.get('vector_style'),
                        quantiles=quantiles, quantile_mode=quantile_mode,
                        quantile_style=plot_kwargs.get('quantile_style'),
                    )
                )
                # New 13.94 path only: keep dense 3×5 reports readable
                # without adding any public keyword or altering scalar facets.
                if _nd_options['facet_labels'] is None:
                    _nd_options['facet_labels'] = 'outer'
                    # PHASE_13_116_DF D116-02 (decision 2): these default
                    # outer headings name the facet variable, as the
                    # scalar grid does ("occ=(2.0, 4.0]"); an explicit
                    # facet_labels='outer' keeps the value-only headings.
                    _outer_names_116 = True
                if _nd_options['shared_xlabel'] is None:
                    _nd_options['shared_xlabel'] = True
                if _nd_options['shared_ylabel'] is None:
                    _nd_options['shared_ylabel'] = True

            n_dims = len(facet_list)
            if n_dims == 3 and _requested_figsize is not None:
                raise ValueError('figsize for three-dimensional faceting is not supported')
            # PHASE_13_97_DF v0.2: only a 2-D Figure consumes style/default
            # formatting.  Omitted controls do not activate unsupported 1-D/3-D
            # paths even when a global style requests compact labels.
            _facet_label_spec = None
            if n_dims == 2:
                _facet_label_raw = (
                    get_style_value('facet.label_format', None)
                    if facet_label_format is _FACET_LABEL_FORMAT_UNSET
                    else facet_label_format
                )
                _facet_label_spec = normalize_facet_label_format(_facet_label_raw)
                validate_facet_label_dimensions(_facet_label_spec, facet_list)
            elif facet_label_format is not _FACET_LABEL_FORMAT_UNSET:
                _facet_label_explicit = normalize_facet_label_format(facet_label_format)
                validate_facet_label_dimensions(_facet_label_explicit, facet_list)
                if not facet_label_format_is_legacy(_facet_label_explicit):
                    raise ValueError(
                        "facet_label_format non-legacy formatting requires "
                        "exactly two facet dimensions")
            if n_dims == 1:
                if any(_nd_options[k] is not None for k in
                       ('color_display', 'max_legend_categories', 'facet_order')):
                    raise ValueError('1-D facet does not support scatter-only or facet_order controls')
                _one_dim_options = {
                    key: value for key, value in _nd_options.items()
                    if key not in ('color_display', 'max_legend_categories', 'facet_order')
                    and value is not None
                }
                # List of length 1 — unwrap and fall through to scalar 1-D.
                facet_by = facet_list[0]
                # Update plot_kwargs to also unwrap bins/quantiles to scalar/list
                if bins_list[0] is not None:
                    plot_kwargs['facet_by_bins'] = bins_list[0]
                if quantiles_list[0] is not None:
                    plot_kwargs['facet_by_quantiles'] = quantiles_list[0]
                # Restore auto_title for 1D fall-through (1D path expects it in kwargs)
                if _user_auto_title:
                    plot_kwargs['auto_title'] = _user_auto_title
                # Fall through to existing 1D logic
            elif n_dims == 2:
                # Pop bins/quantiles from plot_kwargs (now in lists)
                plot_kwargs.pop('facet_by_bins', None)
                plot_kwargs.pop('facet_by_quantiles', None)
                return self._dispatch_2d_facet(
                    df, x_expr, y_expr, facet_list, bins_list, quantiles_list,
                    plot_kind, share_x=share_x, share_y=share_y,
                    title=title, group_by=group_by, top_k=top_k,
                    quantiles=quantiles, quantile_mode=quantile_mode,
                    # Keep the physical grouping coordinate distinct from the
                    # private column used to store globally classified bins.
                    # PHASE_13_112_DF F-12: the legend title uses the alias
                    # title of the grouping variable, as every other group
                    # legend title does (D-2); the auto title is unchanged.
                    _nd98_group_display_name=(
                        (self._get_label(group_display_name) or group_display_name)
                        if global_scope else None),
                    _nd98_group_is_binned=_nd98_group_is_binned,
                    _lock_x_range=None, _lock_y_range=None,
                    _user_auto_title=_user_auto_title,
                    facet_label_format=_facet_label_spec,
                    _facet_legend_spec=_facet_legend_spec,
                    figsize=_requested_figsize,
                    _outer_names=_outer_names_116,
                    **_nd_options, **plot_kwargs)
            elif n_dims == 3:
                # 3D: loop over figID dimension, dispatch 2D per figID
                plot_kwargs.pop('facet_by_bins', None)
                plot_kwargs.pop('facet_by_quantiles', None)
                return self._dispatch_3d_facet(
                    df, x_expr, y_expr, facet_list, bins_list, quantiles_list,
                    plot_kind, share_x=share_x, share_y=share_y,
                    share_across_figures=share_across_figures,
                    title=title, group_by=group_by, top_k=top_k,
                    quantiles=quantiles, quantile_mode=quantile_mode,
                    _user_auto_title=_user_auto_title,
                    # PHASE_13_107_DF: each 3-D page is a 2-D facet Figure
                    # and owns its legend request (before, it was dropped).
                    _facet_legend_spec=_facet_legend_spec,
                    **_nd_options, **plot_kwargs)
        # =====================================================================
        # End Phase 13.41 N-D branch — existing 1D code follows unchanged
        # =====================================================================
        
        global_1d_groups = plot_kwargs.pop('_nd95_global_groups', None)
        # ---- Validate facet_by ---------------------------------------------
        # Phase 13.31.DF v1.0 (AD-78): facet_by is a tagged union — either a
        # channel-name enum value (Phase 13.27 Commit 1 semantics, preserved)
        # OR a DataFrame column name (new direct facet-by-column path).
        #
        # Disambiguation (deterministic, channel-enum and df.columns are
        # disjoint by construction):
        #   1. None              → no faceting (handled by caller, not here)
        #   2. channel-name enum → existing path
        #   3. df column name    → NEW column-name path
        #   4. else              → ValueError citing BOTH interpretations
        #
        # The Phase 13.30 _PROFILE_COLUMN_REFERENCES tuple deliberately does
        # NOT include facet_by (Sonnet P1, AD-78 cross-review): listing it
        # there would cause validate_column_references() to reject every
        # valid channel-name value (e.g. facet_by="group_by") because the
        # string "group_by" is not a column. Validation lives here instead.
        _facet_mode = None  # 'channel' | 'column'
        # Phase 13.32.DF FIX1 BUG-001: save the original facet_by string at
        # function entry, BEFORE any rebinding can happen at line 2524
        # (column-mode binning replaces facet_by with '__dfdraw_facet_bin__').
        # _facet_display_name is used in subplot titles (line 2703), stats
        # dict (line 2720), and the auto_title suptitle block (BUG-002 fix).
        # It must be defined for ALL facet modes (channel + column) since
        # those code paths run unconditionally. Placement at function entry
        # rather than inside the column-mode branch closes the v1.5 scoping
        # gap (Sonet51 + Sonnet52_R1 P1 catch).
        _facet_display_name = facet_by
        if facet_by in self._VALID_FACET_BY_VALUES_COMMIT1:
            _facet_mode = 'channel'
        elif (df is not None
              and isinstance(facet_by, str)
              and facet_by
              and facet_by in df.columns):
            _facet_mode = 'column'
            # Phase 13.38.DF (BUG-017): float facet_by column + no bins +
            # high cardinality → memory hang/OOM. Mirrors BUG-012 (hist,
            # Phase 13.35) and BUG-015 (profile, Phase 13.37). Fires BEFORE
            # the unique() enumeration below so users get a clear error
            # instead of an unhelpful crash. facet_by_bins/_quantiles are
            # passed via **plot_kwargs (not direct named params on this
            # method). Limitation: expression-string facet_by="z/250." is
            # NOT in df.columns → this branch is not entered → guard is
            # skipped (same gap as Phase 13.35/13.37; deferred to df.eval()
            # path phase).
            _facet_col = df[facet_by]
            _fbb = plot_kwargs.get('facet_by_bins', None)
            _fbq = plot_kwargs.get('facet_by_quantiles', None)
            if (_facet_col.dtype.kind == 'f'
                    and _fbb is None
                    and _fbq is None
                    and _facet_col.nunique() > 20):
                raise ValueError(
                    f"facet_by={facet_by!r} is a float column with "
                    f"{_facet_col.nunique()} unique values. "
                    f"Add facet_by_bins=N or facet_by_quantiles=N to bin it. "
                    f"Example: facet_by_bins=9 or facet_by_quantiles=5."
                )
        else:
            # Defer 'selection_delta' / 'weights_delta' to Commit 2
            if facet_by in ('selection_delta', 'weights_delta'):
                raise NotImplementedError(
                    f"facet_by={facet_by!r} is reserved for Phase 13.27 Commit 2 "
                    f"(selection_vector + weights_vector). Currently supported: "
                    f"channel names {self._VALID_FACET_BY_VALUES_COMMIT1} "
                    f"or DataFrame column names."
                )
            # Build a clear error message mentioning BOTH interpretations
            cols = list(df.columns) if df is not None else []
            if len(cols) > 10:
                cols_preview = ", ".join(repr(c) for c in cols[:10]) + f", ... ({len(cols)} total)"
            else:
                cols_preview = ", ".join(repr(c) for c in cols)
            raise ValueError(
                f"facet_by={facet_by!r} is neither a recognized channel name "
                f"nor a DataFrame column. "
                f"Valid channel names: {self._VALID_FACET_BY_VALUES_COMMIT1}. "
                f"Available columns: [{cols_preview}]."
            )

        # ---- Determine groups (subplot keys) -------------------------------
        if facet_by == 'group_by':
            # PHASE_13_86 Stage A v1.1 / B-2: legacy ``facet=True`` is
            # normalized by the typed methods to facet_by='group_by'.
            # facet_by_bins/facet_by_quantiles are outer facet-layout controls,
            # not matplotlib/per-cell kwargs.  The legacy route previously let
            # them leak into the cell renderer where matplotlib raised
            # ``unexpected keyword argument 'facet_by_bins'``.  Consume them
            # here before dispatching any cell; explicit column faceting keeps
            # its dedicated handling below.
            plot_kwargs.pop('facet_by_bins', None)
            plot_kwargs.pop('facet_by_quantiles', None)
            if group_by is None:
                raise ValueError(
                    "facet_by='group_by' requires group_by= parameter to be set"
                )
            # Phase 13.32.DF Sub-fix 1 (v1.2 C1, FIX 1 from v1.0 panel): apply
            # group_by_bins/_quantiles AT DISPATCH LEVEL before group enumeration.
            # Without this, dispatch saw the raw column's unique values (e.g.
            # 60 driftM_bin25 levels) and hit the 16-cap before binning had a
            # chance to collapse them to 5.
            #
            # CRITICAL: also pop group_by/group_by_bins/group_by_quantiles from
            # plot_kwargs to prevent per-subplot draw_profile recursion from
            # re-binning the already-filtered slice (which would create N×N
            # spurious sub-groups inside each subplot — the FIX 1 P1 from
            # Sonet51/Claude48/GPT1 v1.0 review).
            _gby_bins = plot_kwargs.pop('group_by_bins', None)
            _gby_quantiles = plot_kwargs.pop('group_by_quantiles', None)
            _effective_df = df
            _effective_group_col = group_by
            if _gby_bins is not None or _gby_quantiles is not None:
                # Phase 13.57.DF AF-3 guard (dispatch-level twin of the
                # plots/profile.py site): clean error instead of numpy
                # DTypePromotionError on non-numeric binning subjects.
                if df[group_by].dtype.kind not in 'biufmM':
                    _bk = ('group_by_bins' if _gby_bins is not None
                           else 'group_by_quantiles')
                    raise ValueError(
                        f"group_by='{group_by}' has dtype "
                        f"{df[group_by].dtype} — numeric binning ({_bk}=) "
                        f"is not applicable to a non-numeric column. Drop "
                        f"{_bk}= to group on the discrete values instead "
                        f"(dfdraw Phase 13.57.DF AF-3 guard)."
                    )
                _effective_df = df.copy()
                if df[group_by].dtype == np.float16:
                    _effective_df[group_by] = _effective_df[group_by].astype(np.float32)
                if _gby_bins is not None:
                    intervals = pd.cut(_effective_df[group_by], bins=_gby_bins)
                else:
                    intervals = pd.qcut(
                        _effective_df[group_by], q=_gby_quantiles, duplicates='drop'
                    )
                # Phase 13.32.DF v1.2 P2 (collision-safe): __dfdraw_*__ sentinel
                # name avoids collision with any user column.
                _effective_df['__dfdraw_group_bin__'] = map_interval_labels(intervals)
                _effective_group_col = '__dfdraw_group_bin__'

            # Pop group_by too — facet_by='group_by' means the facet IS the
            # group_by; per-subplot calls must not re-introduce an inner overlay.
            plot_kwargs.pop('group_by', None)
            # Replace df + group_by for the rest of dispatch:
            df = _effective_df
            group_by = _effective_group_col

            groups = list(df[group_by].unique())
            if top_k is not None and len(groups) > top_k:
                counts = df[group_by].value_counts()
                groups = counts.head(top_k).index.tolist()

        elif facet_by == 'vector':
            if not isinstance(y_expr, list):
                raise ValueError(
                    "facet_by='vector' requires a list-valued y expression "
                    f"(got scalar y_expr={y_expr!r})"
                )
            groups = list(y_expr)

        elif facet_by == 'quantiles':
            if quantile_mode != 'discrete':
                raise ValueError(
                    "facet_by='quantiles' requires quantile_mode='discrete' "
                    f"(got quantile_mode={quantile_mode!r})"
                )
            if quantiles is None or len(quantiles) == 0:
                raise ValueError(
                    "facet_by='quantiles' requires quantiles= parameter "
                    "with at least one value"
                )
            groups = list(quantiles)

        elif _facet_mode == 'column':
            # Phase 13.31.DF (AD-78): column-name facet — one subplot per
            # unique value of df[facet_by]. NaN values are dropped (they
            # represent unobserved combinations of the faceting dimension).
            # Sorted ascending for deterministic subplot ordering; user can
            # override behaviour via sort_groups= (existing Phase 13.12 kwarg
            # on profile() — not consumed at this dispatch level, applies
            # inside each subplot's group_by).
            #
            # Phase 13.32.DF Sub-fix 3 (AD-79, v1.2 §3.3): apply facet_by_bins
            # / facet_by_quantiles AT DISPATCH LEVEL when the facet column is
            # a float-typed column. Pop them from plot_kwargs so per-subplot
            # recursion does not re-bin. Validation that they are mutually
            # exclusive + require column-mode facet_by happens at the plot
            # method entry point (_validate_facet_by_binning helper).
            _fby_bins = plot_kwargs.pop('facet_by_bins', None)
            _fby_quantiles = plot_kwargs.pop('facet_by_quantiles', None)
            _effective_df = df
            _effective_facet_col = facet_by
            if _fby_bins is not None or _fby_quantiles is not None:
                # Phase 13.57.DF AF-3 guard (facet twin).
                if df[facet_by].dtype.kind not in 'biufmM':
                    _bk = ('facet_by_bins' if _fby_bins is not None
                           else 'facet_by_quantiles')
                    raise ValueError(
                        f"facet_by='{facet_by}' has dtype "
                        f"{df[facet_by].dtype} — numeric binning ({_bk}=) "
                        f"is not applicable to a non-numeric column. Drop "
                        f"{_bk}= to facet on the discrete values instead "
                        f"(dfdraw Phase 13.57.DF AF-3 guard)."
                    )
                _effective_df = df.copy()
                if df[facet_by].dtype == np.float16:
                    _effective_df[facet_by] = _effective_df[facet_by].astype(np.float32)
                if _fby_bins is not None:
                    intervals = pd.cut(_effective_df[facet_by], bins=_fby_bins)
                else:
                    intervals = pd.qcut(
                        _effective_df[facet_by], q=_fby_quantiles, duplicates='drop'
                    )
                _effective_df['__dfdraw_facet_bin__'] = map_interval_labels(intervals)
                _effective_facet_col = '__dfdraw_facet_bin__'
                # PHASE_13_118_DF S3b-2: the exact edges of every facet bin,
                # by its cell name, for the numeric axis of the summary_fit
                # figure (never re-read from the rounded names).
                _sf_cell_edges = {
                    str(_name): (float(_iv.left), float(_iv.right))
                    for _iv, _name in interval_labels(
                        intervals.cat.categories).items()}
            # Replace df + facet_by for the rest of dispatch:
            df = _effective_df
            facet_by = _effective_facet_col

            # Phase 13.32.DF FIX1 BUG-003: numeric sort using _interval_sort_key
            # (already in profile.py). Without this, string labels produced by
            # _format_interval_label sort lexicographically: "12.0-16.0" <
            # "4.0-8.0" because "1" < "4". _interval_sort_key extracts the
            # numeric left boundary for correct ordering. _fby_bins and
            # _fby_quantiles are set at lines 2506-2507 (same scope, in range).
            if _fby_bins is not None or _fby_quantiles is not None:
                groups = sorted(
                    df[facet_by].dropna().unique().tolist(),
                    key=_interval_sort_key
                )
            else:
                groups = _resolve_facet_values(df, facet_by)
            if top_k is not None and len(groups) > top_k:
                counts = df[facet_by].value_counts()
                groups = counts.head(top_k).index.tolist()

        else:
            # Unreachable due to validation above
            raise ValueError(f"Unhandled facet_by={facet_by!r}")

        n_groups = len(groups)
        if n_groups == 0:
            raise ValueError(f"No groups found for facet_by={facet_by!r}")

        # ---- Capacity check (channels.cycles.facet_max) --------------------
        facet_max = get_style_value("channels.cycles.facet_max", 16)
        if n_groups > facet_max:
            overflow_mode = get_style_value("channels.overflow", "error")
            msg = (
                f"facet_by={facet_by!r} produces {n_groups} subplots, exceeding "
                f"channels.cycles.facet_max={facet_max}. Reduce cardinality, "
                f"set top_k=, or increase channels.cycles.facet_max."
            )
            if overflow_mode == "warn":
                import warnings
                warnings.warn(msg, UserWarning, stacklevel=2)
                # Truncate to facet_max
                groups = groups[:facet_max]
                n_groups = facet_max
            else:
                raise ValueError(msg)

        # ---- Create subplot grid -------------------------------------------
        if ncols is None:
            ncols = min(3, n_groups)
        nrows = int(np.ceil(n_groups / ncols))
        base_size = get_style_value("figure.figsize", (8, 6))
        figsize = (tuple(_requested_figsize) if _requested_figsize is not None
                   else (base_size[0] / 1.5 * ncols,
                         base_size[1] / 1.5 * nrows))

        # ----------------------------------------------------------------
        # Phase 13.50.DF step 5 — summary_fit.placement GridSpec pre-planning
        # ----------------------------------------------------------------
        # If the user requested placement='pad' or 'subfigure', we MUST
        # reserve a GridSpec slot here BEFORE plt.subplots is called.
        # GridSpec is immutable post-creation (v2.3 panel P1-A); there is
        # no post-hoc way to insert a row/column into an existing GridSpec.
        # For placement='figure' (default) or no summary_fit kwarg, the
        # path below is unchanged. Pre-planning peeks at the spec via the
        # normalizer; any ValueError from a bad spec re-fires downstream at
        # _maybe_attach_summary_fit time, where it produces the user-facing
        # error.
        #
        # FIX2 of step 5: use .pop() (not .get()) so summary_fit is CONSUMED
        # at the dispatcher level. Leaving it in plot_kwargs leaks the kwarg
        # through to the per-subplot renderer (draw_profile / draw_hist /
        # draw_scatter), which forwards via **kwargs to matplotlib —
        # Line2D.set() then raises "unexpected keyword argument 'summary_fit'".
        # The outer hist/scatter/profile method still has summary_fit in scope
        # (it's a named param there), so _maybe_attach_summary_fit gets it
        # via the explicit call-site forwarding, NOT via plot_kwargs.
        _sf_kwarg = plot_kwargs.pop('summary_fit', None)
        _sf_placement = 'figure'  # default — preserves Phase 13.43 behavior
        _sf_pad_location = 'bottom'  # default per v2.5 §3.5
        _sf_pad_size = 0.25  # default per v2.5 §3.5
        if _sf_kwarg is not None:
            try:
                from .plots._summary_fit import _normalize_summary_fit_spec
                _sf_canonical = _normalize_summary_fit_spec(_sf_kwarg)
                _sf_placement = _sf_canonical['placement']
                # Phase 13.50.DF step 7c — read placement sub-keys for the
                # GridSpec geometry below. Defaults are baked in the
                # canonical dict; only 'pad' placement consumes them
                # (subfigure uses inset_bbox in step 7d).
                _sf_pad_location = _sf_canonical['pad_location']
                _sf_pad_size = _sf_canonical['pad_size']
            except ValueError:
                _sf_placement = 'figure'  # bad spec: re-fires at attach time

        if _sf_placement == 'pad':
            # Phase 13.50.DF step 7c — GridSpec geometry now honors
            # pad_location ('bottom'|'right'|'top'|'left') and pad_size
            # (fraction of total figure dimension). Each location adds an
            # extra row or column; the per-cell ratio for the pad cell is
            # computed so the pad takes pad_size of the figure dimension.
            #
            # Formula: with n_main_units main cells (= nrows for top/bottom,
            # = ncols for left/right) each at unit ratio 1.0, the pad ratio
            # is  pad_size * n_main_units / (1 - pad_size)  so total ratios
            # sum to  n_main_units / (1 - pad_size)  and the pad fraction
            # equals pad_size as advertised.
            if _sf_pad_location in ('bottom', 'top'):
                n_main_units = nrows
                _pad_ratio = (_sf_pad_size * n_main_units
                              / max(1.0 - _sf_pad_size, 1e-6))
                gs_nrows, gs_ncols = nrows + 1, ncols
                _augmented_figsize = (
                    figsize[0],
                    figsize[1] / max(1.0 - _sf_pad_size, 1e-6),
                )
                if _sf_pad_location == 'bottom':
                    height_ratios = [1.0] * nrows + [_pad_ratio]
                    _main_row_offset, _pad_row_index = 0, nrows
                else:  # top
                    height_ratios = [_pad_ratio] + [1.0] * nrows
                    _main_row_offset, _pad_row_index = 1, 0
                width_ratios = None
                _main_col_offset = 0
                _pad_col_index = slice(0, ncols)  # full width
                _pad_row_slice = _pad_row_index
            else:  # 'right' or 'left'
                n_main_units = ncols
                _pad_ratio = (_sf_pad_size * n_main_units
                              / max(1.0 - _sf_pad_size, 1e-6))
                gs_nrows, gs_ncols = nrows, ncols + 1
                _augmented_figsize = (
                    figsize[0] / max(1.0 - _sf_pad_size, 1e-6),
                    figsize[1],
                )
                if _sf_pad_location == 'right':
                    width_ratios = [1.0] * ncols + [_pad_ratio]
                    _main_col_offset, _pad_col_index = 0, ncols
                else:  # left
                    width_ratios = [_pad_ratio] + [1.0] * ncols
                    _main_col_offset, _pad_col_index = 1, 0
                height_ratios = None
                _main_row_offset = 0
                _pad_row_slice = slice(0, nrows)  # full height

            fig = plt.figure(figsize=_augmented_figsize)
            _gs_kwargs = {}
            if height_ratios is not None:
                _gs_kwargs['height_ratios'] = height_ratios
            if width_ratios is not None:
                _gs_kwargs['width_ratios'] = width_ratios
            _gs = fig.add_gridspec(gs_nrows, gs_ncols, **_gs_kwargs)
            axes = np.empty((nrows, ncols), dtype=object)
            # Build main-plot axes with sharex/sharey relationships matching
            # the plt.subplots() default behavior, indexing into the main
            # rectangle of the GridSpec (offset by location).
            _ref_ax = None
            for _i in range(nrows):
                for _j in range(ncols):
                    _kw = {}
                    if _ref_ax is not None:
                        if sharex:
                            _kw['sharex'] = _ref_ax
                        if sharey:
                            _kw['sharey'] = _ref_ax
                    _new_ax = fig.add_subplot(
                        _gs[_main_row_offset + _i, _main_col_offset + _j],
                        **_kw,
                    )
                    if _ref_ax is None:
                        _ref_ax = _new_ax
                    axes[_i, _j] = _new_ax
            # Build the pad SubplotSpec slice. For bottom/top the pad is a
            # full-width row slice; for right/left it is a full-height
            # column slice. Indexing into _gs returns a SubplotSpec; the
            # slot renderer then either adds an axes there (placement=
            # 'pad') or creates a SubFigure (placement='subfigure').
            if _sf_pad_location in ('bottom', 'top'):
                _pad_slot = _gs[_pad_row_slice, :]
            else:
                _pad_slot = _gs[:, _pad_col_index]
            # Stash the reserved SubplotSpec + placement mode on the fig.
            # _maybe_attach_summary_fit reads this attribute to route to
            # the in-slot rendering helper instead of creating a new fig.
            fig._dfdraw_summary_fit_slot = (_pad_slot, _sf_placement)
        elif _sf_placement == 'subfigure':
            # Phase 13.50.DF step 7d — placement='subfigure' DOES NOT
            # pre-plan a GridSpec slot. Per v2.5 §3.5 + P2-NEW-3, the
            # subfigure mode adds per-panel Axes.inset_axes() in the
            # attach phase, with each inset showing ONLY that panel's
            # fits. No extra row/column is reserved; insets sit inside
            # the existing facet axes. The marker below lets the attach
            # phase distinguish "subfigure mode requested" from the
            # default 'figure' path that creates a separate Figure.
            fig, axes = plt.subplots(
                nrows, ncols, figsize=figsize,
                sharex=sharex, sharey=sharey, squeeze=False
            )
            fig._dfdraw_summary_fit_per_panel = True
        else:
            # Original path (placement='figure' or no summary_fit) — unchanged.
            fig, axes = plt.subplots(
                nrows, ncols, figsize=figsize,
                sharex=sharex, sharey=sharey, squeeze=False
            )
        axes_flat = axes.flatten()
        # Hide unused subplots
        for idx in range(n_groups, len(axes_flat)):
            axes_flat[idx].set_visible(False)

        # ---- Per-subplot recursion -----------------------------------------
        # Dispatch based on plot_kind. Commit 1: profile only.
        # Phase 13.32.DF Sub-fix 3 (AD-79, v1.2 §3.3): full multi-kind dispatch.
        # Phase 13.27 Commit 1 only routed 'profile'; v1.2 scope extends to
        # all plot kinds. Each plot has a different signature, so the
        # per-subplot call must be branched. Deferred imports (function-level)
        # avoid any circular-import risk from drawer ↔ plots.*.
        if plot_kind == 'profile':
            from .plots.profile import draw_profile
            plot_fn = draw_profile
        elif plot_kind == 'hist':
            from .plots.histogram import draw_hist
            plot_fn = draw_hist
        elif plot_kind == 'hist2d':
            from .plots.histogram import draw_hist2d
            plot_fn = draw_hist2d
        elif plot_kind == 'scatter':
            from .plots.scatter import draw_scatter
            plot_fn = draw_scatter
        elif plot_kind == 'overlay':
            # PHASE_13_106 C1: the cell owner is the existing overlay engine,
            # called once per facet cell (see _faceted_overlay).
            plot_fn = None
            _overlay_layers = plot_kwargs.pop('_overlay_layers')
        else:
            raise NotImplementedError(
                f"plot_kind={plot_kind!r} not supported. "
                f"Valid: 'profile', 'hist', 'hist2d', 'scatter'."
            )

        all_stats: Dict[str, Any] = {}
        # BUG-A: resolved ONCE for the whole figure on the first
        # vector-active facet cell, then reused by every panel.
        _facet_resolved_channels = None
        for ax_i, group_value in zip(axes_flat[:n_groups], groups):
            # Phase 13.50.DF step 7d — stash the facet key on the axes so the
            # post-dispatch per-panel inset renderer (placement='subfigure')
            # can slice stats_fit by panel. group_value is the per-panel
            # discriminator: for facet_by='group_by'/'column' it's the
            # filter value, for 'vector' it's the y-expression, for
            # 'quantiles' it's the quantile tuple. The attach phase matches
            # this against stats_fit's keys.
            ax_i._dfdraw_facet_key = group_value
            # Filter / specialize per facet_by mode
            if facet_by == 'group_by':
                subplot_df = df[df[group_by] == group_value]
                subplot_y = y_expr
                subplot_quantiles = quantiles
            elif facet_by == 'vector':
                subplot_df = df
                subplot_y = group_value  # one element of y_expr list
                subplot_quantiles = quantiles
            elif facet_by == 'quantiles':
                subplot_df = df
                subplot_y = y_expr
                subplot_quantiles = [group_value]  # one quantile per subplot
            elif _facet_mode == 'column':
                # Phase 13.31.DF (AD-78): column-name facet — filter via
                # boolean mask, same pattern as 'group_by' channel mode. NB:
                # mask comparison handles numeric AND string dtypes uniformly
                # (no string-quoting concern that would arise if we extended
                # the selection string instead — Sonnet implementation note).
                subplot_df = df[df[facet_by] == group_value]
                subplot_y = y_expr
                subplot_quantiles = quantiles

            # Strip kwargs that are facet-coordinator-only (don't forward)
            # AD-68: ax provided per-subplot; selection already applied at top
            forwarded = dict(plot_kwargs)
            # PHASE_13_90_DF: faceted rendering has one layout owner.
            # Per-panel renderers must not run whole-figure layout; the facet
            # coordinator performs the single final layout pass.
            forwarded['_suppress_layout'] = True
            forwarded.pop('ax', None)
            forwarded.pop('selection', None)
            forwarded.pop('save', None)
            # auto_title: per §5.4, suptitle on figure level; subplot title is
            # the facet value. Suppress per-subplot auto_title — but ONLY on
            # plot kinds whose draw_* signature accepts auto_title. draw_scatter
            # does NOT have auto_title; setting it would leak through **kwargs
            # to ax.scatter() and raise AttributeError (Phase 13.32 FIX1 from
            # the column-mode scatter test).
            if plot_kind != 'scatter':
                forwarded['auto_title'] = False

            # PHASE_13_86 Stage B-d: facet_by='vector' lowers one expression
            # component to each panel before the normal scalar label-resolution
            # block is reached. Resolve metadata while the original duck-typed
            # data source is still available. Profile components label y;
            # PHASE_13_91 histogram components label x. Explicit labels remain
            # authoritative.
            if facet_by == 'vector':
                if plot_kind == 'profile':
                    if forwarded.get('xlabel') is None:
                        _facet_xlabel = self._get_label(str(x_expr))
                        if _facet_xlabel is not None:
                            forwarded['xlabel'] = _facet_xlabel
                    if forwarded.get('ylabel') is None:
                        _facet_ylabel = self._get_label(str(subplot_y))
                        if _facet_ylabel is not None:
                            forwarded['ylabel'] = _facet_ylabel
                elif plot_kind == 'hist' and forwarded.get('xlabel') is None:
                    _facet_xlabel = self._get_label(str(subplot_y))
                    if _facet_xlabel is not None:
                        forwarded['xlabel'] = _facet_xlabel

            # BUG-A/BUG-B: vector controls are coordinator-level inputs for a
            # faceted profile. Pull them out of `forwarded` so they reach the
            # public profile()/_draw_vector owner rather than the low-level
            # plot_fn, and so channel resolution happens ONCE (see
            # _facet_resolved_channels computed before this loop).
            _cell_selection_vector = forwarded.pop('selection_vector', None)
            _cell_weights_vector = forwarded.pop('weights_vector', None)
            _cell_selection_labels = forwarded.pop('selection_labels', None)
            _cell_weights_labels = forwarded.pop('weights_labels', None)
            _cell_selection_categorical = forwarded.pop('selection_categorical', False)
            _cell_weights_categorical = forwarded.pop('weights_categorical', False)
            _cell_vector_compose = forwarded.pop('vector_compose', 'inner')
            _cell_delta_facet = forwarded.pop('delta_facet', None)
            # _dispatch_faceted_render uses the low-level name x_range; the
            # public profile() owner names the same input `range`. Keep the
            # low-level kwarg on ordinary facet calls; translate it only on the
            # vector-aware delegation path.
            _cell_profile_range = forwarded.get('x_range', None)
            _cell_hist_range = forwarded.get('range', None)
            _b5_hist_cell = (
                plot_kind == 'hist' and _facet_mode == 'column'
                and isinstance(subplot_y, list) and len(subplot_y) >= 2
            )
            _b5_cell_strategy = None
            if _b5_hist_cell:
                # Histogram edges are statistical, not an axis-sharing
                # setting. Materialize a shared edge array per facet cell;
                # this also keeps EMPTY branch histograms on the requested
                # explicit edges instead of their legacy (0,1) fallback.
                from .plots._autorange import resolve_range_1d
                _parts = []
                _weights_spec = forwarded.get('weights')
                _weight_mask = None
                if _weights_spec is not None:
                    from .plots.profile import _eval_weights
                    _weight_mask = np.isfinite(
                        _eval_weights(subplot_df, _weights_spec))
                for _expr_name in subplot_y:
                    _values = subplot_df[_expr_name].to_numpy(dtype=float)
                    _valid = np.isfinite(_values)
                    if _weight_mask is not None:
                        _valid &= _weight_mask
                    _parts.append(_values[_valid])
                _common_values = np.concatenate(_parts)
                _user_bins = forwarded.get('bins', None)
                if _user_bins is None:
                    _user_bins = get_style_value('hist.bins', 50)
                if (isinstance(_user_bins, (list, tuple, np.ndarray))
                        and np.asarray(_user_bins).ndim == 1):
                    # Explicit edges dominate range=, matching numpy.histogram.
                    _shared_edges = np.asarray(_user_bins, dtype=float)
                    _cell_hist_range = (float(_shared_edges[0]),
                                        float(_shared_edges[-1]))
                    _b5_cell_strategy = 'explicit'
                else:
                    if _cell_hist_range is None or isinstance(_cell_hist_range, str):
                        if len(_common_values):
                            _cell_hist_range, _b5_cell_strategy = resolve_range_1d(
                                _cell_hist_range, _common_values,
                                style_strategy=get_style_value('autorange.strategy', 'hybrid'),
                                style_k_robust=get_style_value('autorange.k_robust', 4.0),
                                style_k_outlier=get_style_value('autorange.k_outlier', 1.5),
                                style_percentile=get_style_value('autorange.percentile', (1., 99.)))
                        else:
                            _cell_hist_range = (0., 1.)
                            _b5_cell_strategy = 'empty'
                    else:
                        _b5_cell_strategy = 'explicit'
                    _shared_edges = np.histogram_bin_edges(
                        _common_values, bins=_user_bins, range=_cell_hist_range)
                forwarded['bins'] = _shared_edges
            _cell_expression_vector = (
                plot_kind == 'profile'
                and isinstance(subplot_y, list)
                and len(subplot_y) >= 2
            )
            _cell_vector_active = (
                plot_kind in ('profile', 'hist')
                and (
                    _cell_expression_vector
                    or _b5_hist_cell
                    or (_cell_selection_vector is not None
                        and len(_cell_selection_vector) >= 2)
                    or (_cell_weights_vector is not None
                        and len(_cell_weights_vector) >= 2)
                )
            )
            if _cell_vector_active:
                if plot_kind == 'profile':
                    forwarded.pop('x_range', None)
                elif plot_kind == 'hist':
                    forwarded.pop('range', None)

            # Phase 13.42.DF FIX1 (B1/Sonet51): facet_mode sentinel — informs
            # per-cell draw call that it is rendering inside a facet grid, so
            # render_fit_textbox uses fit.text_fontsize_facet instead of
            # fit.text_fontsize_default. v1.0 missed this plumbing: render_fit_textbox
            # signature had facet_mode but all 3 call sites passed nothing, so the
            # facet font branch was permanently unreachable.
            # Only forward to plot kinds that support fit= (hist/profile/scatter);
            # other kinds (hist2d/scatter3d/hexbin/profile2d) would leak the
            # sentinel into matplotlib via **kwargs.
            if plot_kind in ('hist', 'profile', 'scatter'):
                forwarded['_facet_mode'] = True

            # Phase 13.31.DF (AD-78): for column-mode facet, KEEP group_by
            # for inner overlay (orthogonal dimension — that's the whole
            # point of dual-mode facet_by). The 'group_by' channel mode
            # still suppresses group_by because the facet IS the group_by.
            if facet_by == 'group_by':
                _inner_group_by = None
            else:
                _inner_group_by = group_by

            # BUG-A: resolve the visual-channel assignment ONCE for the whole
            # figure (on the first vector-active cell), then reuse it in every
            # panel. Keeps assign_channels() at <= 1 call per logical plot
            # (IAP-5 invariant) and guarantees the same vector branch gets the
            # same colour/linestyle/marker in every facet. Placed here because
            # it needs _inner_group_by.
            if _cell_vector_active and _facet_resolved_channels is None:
                _facet_resolved_channels = (
                    self._resolve_vector_channel_assignment(
                        n_vector=len(y_expr) if isinstance(y_expr, list) else 1,
                        group_by=_inner_group_by,
                        group_style=forwarded.get('group_style', 'color'),
                        vector_style=forwarded.get('vector_style'),
                        selection_vector=_cell_selection_vector,
                        weights_vector=_cell_weights_vector,
                        selection_categorical=_cell_selection_categorical,
                        weights_categorical=_cell_weights_categorical,
                        quantiles=subplot_quantiles,
                        quantile_mode=quantile_mode,
                        quantile_style=forwarded.get('quantile_style'),
                    )
                )

            # Phase 13.32.DF Sub-fix 3 (AD-79, v1.2 §3.3): plot-kind-specific
            # call. Each plot's signature differs in positional shape and
            # accepted kwargs; passing profile-only kwargs (quantiles,
            # quantile_mode) to hist/scatter/hist2d would raise TypeError,
            # and hist2d does not accept group_by/top_k. Build call args
            # explicitly per plot_kind.
            try:
                if plot_kind == 'profile':
                    if _cell_vector_active:
                        # Reuse the existing profile vector engine on the
                        # already facet-filtered frame. same=True + ax=ax_i
                        # overlays the vector branches in this panel; each
                        # branch keeps its own selection/weights and therefore
                        # its own binning/statistics. The pre-resolved channel
                        # assignment is threaded in so no panel re-enters
                        # assign_channels().
                        _cell_draw = DFDraw(subplot_df)
                        # PHASE_13_111_DF CR-1 (S-6): the cell draws with same=True on its
                        # own empty axes, so its first curve must take palette index 0,
                        # as in unfaceted and 2-level faceted plots (not index 1).
                        _cell_draw._color_cycle_index = 0
                        if hasattr(self, '_data_source'):
                            _cell_draw._data_source = self._data_source
                        # Hand the once-resolved channel assignment to the
                        # vector engine without widening the public kwarg
                        # surface (see _draw_vector).
                        _cell_draw._pending_channel_assignment = (
                            _facet_resolved_channels
                        )
                        if _paired_x_ranges is not None:
                            _cell_draw._pending_pairwise_x_ranges = _paired_x_ranges
                            _cell_draw._pending_pairwise_x_strategies = _paired_x_strategies
                        _cell_y_expr = (
                            "[" + ",".join(str(_y) for _y in subplot_y) + "]"
                            if isinstance(subplot_y, list)
                            else str(subplot_y)
                        )
                        _cell_x_expr = (
                            '[' + ','.join(str(_x) for _x in x_expr) + ']'
                            if isinstance(x_expr, list) else x_expr
                        )
                        _cell_expr = (
                            f"{_cell_y_expr}:{_cell_x_expr}"
                            if _cell_x_expr is not None else _cell_y_expr
                        )
                        _, _, stats = _cell_draw.profile(
                            _cell_expr,
                            ax=ax_i, same=True,
                            range=_cell_profile_range,
                            quantiles=subplot_quantiles,
                            quantile_mode=quantile_mode,
                            group_by=_inner_group_by,
                            top_k=None,
                            selection_vector=_cell_selection_vector,
                            weights_vector=_cell_weights_vector,
                            selection_labels=_cell_selection_labels,
                            weights_labels=_cell_weights_labels,
                            selection_categorical=_cell_selection_categorical,
                            weights_categorical=_cell_weights_categorical,
                            vector_compose=_cell_vector_compose,
                            delta_facet=_cell_delta_facet,
                            **forwarded
                        )
                    else:
                        _, _, stats = plot_fn(
                            subplot_df, x_expr, subplot_y,
                            ax=ax_i,
                            quantiles=subplot_quantiles,
                            quantile_mode=quantile_mode,
                            group_by=_inner_group_by,
                            top_k=None,
                            **forwarded
                        )
                elif plot_kind == 'hist':
                    # hist is 1D: takes only x (the variable to histogram).
                    # Calling method passed col_expr as y_expr, so subplot_y
                    # is the variable. hist accepts group_by + top_k.
                    #
                    # PHASE_13_83 BUG-02: when a list-valued selection/weights
                    # channel is active, reuse the existing public hist()
                    # vector owner on the already facet-filtered frame.  This
                    # preserves DT-83-1 / AD-62 composition semantics:
                    # explicit outer broadcasts branches within every facet,
                    # while default inner reaches the normal cardinality
                    # validator and refuses scalar-hist × multi-selection.
                    if _cell_vector_active:
                        _cell_draw = DFDraw(subplot_df)
                        # PHASE_13_111_DF CR-1 (S-6): the cell draws with same=True on its
                        # own empty axes, so its first curve must take palette index 0,
                        # as in unfaceted and 2-level faceted plots (not index 1).
                        _cell_draw._color_cycle_index = 0
                        if hasattr(self, '_data_source'):
                            _cell_draw._data_source = self._data_source
                        _cell_draw._pending_channel_assignment = (
                            _facet_resolved_channels
                        )
                        _cell_hist_expr = (
                            '[' + ','.join(map(str, subplot_y)) + ']'
                            if _b5_hist_cell else str(subplot_y)
                        )
                        _, _, stats = _cell_draw.hist(
                            _cell_hist_expr,
                            ax=ax_i, same=True,
                            range=_cell_hist_range,
                            group_by=_inner_group_by,
                            top_k=None,
                            selection_vector=_cell_selection_vector,
                            weights_vector=_cell_weights_vector,
                            selection_labels=_cell_selection_labels,
                            weights_labels=_cell_weights_labels,
                            selection_categorical=_cell_selection_categorical,
                            weights_categorical=_cell_weights_categorical,
                            vector_compose=_cell_vector_compose,
                            delta_facet=_cell_delta_facet,
                            **forwarded
                        )
                        if _b5_hist_cell:
                            for _branch_stat in stats:
                                _branch_stat['autorange_strategy'] = _b5_cell_strategy
                                _branch_stat['autorange_used'] = _cell_hist_range
                    else:
                        _, _, stats = plot_fn(
                            subplot_df, subplot_y,
                            ax=ax_i,
                            group_by=_inner_group_by,
                            top_k=None,
                            **forwarded
                        )
                elif plot_kind == 'scatter':
                    # scatter accepts (x, y), group_by, top_k. No quantiles.
                    _, _, stats = plot_fn(
                        subplot_df, x_expr, subplot_y,
                        ax=ax_i,
                        group_by=_inner_group_by,
                        top_k=None,
                        **forwarded
                    )
                elif plot_kind == 'hist2d':
                    # hist2d accepts (x, y). Does NOT accept group_by or
                    # top_k — 2D density doesn't overlay groups.
                    _, _, stats = plot_fn(
                        subplot_df, x_expr, subplot_y,
                        ax=ax_i,
                        **forwarded
                    )
                elif plot_kind == 'overlay':
                    # PHASE_13_106 C1: one cell = the unfaceted overlay of
                    # this cell's rows (same layers, same keyword routing).
                    _cell_drawer = DFDraw(subplot_df)
                    _cell_drawer._data_source = self._data_source
                    _, _, stats = _cell_drawer.overlay(
                        f"{subplot_y}:{x_expr}", _overlay_layers, ax=ax_i)
                    # Cell entry count (density layer) for the envelope's
                    # n_total; the per-layer statistics stay under 'layers'.
                    stats['n'] = stats['layers'][0].get('n', 0)
            except Exception as e:
                # Re-raise with facet context
                raise type(e)(
                    f"Error in faceted subplot (facet_by={facet_by!r}, "
                    f"group={group_value!r}): {e}"
                ) from e

            # Subplot title from facet value
            # Phase 13.32.DF FIX1 BUG-001: use _facet_display_name (the
            # original facet_by string saved at function entry) rather than
            # the possibly-rebinded facet_by. For column-mode + binning, the
            # rebinded value is the internal '__dfdraw_facet_bin__' name.
            if _one_dim_options.get('facet_labels') == 'outer':
                ax_i.set_title('')
            else:
                ax_i.set_title(f"{_facet_display_name}={group_value}")
            # PHASE_13_114_DF: texts dfdraw wrote itself may be fitted; a
            # caller's xlabel=/ylabel= string never is.
            _mark_automatic(ax_i.title)
            if not _caller_label(plot_kwargs.get('xlabel')):
                _mark_automatic(ax_i.xaxis.label)
            if not _caller_label(plot_kwargs.get('ylabel')):
                _mark_automatic(ax_i.yaxis.label)
            all_stats[str(group_value)] = stats

        if global_1d_groups is not None:
            for ax_cell in axes_flat[:n_groups]:
                _stabilize_group_errorbars(
                    ax_cell, global_1d_groups,
                    explicit_color=plot_kwargs.get('color'),
                    explicit_marker=plot_kwargs.get('marker'))
            _scope_figure_legend(
                fig, axes_flat[:n_groups], global_1d_groups,
                explicit_color=plot_kwargs.get('color'),
                with_title=bool(title or plot_kwargs.get('auto_title')),
                stat_list=plot_kwargs.get('stat_list'),
                title=getattr(self, '_group_legend_title_default', None),
                interval_names=_nd98_group_is_binned)
        elif (plot_kind == 'profile' and group_by is None
              and plot_kwargs.get('stat_list') is not None
              and not (isinstance(y_expr, list)
                       and plot_kwargs['stat_list'] == ['std'])):
            _scope_figure_legend(fig, axes_flat[:n_groups], [],
                with_title=bool(title or plot_kwargs.get('auto_title')),
                stat_list=plot_kwargs['stat_list'])

        # ---- Figure-level title (suptitle) ---------------------------------
        if title:
            fig.suptitle(title, fontsize=get_style_value("axes.titlesize", 14) + 2)

        # Phase 13.32.DF FIX1 BUG-002: figure-level suptitle when auto_title=True.
        # Per-subplot calls run with auto_title=False (line 2639 — correct,
        # prevents per-subplot title collision). Figure level was missing.
        # build_auto_title signature verified against drawer.py:1329-1333.
        # Return dict keys verified against _auto_title.py:97:
        #     return {"main": main, "sub": sub}   (no 'title' key)
        _auto_title_val = plot_kwargs.get('auto_title', False)
        if _auto_title_val and not title:
            try:
                from .plots._auto_title import (
                    parse_auto_title_parts, build_auto_title, resolve_auto_title,
                    fit_auto_title_to_figure
                )
                _at = resolve_auto_title(_auto_title_val)
                if _at:
                    parts = parse_auto_title_parts(_at)
                    _y116 = (str(y_expr) if isinstance(y_expr, str) else
                             '[' + ','.join(map(str, y_expr)) + ']')
                    # PHASE_13_116_DF D116-01: a histogram has no X
                    # expression; its title is the expression(s) alone, not
                    # "<y> vs " with nothing after "vs".
                    td = build_auto_title(
                        x_expr if x_expr else _y116,
                        _y116 if x_expr else None,
                        group_by=group_display_name if _facet_display_name != 'group_by' else None,
                        selection=plot_kwargs.get('selection'),
                        weights=None,
                        parts=parts,
                        quantiles=(quantiles if plot_kind in ('profile', 'overlay')
                                   else None),
                    )
                    _title_fontsize = get_style_value("axes.titlesize", 14)
                    _sub_whole = td.get('sub')
                    td = fit_auto_title_to_figure(
                        fig, td, sub_fontsize=_title_fontsize
                    )
                    # PHASE_13_114_DF B114-06: the selection keeps its whole
                    # text unless the style asks for shortening; the Figure
                    # title fit wraps and shrinks it instead.
                    _kept_whole = ('shorten' not in _tf.text_fit_policy()['strategy']
                                   and td.get('sub') != _sub_whole)
                    if _kept_whole:
                        td['sub'] = _sub_whole
                    _main = td.get('main', '')
                    if _one_dim_options.get('facet_labels') == 'outer':
                        _main = f"{_main}  [faceted by {_facet_display_name}]"
                    _sub = td.get('sub')
                    fig.suptitle(
                        f"{_main}\n{_sub}" if _sub else _main,
                        fontsize=_title_fontsize,
                    )
                    _fit_whole_selection_title(fig, fig._suptitle, _kept_whole)
                    plt.subplots_adjust(top=_suptitle_top_for_title(_get_suptitle(fig) or None))
            except Exception:
                # Failsafe: minimal title — prevents auto_title import/build
                # errors from crashing the plot. Same defensive pattern as
                # _draw_vector failsafe (line ~1230).
                y_str = (y_expr if isinstance(y_expr, str)
                         else f"[{','.join(y_expr)}]")
                fig.suptitle(f"{y_str} vs {x_expr}",
                             fontsize=get_style_value("axes.titlesize", 14))
                plt.subplots_adjust(top=_suptitle_top_for_title(_get_suptitle(fig) or None))

        # PHASE_13_108_DF: default presentation (D108-A/B/C).  For a faceted
        # profile or hist2d+profile overlay with two or more cells, an axis
        # title the caller left unset becomes one Figure title when every
        # cell renders the same label on that axis; an unset legend becomes
        # one Figure legend when the per-cell legends mean the same thing in
        # every cell.  Explicit values (True/False/str, any legend mode) win.
        # PHASE_13_107_DF AD-6: D108-A (one Figure X/Y title when every cell
        # renders the same title; explicit True/False/str wins) is the
        # default for every faceted plot kind, not only profiles.  The
        # default Figure legend (D108-B) stays with profiles/overlays and,
        # D-10, histograms with quantile markers.
        if n_groups >= 2:
            _cells = list(axes_flat[:n_groups])
            for _key, _axis in (('shared_xlabel', 'x'), ('shared_ylabel', 'y')):
                if (_one_dim_options.get(_key) is None
                        and _default_shared_axis_title(_cells, _axis) is not None):
                    _one_dim_options[_key] = True
            if (_facet_legend_spec is None
                    and (plot_kind in _FACET_DEFAULT_PRESENTATION_KINDS
                         or _hist_marker_levels(plot_kind, plot_kwargs)
                         is not None)
                    and _default_shared_legend_allowed(
                        fig, _cells, group_by=group_by,
                        plot_kwargs=plot_kwargs,
                        global_groups=global_1d_groups)):
                _facet_legend_spec = _normalize_legend_spec('shared')

        # PHASE_13_114_DF B1: an explicit shared_xlabel/shared_ylabel=True
        # over panels with different labels showed the first panel's label
        # for all of them.  Each panel keeps its own label instead.
        _cells_114 = [ax for ax in axes_flat[:n_groups] if ax.get_visible()]
        for _key, _axis in (('shared_xlabel', 'x'), ('shared_ylabel', 'y')):
            _labels_114 = _rendered_axis_labels(_cells_114, _axis)
            if _one_dim_options.get(_key) is True and len(_labels_114) > 1:
                _one_dim_options[_key] = False
                import warnings as _warnings
                _warnings.warn(
                    f"PHASE_13_114 (B1): {_key}=True, but the panels have "
                    f"{len(_labels_114)} different {_axis} labels; each panel "
                    "keeps its own label.  Give a string to use one common "
                    f"title, e.g. {_key}='...'.", UserWarning, stacklevel=3)
        # PHASE_13_114_DF B114-01: fit the panel texts before the one layout
        # pass, along their own direction; labels that move to one Figure
        # title are not fitted here.
        _fit_panel_texts_before_layout(
            fig, _cells_114,
            skip_x=bool(_one_dim_options.get('shared_xlabel')),
            skip_y=bool(_one_dim_options.get('shared_ylabel')))

        _positioned_114 = False
        # PHASE_13_99: keep one Figure layout owner, then position semantic
        # decorations once using actual rendered glyph bounds.
        _one_dim_active = bool(_one_dim_options) or (
            _facet_legend_spec is not None
            and _facet_legend_spec.get('mode') == 'shared')
        if (_facet_legend_spec is not None
                and _facet_legend_spec.get('mode') == 'shared'):
            # PHASE_13_112_DF F-5: refuse one legend over different cells.
            _refuse_shared_over_cell_intervals(fig, axes_flat[:n_groups])
        if _one_dim_active:
            fig.tight_layout(rect=(.10, .08, .98, .83))
            adjustment = {}
            if _one_dim_options.get('figure_margins') is not None:
                adjustment.update(zip(('left','right','top','bottom'),
                                      _one_dim_options['figure_margins']))
            if _one_dim_options.get('subplot_spacing') is not None:
                adjustment.update(zip(('wspace','hspace'),
                                      _one_dim_options['subplot_spacing']))
            if adjustment:
                fig.subplots_adjust(**adjustment)
            legend_artist = _compose_facet_semantic_legend(
                fig, axes_flat[:n_groups],
                # PHASE_13_108: with facet_by='vector' each cell is one
                # expression; the cell legends name quantiles, not branches.
                expressions=(y_expr if isinstance(y_expr, list)
                             and facet_by != 'vector' else ()),
                paired_x_exprs=x_expr if isinstance(x_expr, list) else None,
                # PHASE_13_108 D108-C: the overlay's profile layer draws the
                # same quantile lines as a faceted profile.
                quantiles=(quantiles if plot_kind
                           in _FACET_DEFAULT_PRESENTATION_KINDS
                           else _hist_marker_levels(plot_kind, plot_kwargs)),
                legend_spec=_facet_legend_spec,
                group_order=plot_kwargs.get('_stat_group_order'),
                default_title=getattr(self, '_group_legend_title_default', None))
            shared_x = _one_dim_options.get('shared_xlabel')
            shared_y = _one_dim_options.get('shared_ylabel')
            shared_x_artist = None
            shared_y_artist = None
            panel_headings = []
            # PHASE_13_114_DF F-9: a title made from the caller's own
            # xlabel=/ylabel= string is the caller's, never fitted.
            _auto_x = not isinstance(shared_x, str) and not _caller_label(plot_kwargs.get('xlabel'))
            _auto_y = not isinstance(shared_y, str) and not _caller_label(plot_kwargs.get('ylabel'))
            if shared_x:
                xlabel = (shared_x if isinstance(shared_x, str) else
                          next((_full_text(ax.xaxis.label) for ax in axes_flat[:n_groups]
                                if ax.get_xlabel()), str(x_expr or '')))
                for ax in axes_flat[:n_groups]:
                    ax.set_xlabel('')
                shared_x_artist = fig.supxlabel(xlabel)
                if _auto_x:
                    _mark_automatic(shared_x_artist)
            if shared_y:
                # PHASE_13_108 (review R4): like X, the shared Y title is the
                # label the cells rendered, so AliasDataFrame titles survive.
                ylabel = (shared_y if isinstance(shared_y, str) else
                          next((_full_text(ax.yaxis.label) for ax in axes_flat[:n_groups]
                                if ax.get_ylabel()), None)
                          or plot_kwargs.get('ylabel') or str(y_expr or ''))
                for ax in axes_flat[:n_groups]:
                    ax.set_ylabel('')
                shared_y_artist = fig.supylabel(ylabel, x=.007)
                if _auto_y:
                    _mark_automatic(shared_y_artist)
            if _one_dim_options.get('facet_labels') == 'outer':
                for i, value in enumerate(groups):
                    ax = axes_flat[i]
                    pos = ax.get_position()
                    heading = fig.text((pos.x0+pos.x1)/2, pos.y1+.01,
                                       str(value), ha='center', va='bottom',
                                       fontsize=10)
                    # PHASE_13_114_DF: an outer heading is fitted like a title.
                    _mark_automatic(heading, role=f'heading of panel {i + 1}')
                    _r114 = fig.canvas.get_renderer()
                    _fit_text_to_extent(heading, _r114,
                                        ax.get_window_extent(_r114).width, 'x')
                    panel_headings.append((heading, ax))
            # User-requested old lower-center location is an explicit escape
            # hatch; do not move its legend above the grid.
            positioned_legend = (legend_artist if _facet_legend_spec is not None
                                 and not _facet_legend_spec.get('loc') else None)
            if (positioned_legend is not None and _facet_legend_spec
                    and _facet_legend_spec.get('mode') == 'shared'
                    and _facet_legend_spec.get('bbox_to_anchor') is None):
                _reserve_automatic_legend_top_room(
                    fig, axes, positioned_legend,
                    margin_override=_one_dim_options.get('figure_margins'),
                    panel_headings=panel_headings, suptitle=fig._suptitle)
            if (panel_headings or shared_x_artist is not None or
                    shared_y_artist is not None or positioned_legend is not None):
                _positioned_114 = True
                _position_nd_figure_decorations(
                    fig, axes, panel_headings=panel_headings,
                    shared_xlabel=shared_x_artist,
                    shared_ylabel=shared_y_artist,
                    legend=positioned_legend, suptitle=fig._suptitle,
                    preserve_legend_placement=bool(
                        _facet_legend_spec and
                        _facet_legend_spec.get('bbox_to_anchor') is not None),
                    # PHASE_13_108: only texts dfdraw wrote itself are fitted
                    # (PHASE_13_114_DF F-9: not a caller's xlabel=/ylabel=).
                    fit_automatic=(
                        ([(shared_x_artist, 'x')] if _auto_x else [])
                        + ([(shared_y_artist, 'y')] if _auto_y else [])
                        + ([(fig._suptitle, 'title')] if not title else [])))
        else:
            plt.tight_layout()
            if global_1d_groups is not None:
                fig.subplots_adjust(top=0.74 if (title or _auto_title_val) else 0.84)
            elif title:
                plt.subplots_adjust(top=_suptitle_top_for_title(_get_suptitle(fig) or None))

        # PHASE_13_114_DF B114-02: the final fit check and its warning run
        # for every faceted Figure, also when the positioner did not run.
        _finish_facet_text_fit(fig, [ax for ax in axes_flat[:n_groups]
                                     if ax.get_visible()],
                               drawn=_positioned_114)
        # PHASE_13_118_DF S3b-3: fit boxes inside their panels.
        _fit_boxes_into_panels(fig, [ax for ax in axes_flat[:n_groups]
                                     if ax.get_visible()])

        # ---- Combined stats ------------------------------------------------
        # BUG-B: a vector-aware faceted render produces list[stats] in each
        # panel (one entry per vector branch). Transpose that facet-major
        # representation into the established vector-major public shape: one
        # complete faceted stats dict per branch, in vector iteration order.
        # Ordinary faceted calls keep their existing dict contract unchanged.
        _vector_faceted = (
            bool(all_stats)
            and all(isinstance(_s, list) for _s in all_stats.values())
        )
        if _vector_faceted:
            _branch_counts = {len(_s) for _s in all_stats.values()}
            if len(_branch_counts) != 1:
                raise RuntimeError(
                    "faceted vector render produced inconsistent branch counts "
                    f"across facets: {sorted(_branch_counts)}"
                )
            _n_branches = next(iter(_branch_counts))
            combined_stats = []
            for _branch_i in range(_n_branches):
                _branch_per_group = {
                    str(_g): all_stats[str(_g)][_branch_i]
                    for _g in groups
                }
                combined_stats.append({
                    "n_groups": n_groups,
                    "groups": groups,
                    "per_group": _branch_per_group,
                    "faceted": True,
                    "facet_by": _facet_display_name,
                    **({'expression': str(y_expr[_branch_i]),
                        'expression_index': _branch_i}
                       if plot_kind == 'hist' and isinstance(y_expr, list)
                       and _facet_mode == 'column' else {}),
                    "facet_mode": _facet_mode,
                    "n_total": sum(
                        _s.get("n", 0)
                        for _s in _branch_per_group.values()
                        if isinstance(_s, dict)
                    ),
                })
        else:
            combined_stats = {
                "n_groups": n_groups,
                "groups": groups,
                "per_group": all_stats,
                "faceted": True,
                # Phase 13.32.DF FIX1 BUG-001: expose ORIGINAL facet_by name to
                # consumers, not the possibly-rebinded internal temp column name.
                "facet_by": _facet_display_name,
                # Phase 13.31.DF (AD-78): expose mode for consumers to discriminate
                # between channel-name and column-name semantics.
                "facet_mode": _facet_mode,
                "n_total": sum(s.get("n", 0) for s in all_stats.values()),
            }

        # ====================================================================
        # Phase 13.43.DF v1.2 §4.2.0 — Faceted fit aggregation (Option A).
        # ────────────────────────────────────────────────────────────────────
        # 1D facet case: per-cell stats live at combined_stats['per_group'][k];
        # aggregate per-cell 'fit' into a top-level combined_stats['fit'] as
        # Shape 3 with 1-tuple keys. Phase 13.42 D4 per-cell contract is
        # PRESERVED — combined_stats['per_group'][k] still has 'fit' under it.
        # ====================================================================
        _aggregated_fits = {}
        if _vector_faceted:
            # BUG-B: aggregate fits PER VECTOR BRANCH using the same
            # (facet_value,) key convention as the ordinary faceted path, so
            # branch_stats['fit'] exists and the list-aware
            # _maybe_attach_summary_fit() can consume it via
            # iter_stats.get('fit'). Silently dropping these — the previous
            # behaviour when combined_stats became a list — loses fit results
            # the user explicitly asked for.
            for _branch_i, _branch_stats in enumerate(combined_stats):
                _branch_fits = {}
                for _gval in groups:
                    _cell_list = all_stats.get(str(_gval))
                    if not isinstance(_cell_list, list):
                        continue
                    if _branch_i >= len(_cell_list):
                        continue
                    _cell_stats = _cell_list[_branch_i]
                    if not isinstance(_cell_stats, dict):
                        continue
                    _cell_fit = _cell_stats.get('fit')
                    if _cell_fit:
                        _branch_fits[(str(_gval),)] = _cell_fit
                if _branch_fits:
                    _branch_stats['fit'] = _branch_fits
        else:
            for _gval, _cell_stats in all_stats.items():
                if not isinstance(_cell_stats, dict):
                    continue
                _cell_fit = _cell_stats.get('fit')
                if _cell_fit:
                    _aggregated_fits[(_gval,)] = _cell_fit
            if _aggregated_fits:
                combined_stats['fit'] = _aggregated_fits

        # PHASE_13_118_DF S3b-1 (review finding A-1 of the S3b request
        # reviews, Opus48_3 and Fable5_1dfdraw): the summary_fit figure
        # placed each group's points by their count, not by their cell, and
        # coloured groups by first appearance.  Record the main Figure's
        # cell order and group identities (the ones its colours come from)
        # for _maybe_attach_summary_fit.  Presentation only.
        fig._dfdraw_summary_cell_order = [(str(_g),) for _g in groups]
        _sf_edges_local = locals().get('_sf_cell_edges')
        if _sf_edges_local:
            fig._dfdraw_summary_cell_edges = dict(_sf_edges_local)
        _sf_group_ids = (global_groups if global_scope
                         else plot_kwargs.get('_stat_group_order'))
        if _sf_group_ids:
            fig._dfdraw_summary_group_order = [str(_g) for _g in _sf_group_ids]
            fig._dfdraw_summary_group_is_interval = bool(
                _nd98_group_is_binned or plot_kwargs.get('_group_is_interval'))

        return fig, axes_flat[:n_groups], combined_stats

    # =========================================================================
    # Phase 13.41.DF v1.6 — N-D faceting dispatch (2D row × col, 3D figID)
    # =========================================================================
    
    def _dispatch_inner_per_cell(self, sub_df, x_expr, y_expr, plot_kind,
                                  ax_ij, _lock_x_range, _lock_y_range,
                                  **plot_kwargs):
        """Per-plot-kind inner dispatch within a 2D facet cell.
        
        Phase 13.41.DF v1.4 CP1-1 — corrected per-function range params:
          hist:     range=x_range  (matplotlib convention — NOT x_range=)
          profile:  x_range=x_range  (per profile.py:166)
          scatter:  ax.set_xlim/set_ylim post-draw (no native range params)
          hist2d/profile2d: no range params (auto-scale per cell)
        
        _lock_x_range/_lock_y_range: internal cross-figure ranges; user-supplied
        range (hist) / x_range (profile) come via plot_kwargs and take precedence.
        
        Per-cell `auto_title` is ALWAYS False — cell titles are reserved for facet
        labels (row_col=val, col_col=val). User's auto_title=True is honored at
        the figure level (suptitle) in _dispatch_2d_facet (Phase 13.41 FIX1 +
        FIX2 item 5: dead `_user_auto_title` param removed from this signature).
        """
        # Reconstruct the intact expression-vector in a *profile-only*
        # N-D cell. The normal scalar branch is untouched.
        if plot_kind == 'profile' and isinstance(y_expr, list):
            inner_expr = '[' + ','.join(map(str, y_expr)) + ']:' + str(x_expr)
        elif plot_kind == 'hist' and isinstance(y_expr, list):
            # PHASE_13_116_DF S2: the intact histogram vector of one cell
            inner_expr = '[' + ','.join(map(str, y_expr)) + ']'
        elif isinstance(y_expr, str) and y_expr:
            inner_expr = f"{y_expr}:{x_expr}"
        else:
            inner_expr = x_expr
        
        # Figure-level channels are private execution state, not a plot kwarg.
        _nd94_resolved = plot_kwargs.pop('_nd94_channel_assignment', None)
        _nd95_keep_cell_legend = plot_kwargs.pop('_nd95_preserve_cell_legend', False)
        # PHASE_13_93 Stage A: as in the 1-D PHASE_13_90 coordinator,
        # the outer N-D Figure owns layout. No inner renderer may call
        # tight_layout on this shared Figure.
        plot_kwargs['_suppress_layout'] = True
        if plot_kind == 'profile':
            # Existing internal facet-mode signal reaches the grouped
            # profile renderer; unlike _suppress_layout, it is not active
            # for ordinary same-axes vector overlays.
            plot_kwargs['_facet_mode'] = True

        # Empty cell handling (CP2-2)
        if len(sub_df) == 0:
            ax_ij.text(0.5, 0.5, "(no data)",
                       ha='center', va='center',
                       transform=ax_ij.transAxes,
                       color='gray', fontsize=8)
            return {'n': 0, 'empty': True}
        
        # Create per-cell DFDraw view; reuse Figure-level channel semantics.
        sub_adf = DFDraw(sub_df)
        if _nd94_resolved is not None:
            sub_adf._pending_channel_assignment = _nd94_resolved
        
        # Phase 13.41.DF v1.6: reconcile user-supplied range kwargs.
        # NOTE: BOTH DFDraw.hist AND DFDraw.profile use `range:` at the
        # DFDraw layer (DFDraw.profile internally remaps to x_range when
        # calling draw_profile per drawer.py:329/404/420/436).
        # User-supplied range wins; otherwise apply our lock range.
        user_range = plot_kwargs.pop('range', None)
        # Defensive: also pop x_range (some call paths use it; we map back below)
        user_x_range = plot_kwargs.pop('x_range', None)
        effective_range = user_range if user_range is not None else (
            user_x_range if user_x_range is not None else _lock_x_range)
        
        if plot_kind == 'hist':
            # DFDraw.hist uses range= (matches matplotlib convention)
            # auto_title is handled at figure level (suptitle) in 2D facet mode,
            # not per-cell (cell titles are reserved for facet labels).
            # PHASE_13_116_DF S2: as for vector profiles, the empty auto
            # title is a hard off that survives vector forwarding; the
            # Figure owns the title.
            _, _, stats_ij = sub_adf.hist(
                inner_expr, ax=ax_ij,
                range=effective_range,
                auto_title='' if isinstance(y_expr, list) else False,
                **plot_kwargs)
            if isinstance(y_expr, list):
                # The cell legends stay: the legend mode of the call decides
                # (one Figure legend by default, composed from them).
                ax_ij.set_title('')
                for _label116 in tuple(ax_ij.texts):
                    if getattr(_label116, '_is_auto_subtitle', False):
                        _label116.remove()
            # range= sets bin range; also lock xlim for share_across_figures
            if _lock_x_range is not None and user_range is None and user_x_range is None:
                ax_ij.set_xlim(_lock_x_range)
        elif plot_kind == 'profile':
            # DFDraw.profile also uses range= (it remaps to x_range internally
            # when calling draw_profile — see drawer.py:329/404/420/436)
            # PHASE_13_98 AT-P1: A vector's signature-default False gets
            # dropped by profile() forwarding, and _draw_vector then restores
            # True. The empty mode is an explicit internal *hard off*: unlike
            # False, it survives vector forwarding and does not inherit an
            # active global auto_title style. Only the outer Figure owns titles.
            inner_auto_title = '' if isinstance(y_expr, list) else False
            _, _, stats_ij = sub_adf.profile(
                inner_expr, ax=ax_ij,
                range=effective_range,
                auto_title=inner_auto_title,
                **plot_kwargs)
            if isinstance(y_expr, list):
                # The Figure owns the semantic title. Under global scope it
                # also owns the legend; facet-local scope needs one truthful
                # merged local legend instead of two overlapping legends.
                from matplotlib.legend import Legend
                ax_ij.set_title('')
                local_legends = [artist for artist in tuple(ax_ij.get_children())
                                 if isinstance(artist, Legend)]
                if _nd95_keep_cell_legend:
                    by_name = {}
                    for legend in local_legends:
                        handles = getattr(legend, 'legend_handles', None)
                        if handles is None:
                            handles = getattr(legend, 'legendHandles', ())
                        for handle, label in zip(handles, legend.get_texts()):
                            text = label.get_text()
                            if text and text not in by_name:
                                by_name[text] = handle
                for legend in local_legends:
                    legend.remove()
                if _nd95_keep_cell_legend and by_name:
                    ax_ij.legend(list(by_name.values()), list(by_name),
                                 fontsize=7, ncol=2, frameon=False,
                                 loc='upper left')
                for label in tuple(ax_ij.texts):
                    if (label.get_transform() == ax_ij.transAxes
                            and label.get_position()[1] >= 1.0):
                        label.remove()
            # range= sets bin range; also lock xlim for share_across_figures
            if _lock_x_range is not None and user_range is None and user_x_range is None:
                ax_ij.set_xlim(_lock_x_range)
        elif plot_kind == 'scatter':
            # scatter has no range params; apply ranges via ax post-draw
            _, _, stats_ij = sub_adf.scatter(
                inner_expr, ax=ax_ij, **plot_kwargs)
            if _lock_x_range is not None and user_range is None and user_x_range is None:
                ax_ij.set_xlim(_lock_x_range)
            if _lock_y_range is not None:
                ax_ij.set_ylim(_lock_y_range)
        elif plot_kind == 'hist2d':
            _, _, stats_ij = sub_adf.hist2d(
                inner_expr, ax=ax_ij, **plot_kwargs)
        elif plot_kind == 'profile2d':
            _, _, stats_ij = sub_adf.profile(
                inner_expr, ax=ax_ij, **plot_kwargs)
        else:
            raise ValueError(
                f"facet_by composition with plot_kind={plot_kind!r} not supported"
            )
        
        return stats_ij
    
    def _dispatch_2d_facet(self, df, x_expr, y_expr, facet_list, bins_list,
                            quantiles_list, plot_kind,
                            share_x='all', share_y='all',
                            _lock_x_range=None, _lock_y_range=None,
                            _user_auto_title=False,
                            facet_order=None, facet_labels=None,
                            shared_xlabel=None, shared_ylabel=None,
                            figure_margins=None, subplot_spacing=None,
                            color_display=None, max_legend_categories=None,
                            facet_label_format=None, _facet_legend_spec=None,
                            figsize=None,
                            title=None, group_by=None, top_k=None,
                            quantiles=None, quantile_mode='auto',
                            _nd98_group_display_name=None,
                            _nd98_group_is_binned=False,
                            _outer_names=False,
                            **plot_kwargs):
        """2D row × col grid faceting. Phase 13.41.DF v1.6 §4.
        
        _lock_x_range/_lock_y_range: internal lock from 3D share_across_figures
        (not user-facing; user's hist range / profile x_range come via plot_kwargs).
        Returns: (fig, axes_2d, stats_grid_dict)
        """
        # The outer N-D coordinator computed this plan against the complete
        # selected DataFrame, before filtering any row/column/figure facet.
        # Consume it here; private plan objects must never reach ax.scatter.
        color_plan = plot_kwargs.pop('_nd_color_plan', None)
        nd94_groups = plot_kwargs.pop('_nd94_group_identity', None)
        nd94_channels = plot_kwargs.pop('_nd94_channel_assignment', None)
        nd95_keep_local = plot_kwargs.pop('_nd95_preserve_cell_legend', False)
        if color_plan is not None:
            plot_kwargs = dict(plot_kwargs)
            if color_plan['mode'] == 'legend':
                plot_kwargs.update(
                    cmap=color_plan['cmap'], norm=color_plan['norm'],
                    colorbar=False, _suppress_legend=True)
            elif color_plan['mode'] == 'colorbar':
                plot_kwargs['colorbar'] = True

        row_col = facet_list[0]
        col_col = facet_list[1]
        # PHASE_13_76_DF Bug B: classify each dimension ONCE against the full,
        # unfiltered df. Labels (row_values/col_values) and the per-cell masks
        # now come from the same classification, so they cannot diverge.
        row_bin_series, row_values = _classify_facet_dim(
            df, row_col, bins_list[0], quantiles_list[0])
        col_bin_series, col_values = _classify_facet_dim(
            df, col_col, bins_list[1], quantiles_list[1])
        # The dispatcher validated the complete user ordering before
        # creating the Figure. Apply that ordering without recomputing bins.
        if facet_order:
            if row_col in facet_order:
                row_values = [v for v in facet_order[row_col] if v in row_values]
            if col_col in facet_order:
                col_values = [v for v in facet_order[col_col] if v in col_values]
        
        # PHASE_13_97_DF: build display labels once from the complete
        # dimension classifications.  Raw Interval objects remain authoritative
        # for masks, stats keys and returned result identity.  Collision errors
        # therefore happen before Figure allocation.
        _facet_label_spec = (facet_label_format or
                             {"format": "legacy", "by": {}})
        row_display_values = format_facet_dimension(
            row_values, row_col, _facet_label_spec)
        col_display_values = format_facet_dimension(
            col_values, col_col, _facet_label_spec)

        n_rows = len(row_values)
        n_cols = len(col_values)
        
        # Build figure with axis sharing
        figsize = tuple(figsize) if figsize is not None else (4 * n_cols, 3 * n_rows)
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=figsize,
            sharex=_to_mpl_share(share_x),
            sharey=_to_mpl_share(share_y),
            squeeze=False,        # always 2D for consistent indexing
        )
        
        stats_grid = {}
        for i, row_v in enumerate(row_values):
            for j, col_v in enumerate(col_values):
                # PHASE_13_76_DF Bug B: build BOTH masks from the global
                # classification of the full df and combine them. The previous
                # code chained _filter_facet_value, so the column filter
                # re-derived its bin edges from the already-row-filtered subset;
                # the recomputed Intervals then failed equality against the
                # global col_v and the cell silently rendered "(no data)".
                row_mask = ((df[row_col] == row_v) if row_bin_series is None
                            else (row_bin_series == row_v))
                col_mask = ((df[col_col] == col_v) if col_bin_series is None
                            else (col_bin_series == col_v))
                sub_df = df[row_mask.fillna(False) & col_mask.fillna(False)]
                
                ax_ij = axes[i, j]
                
                # Forward group_by, top_k, quantiles into inner if set
                inner_kwargs = dict(plot_kwargs)
                if group_by is not None:
                    inner_kwargs['group_by'] = group_by
                if top_k is not None:
                    inner_kwargs['top_k'] = top_k
                if quantiles is not None:
                    inner_kwargs['quantiles'] = quantiles
                
                if nd94_channels is not None:
                    inner_kwargs['_nd94_channel_assignment'] = nd94_channels
                if nd95_keep_local:
                    inner_kwargs['_nd95_preserve_cell_legend'] = True
                stats_ij = self._dispatch_inner_per_cell(
                    sub_df, x_expr, y_expr, plot_kind, ax_ij,
                    _lock_x_range, _lock_y_range,
                    **inner_kwargs)
                stats_grid[(row_v, col_v)] = stats_ij
                if nd94_groups is not None and group_by is not None:
                    # Profile's legacy grouped renderer enumerates only
                    # present groups. Recolour by the *global* group identity
                    # instead, including panels missing a middle group.
                    _palette = plt.colormaps.get_cmap(
                        get_style_value('colors.palette', 'tab10'))
                    # PHASE_13_112_DF F-7: labels may be the '(a, b]' display.
                    _group_index = {}
                    for k, name in enumerate(nd94_groups):
                        _group_index.setdefault(str(name), k)
                        _group_index.setdefault(interval_display_text(name), k)
                    _group_colors = {name: _palette(k % 10)
                                     for name, k in _group_index.items()}
                    _markers = get_style_value('markers.cycle',
                        ['o', 's', '^', 'D', 'P', 'X', 'v', '<', '>', 'h'])
                    for container in ax_ij.containers:
                        from matplotlib.container import ErrorbarContainer
                        if not isinstance(container, ErrorbarContainer):
                            continue
                        _color = _group_colors.get(str(container.get_label()))
                        if _color is None:
                            continue
                        _central, _caps, _bars = container.lines
                        # Preserve the architect's explicit color override;
                        # automatic colors alone are mapped to global group ID.
                        if plot_kwargs.get('color') is not None:
                            _color = plot_kwargs['color']
                        if _central is not None:
                            _central.set_color(_color)
                            _central.set_markerfacecolor(_color)
                            _central.set_markeredgecolor(_color)
                            if (plot_kwargs.get('marker') is None
                                    and plot_kwargs.get('vector_style') != 'marker'):
                                _central.set_marker(_markers[
                                    _group_index[str(container.get_label())]
                                    % len(_markers)])
                        for _cap in _caps:
                            _cap.set_color(_color)
                        for _bar in _bars:
                            _bar.set_color(_color)
                
                # Legacy titles/ylabels remain byte-compatible by default.
                # In opt-in outer mode, headings are Figure artists, not
                # duplicated cell titles or scientific y-axis labels.
                if facet_labels != 'outer':
                    if i == 0:
                        ax_ij.set_title(f"{col_col}={col_display_values[j]}", fontsize=10)
                        _mark_automatic(ax_ij.title)        # PHASE_13_114_DF
                    if j == 0:
                        cur_ylabel = ax_ij.get_ylabel()
                        # PHASE_13_108 v0.2: keep the original label whole
                        # for the shared Figure title.
                        ax_ij._dfdraw_semantic_ylabel = cur_ylabel
                        ax_ij.set_ylabel(f"{row_col}={row_display_values[i]}\n{cur_ylabel}".rstrip())
                # PHASE_13_114_DF: dfdraw's own axis labels may be fitted;
                # a caller's xlabel=/ylabel= string never is.
                if not _caller_label(plot_kwargs.get('xlabel')):
                    _mark_automatic(ax_ij.xaxis.label)
                if not _caller_label(plot_kwargs.get('ylabel')):
                    _mark_automatic(ax_ij.yaxis.label)
        
        if title:
            fig.suptitle(title, fontsize=12)
        elif _user_auto_title:
            # PHASE_13_96 pre-closure presentation fix: 2-D facets must use
            # the same semantic selection subtitle + Figure-width fitting as
            # the established auto-title owners. Keep this coordinator's
            # expression/facet main line, but delegate selection/quantile
            # subtitle semantics to the shared helper.
            if isinstance(y_expr, list):
                # PHASE_13_116_DF S2: a histogram vector has no x expression
                _auto_expr = (f"[{','.join(map(str, y_expr))}] vs {x_expr}" if x_expr
                              else f"[{','.join(map(str, y_expr))}]")
                _auto_y = f"[{','.join(map(str, y_expr))}]"
            elif isinstance(y_expr, str) and y_expr and x_expr:
                _auto_expr = f"{y_expr} vs {x_expr}"
                _auto_y = y_expr
            elif isinstance(y_expr, str) and y_expr:
                _auto_expr = y_expr
                _auto_y = y_expr
            else:
                _auto_expr = x_expr or 'data'
                _auto_y = None
            from .plots._auto_title import (
                parse_auto_title_parts, build_auto_title,
                fit_auto_title_to_figure,
            )
            _parts = parse_auto_title_parts(_user_auto_title)
            _td = build_auto_title(
                x_expr or '', _auto_y, group_by=None,
                selection=plot_kwargs.get('selection'), weights=None,
                parts=_parts,
                quantiles=(quantiles if plot_kind == 'profile' else None),
            )
            _td['main'] = (
                f"{_auto_expr}  [faceted by {facet_list[0]} × {facet_list[1]}]"
            )
            _sub_whole = _td.get('sub')
            _td = fit_auto_title_to_figure(fig, _td, sub_fontsize=11)
            # PHASE_13_114_DF B114-06: the selection keeps its whole text
            # unless the style asks for shortening.
            _kept_whole = ('shorten' not in _tf.text_fit_policy()['strategy']
                           and _td.get('sub') != _sub_whole)
            if _kept_whole:
                _td['sub'] = _sub_whole
            _main = _td.get('main', '')
            _sub = _td.get('sub')
            fig.suptitle(
                f"{_main}\n{_sub}" if _sub else _main,
                fontsize=11)
            _fit_whole_selection_title(fig, fig._suptitle, _kept_whole)
        # PHASE_13_108_DF: default presentation (D108-A/B), as for 1-D facets.
        # The legacy left-edge Y label carries a 'row=value' first line; the
        # cell keeps its original label (``_dfdraw_semantic_ylabel``) and the
        # row identity moves to the row headings that the shared Y title adds.
        _visible_cells = [ax for ax in axes.flat if ax.get_visible()]
        # PHASE_13_107_DF AD-6: D108-A for every faceted plot kind; the
        # default Figure legend as for 1-D facets.
        if len(_visible_cells) >= 2:
            if (shared_xlabel is None and _default_shared_axis_title(
                    _visible_cells, 'x') is not None):
                shared_xlabel = True
            if (shared_ylabel is None and _default_shared_axis_title(
                    _visible_cells, 'y') is not None):
                shared_ylabel = True
            if (_facet_legend_spec is None
                    and (plot_kind in _FACET_DEFAULT_PRESENTATION_KINDS
                         or _hist_marker_levels(plot_kind, plot_kwargs)
                         is not None)
                    and _default_shared_legend_allowed(
                        fig, _visible_cells, group_by=group_by,
                        plot_kwargs=plot_kwargs, global_groups=nd94_groups)):
                _facet_legend_spec = _normalize_legend_spec('shared')
        # PHASE_13_114_DF B1: an explicit shared_xlabel/shared_ylabel=True
        # over cells with different labels keeps the per-cell labels.
        for _key, _axis, _value in (('shared_xlabel', 'x', shared_xlabel),
                                    ('shared_ylabel', 'y', shared_ylabel)):
            _labels_114 = _rendered_axis_labels(_visible_cells, _axis)
            if _value is True and len(_labels_114) > 1:
                import warnings as _warnings
                _warnings.warn(
                    f"PHASE_13_114 (B1): {_key}=True, but the panels have "
                    f"{len(_labels_114)} different {_axis} labels; each panel "
                    "keeps its own label.  Give a string to use one common "
                    f"title, e.g. {_key}='...'.", UserWarning, stacklevel=3)
                if _axis == 'x':
                    shared_xlabel = False
                else:
                    shared_ylabel = False
        # PHASE_13_114_DF: the row headings (and the shared Y title left of
        # them) get the room they need on the left, by the automatic layout
        # only; explicit figure_margins stay the caller's.
        _row_heading_texts = None
        _layout_left = 0.10
        if facet_labels == 'outer' or shared_ylabel:
            _row_heading_texts, _layout_left = _fit_row_headings_before_layout(
                fig, [row_display_values[i]
                      if facet_labels == 'outer' and not _outer_names
                      else f'{row_col}={row_display_values[i]}'
                      for i in range(len(row_values))],
                shared_ylabel_text=(
                    None if not shared_ylabel else
                    shared_ylabel if isinstance(shared_ylabel, str) else
                    (_rendered_axis_labels(axes.flat, 'y') or [None])[0]
                    or plot_kwargs.get('ylabel') or str(y_expr or '')),
                default_left=0.10)
        # PHASE_13_114_DF B114-01: fit the panel texts before the one layout
        # pass, to the width the layout will leave them; labels that move to
        # one Figure title are not fitted here.
        _fit_panel_texts_before_layout(
            fig, _visible_cells, skip_x=bool(shared_xlabel), skip_y=bool(shared_ylabel),
            width_share=(0.98 - _layout_left) / 0.98)
        # PHASE_13_93 Stage A: a single Figure-level layout calculation,
        # followed by explicit user overrides. Additional text is positioned
        # from final Axes bounding boxes; it must not trigger another pass.
        if (facet_labels == 'outer' or shared_xlabel or shared_ylabel
                or nd94_groups is not None
                or (color_plan is not None and color_plan['mode'] == 'legend')):
            fig.tight_layout(rect=(_layout_left, 0.07, 0.98, 0.91))
        else:
            fig.tight_layout()
        if figure_margins is not None or subplot_spacing is not None:
            adjustment = {}
            if figure_margins is not None:
                adjustment.update(zip(
                    ('left', 'right', 'top', 'bottom'), figure_margins))
            if subplot_spacing is not None:
                adjustment.update(zip(('wspace', 'hspace'), subplot_spacing))
            fig.subplots_adjust(**adjustment)

        column_headings = []
        row_headings = []
        shared_xlabel_artist = None
        shared_ylabel_artist = None
        legend_artist = None
        if facet_labels == 'outer':
            for j, value in enumerate(col_values):
                pos = axes[0, j].get_position()
                column_headings.append(fig.text(
                    (pos.x0 + pos.x1) / 2, pos.y1 + 0.012,
                    (f'{col_col}={col_display_values[j]}' if _outer_names
                     else col_display_values[j]),
                    ha='center', va='bottom', fontsize=10))
                # PHASE_13_114_DF: an outer column heading is fitted like a title.
                _mark_automatic(column_headings[-1], role=f'column heading {j + 1}')
                _r114 = fig.canvas.get_renderer()
                _fit_text_to_extent(column_headings[-1], _r114,
                                    axes[0, j].get_window_extent(_r114).width, 'x')
        if facet_labels == 'outer' or shared_ylabel:
            # Moving semantic ylabels to Figure level must not silently erase
            # the row facet identity from left-edge panels. In explicit outer
            # mode show just the value; otherwise preserve the dimension name.
            for i, value in enumerate(row_values):
                pos = axes[i, 0].get_position()
                # Leave a gutter between numeric y ticks and row headings.
                text = (row_display_values[i]
                        if facet_labels == 'outer' and not _outer_names
                        else f'{row_col}={row_display_values[i]}')
                row_headings.append(fig.text(
                    pos.x0 - 0.04, (pos.y0 + pos.y1) / 2,
                    text, ha='right', va='center', fontsize=10))
                # PHASE_13_114_DF: the text and size fitted before the layout.
                _mark_automatic(row_headings[-1], role=f'row heading {i + 1}')
                if _row_heading_texts is not None:
                    _fitted_text, _fitted_size = _row_heading_texts[i]
                    _tf.set_fitted_text(row_headings[-1], _fitted_text)   # S1b C04
                    row_headings[-1].set_fontsize(_fitted_size)

        # PHASE_13_114_DF F-9: a title made from the caller's own
        # xlabel=/ylabel= string is the caller's, never fitted.
        _auto_x = not isinstance(shared_xlabel, str) and not _caller_label(plot_kwargs.get('xlabel'))
        _auto_y = not isinstance(shared_ylabel, str) and not _caller_label(plot_kwargs.get('ylabel'))
        if shared_xlabel:
            label = (shared_xlabel if isinstance(shared_xlabel, str)
                     else next((_full_text(ax.xaxis.label) for ax in axes.flat
                                if ax.get_xlabel()), str(x_expr or '')))
            for ax in axes.flat:
                ax.set_xlabel('')
            shared_xlabel_artist = fig.supxlabel(label)
            if _auto_x:
                _mark_automatic(shared_xlabel_artist)
        if shared_ylabel:
            # The legacy left-edge cell ylabel embeds 'row_dim=value\n'.
            # Semantic Figure labels must never inherit that facet heading.
            # PHASE_13_108 (review R4): use the rendered semantic label, so
            # AliasDataFrame titles survive, as for the X title; v0.2: the
            # whole original label, every line.
            _rendered_y = _rendered_axis_labels(axes.flat, 'y')
            label = (shared_ylabel if isinstance(shared_ylabel, str)
                     else (_rendered_y[0] if _rendered_y else None)
                     or plot_kwargs.get('ylabel') or str(y_expr or ''))
            for ax in axes.flat:
                ax.set_ylabel('')
            shared_ylabel_artist = fig.supylabel(label, x=0.007)
            if _auto_y:
                _mark_automatic(shared_ylabel_artist)

        # ====================================================================
        # Phase 13.43.DF v1.2 §4.2.0 — Faceted fit aggregation (Option A).
        # ────────────────────────────────────────────────────────────────────
        # Aggregate per-cell stats[(row,col)]['fit'] into a top-level
        # stats['fit'] as Shape 3 (tuple keys), so Phase 13.43 summary_fit and
        # any other downstream consumer can access fits without iterating the
        # per-cell dict structure. Phase 13.42 D4 per-cell contract is
        # PRESERVED — stats_grid[(row,col)] still has 'fit' under it; this
        # only ADDS a convenience top-level key.
        # See PHASE_13_43_DF_v1_2_SummaryFit_Proposal.md §4.2.0 and F.56.
        # ====================================================================
        if nd94_groups is not None:
            if not isinstance(y_expr, list):
                from matplotlib.legend import Legend
                for ax in axes.flat:
                    _stabilize_group_errorbars(
                        ax, nd94_groups, explicit_color=plot_kwargs.get('color'),
                        explicit_marker=plot_kwargs.get('marker'))
                    for artist in tuple(ax.get_children()):
                        if isinstance(artist, Legend):
                            artist.remove()
            from matplotlib.lines import Line2D
            _palette = plt.colormaps.get_cmap(
                get_style_value('colors.palette', 'tab10'))
            _cycles = get_style_value('channels.cycles.linestyle', ['-', '--', '-.', ':'])
            _marker_cycles = get_style_value(
                'channels.cycles.marker', ['o', 's', '^', 'D', 'P', 'X', 'v', '<', '>', 'h'])
            _stagef_singleton_std_nd = (plot_kwargs.get('_stagef_singleton_std_nd') is _STAGEF_SINGLETON_STD_TOKEN)
            if not isinstance(y_expr, list):
                _vector_proxies = []
            elif not nd94_groups:
                # Without group_by, the vector owner uses colour rather than
                # linestyle. Build legend proxies from the actual rendered
                # central lines so the Figure legend remains truthful.
                _first = next((ax for ax in axes.flat if ax.containers), None)
                _centres = ([c.lines[0] for c in _first.containers]
                            if _first is not None else [])
                _vector_proxies = [
                    Line2D([], [], color=_centres[i].get_color(),
                           linestyle=_centres[i].get_linestyle(),
                           marker=_centres[i].get_marker())
                    if i < len(_centres) and _centres[i] is not None
                    else Line2D([], [], color=f'C{i}')
                    for i in range(len(y_expr))
                ]
            else:
                if (_stagef_singleton_std_nd
                        and plot_kwargs.get('vector_style') == 'marker'):
                    # Stage F only: expression identity is marker. Do not
                    # leak this proxy change into the historical stat_list=None
                    # grouped N-D vector path.
                    _vector_proxies = [
                        Line2D([], [], color='black',
                               marker=_marker_cycles[i % len(_marker_cycles)],
                               linestyle='None')
                        for i in range(len(y_expr))
                    ]
                else:
                    # Historical grouped N-D vector legend contract: expression
                    # proxies use the established linestyle cycle, even when a
                    # caller requested vector_style='marker'.
                    _vector_proxies = [
                        Line2D([], [], color='black',
                               linestyle=_cycles[i % len(_cycles)])
                        for i in range(len(y_expr))
                    ]
            _group_proxies = [
                Line2D([], [], color=(plot_kwargs.get('color')
                                    if plot_kwargs.get('color') is not None
                                    else _palette(i % 10)), linewidth=2)
                for i in range(len(nd94_groups))
            ]
            _stat_names = plot_kwargs.get('stat_list')
            # Stage F singleton std is descriptive metadata, not a third visual
            # identity dimension. Keep the Figure legend factored as five group
            # colors + two expression markers.
            _stat_handles = ([] if (
                _stagef_singleton_std_nd or
                (not nd94_groups and isinstance(y_expr, list)
                 and _stat_names == ['std'])
            ) else (_statistic_legend_proxies(_stat_names)
                    if _stat_names else []))
            # PHASE_13_112_DF F-7: global bins are shown as '(a, b]'.
            _nd94_group_names = [interval_display_text(g) if _nd98_group_is_binned
                                 else g for g in nd94_groups]
            if _stagef_singleton_std_nd:
                # Stage F factored legend contract: physical group colors first,
                # then expression markers; singleton std consumes no channel.
                _legend_handles = _group_proxies + _vector_proxies
                _legend_names = (_nd94_group_names
                                 + (list(y_expr) if isinstance(y_expr, list) else []))
            else:
                # Preserve the pre-Stage-F grouped N-D vector presentation.
                _legend_handles = _vector_proxies + _group_proxies + _stat_handles
                _legend_names = ((list(y_expr) if isinstance(y_expr, list) else [])
                                 + _nd94_group_names
                                 + (list(_stat_names) if _stat_handles else []))
            legend_artist = fig.legend(
                _legend_handles, _legend_names,
                loc='upper center', bbox_to_anchor=(0.5, 0.95),
                ncol=min(len(_legend_handles), 8),
                # PHASE_13_119_DF STYLE-1a: entry size from the style (exact).
                fontsize=get_style_value('legend.facet_figure_fontsize', 9), frameon=False,
            )
            if _nd98_group_display_name is not None and nd94_groups:
                # PHASE_13_98 AT-P2: give the Figure-global color legend
                # the original physical group name, not the temporary
                # __dfdraw_group_scope__ column. Keep automatic/user titles
                # untouched and avoid duplicating the label in every cell.
                kind = 'bins' if _nd98_group_is_binned else 'groups'
                if len(nd94_groups) == 1:          # PHASE_13_113_DF: '1 bin'
                    kind = kind[:-1]
                legend_artist.set_title(
                    f"Colors: {_nd98_group_display_name} "
                    f"({len(nd94_groups)} global {kind})",
                    prop={'size': 8})
        if (nd94_groups is None and plot_kind == 'profile'
                and group_by is None and plot_kwargs.get('stat_list') is not None
                and not (isinstance(y_expr, list)
                         and plot_kwargs['stat_list'] == ['std'])):
            from matplotlib.legend import Legend
            for _cell_ax in axes.flat:
                for _leg in tuple(_cell_ax.get_children()):
                    if isinstance(_leg, Legend):
                        _leg.remove()
            _stat_names = plot_kwargs['stat_list']
            legend_artist = fig.legend(
                _statistic_legend_proxies(_stat_names), list(_stat_names),
                loc='upper center', bbox_to_anchor=(0.5, .95),
                ncol=min(len(_stat_names), 8),
                # PHASE_13_119_DF STYLE-1a: entry size from the style (exact).
                fontsize=get_style_value('legend.facet_figure_fontsize', 9), frameon=False)
        if color_plan is not None and color_plan['mode'] == 'legend':
            from matplotlib.lines import Line2D
            proxies = [
                Line2D([], [], linestyle='none', marker=m,
                       markerfacecolor=rgba, markeredgecolor='black',
                       markersize=8)
                for m, rgba in zip(color_plan['markers'], color_plan['rgba'])
            ]
            # One Figure artist, not 40 per-panel legends or colorbars.
            # This top gutter is above outer column headings when top <= .91.
            legend_artist = fig.legend(
                proxies,
                [f"{color_plan['title']}={v:g}" for v in color_plan['values']],
                loc='upper center', bbox_to_anchor=(0.5, 0.95),
                ncol=min(len(proxies), 8),
                # PHASE_13_119_DF STYLE-1a: entry size from the style (exact).
                fontsize=get_style_value('legend.facet_figure_fontsize', 9),
                frameon=False,
            )

        if (_facet_legend_spec is not None
                and _facet_legend_spec.get('mode') == 'shared'):
            # PHASE_13_112_DF F-5: refuse one legend over different cells.
            _refuse_shared_over_cell_intervals(fig, axes)
        # PHASE_13_99: use the SAME semantic Figure composer as scalar 1-D.
        # This deliberately corrects missing 2-D quantile entries; preserve
        # 13.94/13.98 globally resolved group/branch legend proxies.
        # PHASE_13_112_DF F-5: a grouped profile whose cells agree (checked
        # above) and that has no Figure group legend yet is composed here
        # too: one top legend instead of the generic bottom legend.
        if (plot_kind == 'profile'
                and (quantiles or (isinstance(y_expr, list)
                                   and plot_kwargs.get('stat_list') == ['std']
                                   and group_by is None)
                     or (group_by is not None and legend_artist is None
                         and not fig.legends))
                and _facet_legend_spec is not None
                and _facet_legend_spec.get('mode') == 'shared'):
            legend_artist = _compose_facet_semantic_legend(
                fig, axes, expressions=y_expr if isinstance(y_expr, list) else (),
                quantiles=quantiles, legend_spec=_facet_legend_spec,
                existing=legend_artist,
                default_title=getattr(self, '_group_legend_title_default', None))
        # PHASE_13_107_DF: a shared histogram legend uses the same composer
        # and the same placement below (before, hist legend='shared' was
        # added afterwards over the bottom row of cells).
        elif (plot_kind == 'hist' and _facet_legend_spec is not None
                and _facet_legend_spec.get('mode') == 'shared'):
            legend_artist = _compose_facet_semantic_legend(
                fig, axes, quantiles=_hist_marker_levels(plot_kind, plot_kwargs),
                legend_spec=_facet_legend_spec, existing=legend_artist,
                default_title=getattr(self, '_group_legend_title_default', None))

        # PHASE_13_93 closure repair: use rendered glyph/axes extents, not
        # fixed Figure fractions, for the annotations owned by this N-D grid.
        # One-shot initial placement only; users retain full post-draw control.
        if (legend_artist is not None and _facet_legend_spec
                and _facet_legend_spec.get('mode') == 'shared'
                and _facet_legend_spec.get('loc') is None
                and _facet_legend_spec.get('bbox_to_anchor') is None):
            _reserve_automatic_legend_top_room(
                fig, axes, legend_artist,
                margin_override=figure_margins,
                column_headings=column_headings, row_headings=row_headings,
                suptitle=fig._suptitle)
        _positioned_114 = False
        if (row_headings or column_headings or shared_xlabel_artist is not None
                or shared_ylabel_artist is not None or legend_artist is not None):
            _positioned_114 = True
            _position_nd_figure_decorations(
                fig, axes, row_headings=row_headings,
                column_headings=column_headings,
                shared_xlabel=shared_xlabel_artist,
                shared_ylabel=shared_ylabel_artist,
                legend=legend_artist,
                suptitle=fig._suptitle,
                preserve_legend_placement=bool(
                    _facet_legend_spec and
                    _facet_legend_spec.get('mode') == 'shared' and
                    (_facet_legend_spec.get('loc') is not None or
                     _facet_legend_spec.get('bbox_to_anchor') is not None)),
                # PHASE_13_108: only texts dfdraw wrote itself are fitted
                # (PHASE_13_114_DF F-9: not a caller's xlabel=/ylabel=).
                fit_automatic=(
                    ([(shared_xlabel_artist, 'x')] if _auto_x else [])
                    + ([(shared_ylabel_artist, 'y')] if _auto_y else [])
                    + ([(fig._suptitle, 'title')] if not title else [])))
        # PHASE_13_114_DF B114-02: the final fit check on every 2-D Figure.
        _finish_facet_text_fit(fig, [ax for ax in axes.flat if ax.get_visible()],
                               drawn=_positioned_114)
        # PHASE_13_118_DF S3b-3: fit boxes inside their panels.
        _fit_boxes_into_panels(fig, [ax for ax in axes.flat if ax.get_visible()])

        if any(isinstance(k, tuple) for k in stats_grid):
            aggregated_fits = {}
            for cell_key, cell_stats in stats_grid.items():
                if not isinstance(cell_key, tuple):
                    continue
                if not isinstance(cell_stats, dict):
                    continue
                _cell_fit = cell_stats.get('fit')
                if _cell_fit:
                    aggregated_fits[cell_key] = _cell_fit
            if aggregated_fits:
                stats_grid['fit'] = aggregated_fits

        return fig, axes, stats_grid
    
    def _dispatch_3d_facet(self, df, x_expr, y_expr, facet_list, bins_list,
                            quantiles_list, plot_kind,
                            share_x='all', share_y='all',
                            share_across_figures=True,
                            _user_auto_title=False,
                            title=None, group_by=None, top_k=None,
                            quantiles=None, quantile_mode='auto',
                            **plot_kwargs):
        """3D faceting via multi-figure output. Phase 13.41.DF v1.6 §4.
        
        facet_list = [row_col, col_col, figid_col]; bins/quantiles same shape.
        Returns: (List[Figure], List[axes_2d], List[stats_grid])
        """
        figid_col = facet_list[2]
        figid_values = _resolve_facet_values(
            df, figid_col, bins_list[2], quantiles_list[2],
            facet_order=(plot_kwargs.get('facet_order') or {}).get(figid_col))
        
        # CP1-2 v1.2 + CP2-C v1.4: compute global x/y ranges
        # using existing x_expr / y_expr named params (no plot_kwargs extraction)
        global_x_range = global_y_range = None
        if share_across_figures:
            global_x_range, global_y_range = _compute_global_ranges(
                df, x_expr, y_expr, plot_kind)
        
        figures, all_axes, all_stats = [], [], []
        for figid_v in figid_values:
            sub_df = _filter_facet_value(df, figid_col, figid_v,
                                          bins_list[2], quantiles_list[2])
            
            # Phase 13.41 FIX2 item 2 (Sonnet54 P2): in 3D mode, the 2D dispatch's
            # auto_title suptitle would be overwritten by the figID label below.
            # Don't forward _user_auto_title to 2D — handle the combined suptitle
            # here so auto_title=True isn't a silent no-op in 3D.
            # PHASE_13_112_DF F-5: a page refused by its 2-D coordinator
            # closes itself; the pages already drawn are closed too.
            try:
                fig, axes, stats = self._dispatch_2d_facet(
                    sub_df, x_expr, y_expr, facet_list[:2], bins_list[:2],
                    quantiles_list[:2], plot_kind,
                    share_x=share_x, share_y=share_y,
                    _lock_x_range=global_x_range, _lock_y_range=global_y_range,
                    _user_auto_title=False,    # 3D handles auto_title at fig-level (see below)
                    title=None, group_by=group_by, top_k=top_k,
                    quantiles=quantiles, quantile_mode=quantile_mode,
                    **plot_kwargs)
            except ValueError:
                for _page in figures:
                    plt.close(_page)
                raise
            
            # Set per-figure title — 3 cases per Phase 13.41 FIX2 item 2 design:
            #   1. user title=    → "{user_title} ({figid_col} = {figid_v})"
            #   2. auto_title=True → "{expr} [faceted by {r}×{c}×{f} = {figid_v}]"
            #   3. default         → "{figid_col} = {figid_v}"  (Phase 13.41 v1.6)
            if title:
                fig.suptitle(f"{title} ({figid_col} = {figid_v})", fontsize=12)
            elif _user_auto_title:
                if isinstance(y_expr, str) and y_expr and x_expr:
                    _auto_expr = f"{y_expr} vs {x_expr}"
                elif isinstance(y_expr, str) and y_expr:
                    _auto_expr = y_expr
                else:
                    _auto_expr = x_expr or 'data'
                fig.suptitle(
                    f"{_auto_expr}  [faceted by {facet_list[0]} × {facet_list[1]} "
                    f"× {facet_list[2]} = {figid_v}]",
                    fontsize=11)
            else:
                fig.suptitle(f"{figid_col} = {figid_v}", fontsize=12)
            
            figures.append(fig)
            all_axes.append(axes)
            all_stats.append({'figid_value': figid_v, 'cells': stats})
        
        return figures, all_axes, all_stats
    
    # =========================================================================
    # Main Draw Method
    # =========================================================================
    
    @_with_label_post_steps
    def draw(
        self,
        expr: str,
        type: Optional[str] = None,
        selection: Optional[Union[str, np.ndarray, callable]] = None,
        color: Optional[str] = None,
        size: Optional[Union[str, float]] = None,
        marker: Optional[str] = None,
        group_by: Optional[str] = None,
        facet: bool = False,
        bins: Optional[Union[int, List[int]]] = None,
        stats: Optional[Union[bool, List[str]]] = None,
        norm: Optional[str] = None,
        title: Optional[str] = None,
        ax=None,
        sample: Optional[int] = None,
        save: Optional[str] = None,
        figsize: Optional[Tuple[float, float]] = None,
        # Phase 13.13.DF: same=True for superposition (AD-15)
        same: bool = False,
        # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        nan_policy: str = "filter",
        # Phase 13.32.DF Sub-fix 3 (AD-79): reachable from top-level draw() too
        facet_by: Optional[Union[str, List[str]]] = None,
        facet_by_bins: Optional[Union[int, List[Optional[int]]]] = None,
        facet_by_quantiles: Optional[Union[int, List]] = None,
        facet_label_format: Any = _FACET_LABEL_FORMAT_UNSET,  # PHASE_13_97_DF
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        share_x: str = 'all',
        share_y: str = 'all',
        share_across_figures: bool = True,
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        # AD-61, AD-62, AD-65, AD-66, AD-67. Method body wiring lands in Turn 3.
        selection_vector: Optional[List[str]] = None,
        weights_vector: Optional[List[str]] = None,
        selection_labels: Optional[List[str]] = None,
        weights_labels: Optional[List[str]] = None,
        selection_categorical: bool = False,
        weights_categorical: bool = False,
        vector_compose: str = "inner",
        delta_facet: Optional[str] = None,
        # Phase 13.33.DF: Normalized differential profiles (AD-80/81/82) —
        # forwarded to profile() when type='profile'; other type values
        # (hist/scatter/hist2d) silently ignore these per the universal-
        # dispatch contract on _DRAW_FORWARDED_NAMES.
        normalize: Optional[Union[str, "callable"]] = None,
        normalize_layout: str = "overlay+diff",
        # Phase 13.42.DF: Inline fit specification (architect 2026-05-22).
        fit: Optional[Union[str, Dict, Callable, List]] = None,
        # Phase 13.42.DF FIX2 (ADV-3, Sonnet55 P2-2 carry-forward):
        # per-call fit textbox formatting overrides. Pattern B —
        # forwarded inward; consumed by inner draw_hist/profile/scatter
        # via render_fit_textbox.
        fit_textbox_kwargs: Optional[Dict] = None,
        # Phase 13.43.DF v1.2 (architect OQ-A1): standalone summary fit
        # figures (table + params trend). Pattern A — outer-layer
        # consume: popped from kwargs at THIS layer and rendered AFTER
        # _dispatch_faceted_render returns, NEVER forwarded into the
        # faceted renderer. NOT in _*_FORWARDED_NAMES (would fail R6
        # validator). See §4.2 / §9.1 of the v1.2 proposal.
        summary_fit: Optional[Union[str, List[str], Dict]] = None,
        # Phase 13.50.DF step 4 (architect 2026-05-31): legend polymorphic
        # kwarg + bool show_legend= alias. Both Pattern A — popped at this
        # outer layer (named params here, never in _DRAW_FORWARDED_NAMES) and
        # forwarded EXPLICITLY to inner self.hist/scatter/profile per the
        # Phase 13.43 R-2 fix (named params don't flow through **kwargs).
        # show_legend= is technically NEW at the public dispatcher level
        # (R16 verified: previously only existed on add_reference_overlay);
        # the v2.5 proposal's "back-compat" framing meant "parallel to
        # legend=", not "preserves existing kwarg". Both reach
        # _normalize_legend_spec at the inner dispatcher entry.
        legend: Optional[Union[bool, str, Dict]] = None,
        show_legend: Optional[bool] = None,
        group_by_scope: str = "auto",  # PHASE_13_95 deterministic compatibility policy
        stat_list: Optional[List[str]] = None,  # PHASE_13_96 existing statistic curves
        **kwargs
    ) -> DrawResult:
        """
        Draw plot using TTree::Draw-like syntax.
        
        Parameters
        ----------
        expr : str
            Expression in "y:x" (2D) or "x" (1D) format.
            Supports computed expressions like "x+y:z*2".
        type : str, optional
            Plot type: "scatter", "hist", "hist2d", "profile".
            Auto-detected if None (1 var → hist, 2 vars → scatter).
        selection : str, array, or callable, optional
            Data selection/cut.
        color : str, optional
            Column for color mapping.
        size : str or float, optional
            Column for marker size or fixed size.
        marker : str, optional
            Column for marker style.
        group_by : str, optional
            Column for grouping (overlay or facet).
        group_by_scope : str, default 'auto'
            On faceted profiles and (PHASE_13_116_DF S3) faceted histograms,
            resolve automatic group intervals (group_by_bins=N or
            group_by_quantiles=N) once for the whole Figure ('global') or
            separately per facet ('facet'). 'auto' keeps per-facet intervals,
            except with legend='shared', where the intervals are global.
        facet : bool, default False
            If True with group_by, create subplots instead of overlay.
        bins : int or list, optional
            Bin count for histograms.
        stats : bool or list, optional
            Show statistics box. True for defaults, or list of stat names.
        norm : str, optional
            Histogram normalization: "count", "density", "probability".
            For cumulative distributions, use the `cumulative=True` parameter
            (Phase 13.40.DF) — NOT norm="cumulative" (raises ValueError).
        title : str, optional
            Plot title.
        ax : matplotlib Axes, optional
            Existing axes to plot on.
        sample : int, optional
            Maximum points to plot (random sampling).
        save : str, optional
            Save figure to this path.
        figsize : tuple, optional
            Figure size as (width, height) in inches.
        same : bool, default False
            If True, overlay on last axes. Phase 13.13.DF (AD-15).
            Uses self._last_ax with plt.gca() fallback.
        **kwargs
            Additional style overrides.
        
        Returns
        -------
        tuple
            (fig, ax, stats_dict)
        """
        # Phase 13.46.DF C-7 kwarg-typo guard — Phase 13.57.DF AF-2': body
        # factored into self._kwarg_typo_guard (shared with the typed-method
        # surface); behavior at this call site unchanged except (a) the known
        # set now includes the P-5 matplotlib pass-through vocabulary
        # (linestyle/linewidth previously warned spuriously on this surface)
        # and (b) quantiles_mode is a kept-forever alias (D4).
        if kwargs:
            self._kwarg_typo_guard(kwargs)

        # Phase 13.42.DF: AD-42 guard removed; 'fit=' is now the inline-fit
        # specification per the unified str/dict/callable/list grammar
        # (see plots/fits.py and PHASE_13_42_DF v1.4 §3).

        # PHASE_13_95: explicit grouping scope belongs only to 1-D profiles.
        # PHASE_13_96 Stage B: stat_list belongs to 1-D profiles only.
        if stat_list is not None and type != 'profile':
            raise NotImplementedError("stat_list is only supported for type='profile'")

        # Check before the profile2d early delegate (and before figsize can
        # allocate a Figure); that delegate otherwise silently drops this
        # named draw() parameter. The default 'auto' retains old behavior.
        # PHASE_13_116_DF S3 (BUG_DFDRAW_20261210 GHB-01): faceted
        # histograms accept the scope too; hist() checks the combination.
        if group_by_scope != 'auto' and (
                _TYPE_ALIASES.get(type, type) not in ('profile', 'hist')
                or self._count_colons_outside_brackets(expr) == 2):
            raise NotImplementedError(
                'group_by_scope is only supported on grouped faceted profiles '
                'and histograms')

        # PHASE_13_97_DF Stage A is a profile 2-D facet presentation
        # control. Explicit legacy is harmless elsewhere; explicit non-legacy
        # must fail before any Figure allocation instead of being ignored.
        if type != 'profile' and facet_label_format is not _FACET_LABEL_FORMAT_UNSET:
            _draw_flf_spec = normalize_facet_label_format(facet_label_format)
            if not facet_label_format_is_legacy(_draw_flf_spec):
                raise NotImplementedError(
                    "facet_label_format Stage A supports type='profile' with "
                    "exactly two facet dimensions")

        # Handle figsize only when not faceting: a faceted Figure owns its
        # dimensions and creates all Axes inside the facet coordinator.
        # PHASE_13_116_DF D116-05: a histogram normalize= request builds its
        # own two-panel Figure too; pre-creating an Axes here made it refuse
        # ("ax= is not supported") and left an empty Figure open.  Its
        # figsize is forwarded to hist() below instead.  (A profile
        # normalize= embeds into the pre-created Axes, as before.)
        _hist_normalize_figure = normalize is not None and type != 'profile'
        if (figsize is not None and ax is None and facet_by is None
                and not _hist_normalize_figure):
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=figsize)

        # Phase 13.55.DF: profile2d early-dispatch BEFORE _parse_expr.
        # Without it, routing through draw() (as draw_batch does in
        # Phase 13.55.DF) sends 'z:y:x' to _parse_expr which rejects 3
        # colons and the dispatch never reaches the profile/draw_profile2d
        # code path. The direct wrapper self.profile2d() bypasses draw()
        # and goes straight to self.profile() (which has Phase 13.39
        # 3-colon parsing); this early-dispatch achieves the same via
        # draw() so the engine surface is symmetric with scatter3d.
        # See PHASE_13_55_DF_DrawBatchAudit_Proposal_v1_2.md and
        # B-fix-draw architect ratification 2026-06-10.
        # Phase 13.57.DF F-E: native 3-variable promotion. A 'z:y:x'
        # expression with type='profile' is the 2D profile the user meant —
        # the typed self.profile() already routes it (Phase 13.39 3-colon
        # parsing) but draw()'s _parse_expr would reject it. Promote here so
        # draw()/draw_batch match the typed surface natively and the ADF-side
        # shim (13.55.ADF AD-2) can be removed.
        if type == "profile":
            if self._count_colons_outside_brackets(expr) == 2:
                type = "profile2d"

        if type == "profile2d":
            if facet_label_format is not _FACET_LABEL_FORMAT_UNSET:
                _p2_flf_spec = normalize_facet_label_format(facet_label_format)
                if not facet_label_format_is_legacy(_p2_flf_spec):
                    raise NotImplementedError(
                        "facet_label_format Stage A does not support profile2d")
            # PHASE_13_86 Stage A / RED-R5: draw() exposes color/marker as
            # named params, but the profile2d heatmap owner has no line/marker
            # semantics for them.  Do not silently discard explicit user intent.
            for _unsupported_name, _unsupported_value in (
                ('color', color), ('marker', marker),
            ):
                if _unsupported_value is not None:
                    raise ValueError(
                        f"type='profile2d' does not support {_unsupported_name}=; "
                        "the 2D profile is a heatmap. Use cmap=/vmin=/vmax= "
                        "for color-scale control."
                    )
            colon_count = self._count_colons_outside_brackets(expr)
            if colon_count != 2:
                raise ValueError(
                    f"type='profile2d' requires a 3-variable expression "
                    f"'z:y:x', got {expr!r} with {colon_count} top-level "
                    f"colon(s)."
                )
            # Delegate to self.profile() which has Phase 13.39 3-colon
            # routing to draw_profile2d. Keeps a single implementation
            # path; draw() merely owns the entry-point.
            #
            # Phase 13.57.DF K-4 (E-3/E3-D root-cause fix, Sonnet65 C-2 /
            # Sonnet6 P1-A): draw()'s NAMED parameters are bound by Python
            # and never appear in **kwargs, so the pre-13.57 delegation
            # dropped ax/selection/title/save/same/bins/group_by/... —
            # 'ax=' was silently ignored and a leaked figure was created
            # (probes E3-A, E3-D). Forward every named parameter that
            # profile() accepts with identical semantics and identical
            # defaults. Deliberately NOT forwarded (semantics differ or not
            # applicable to profile): type, color (column-mapping vs literal
            # color), size, marker, norm, figsize (already materialized
            # into ax above).
            _kwargs_no_type = {k: v for k, v in kwargs.items() if k != 'type'}
            # PHASE_13_86 Stage A / RED-R5: norm= is meaningful to the
            # profile2d heatmap owner but is not an explicit profile() named
            # parameter.  Thread it through **kwargs only when user-supplied;
            # injecting norm=None would trip the profile typed-surface guard.
            if norm is not None:
                _kwargs_no_type.setdefault('norm', norm)
            _named_fwd = dict(
                selection=selection, sample=sample, bins=bins, stats=stats,
                title=title, ax=ax, save=save, same=same,
                group_by=group_by, facet=facet,
                facet_by=facet_by, facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                share_x=share_x, share_y=share_y,
                share_across_figures=share_across_figures,
                selection_vector=selection_vector,
                weights_vector=weights_vector,
                selection_labels=selection_labels,
                weights_labels=weights_labels,
                selection_categorical=selection_categorical,
                weights_categorical=weights_categorical,
                vector_compose=vector_compose, delta_facet=delta_facet,
                normalize=normalize, normalize_layout=normalize_layout,
                fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                summary_fit=summary_fit,
                legend=legend, show_legend=show_legend,
                nan_policy=nan_policy,
            )
            _named_fwd.update(_kwargs_no_type)
            return self.profile(expr, **_named_fwd)

        # Phase 13.39.DF Item 3: scatter3d dispatch BEFORE _parse_expr,
        # because _parse_expr rejects colon_count > 1 (z:y:x has 2).
        if type == "scatter3d":
            colon_count = self._count_colons_outside_brackets(expr)
            if colon_count != 2:
                raise ValueError(
                    f"type='scatter3d' requires a 3-variable expression "
                    f"'z:y:x', got {expr!r} with {colon_count} top-level "
                    f"colon(s)."
                )
            if group_by is not None:
                # CP2-1 (§9.SC3D.7) scope boundary
                raise ValueError(
                    "group_by is not supported with type='scatter3d' "
                    "(deferred to future phase). Got: group_by={!r}".format(
                        group_by)
                )
            z_part, y_part, x_part = self._split_top_level_colons_3(expr)
            _df_3d = self._apply_selection(self.df, selection)
            _df_3d = self._apply_sampling(_df_3d, sample)
            from .plots.scatter import draw_scatter3d
            _allowed = {
                'cmap', 'alpha', 'auto_title', 'title',
                'xlabel', 'ylabel', 'zlabel',
                'nan_policy', 'elev', 'azim',
            }
            _sc3d_kwargs = {k: v for k, v in kwargs.items() if k in _allowed}
            # Phase 13.57.DF K-4 companion site (Sonnet6 P2-2): this
            # early-dispatch shares the named-parameter drop pattern with
            # profile2d. draw_scatter3d has no save= parameter, and title=
            # is whitelisted via _allowed but draw()'s named title was never
            # forwarded. Forward title explicitly; honor save= here.
            if title is not None and 'title' not in _sc3d_kwargs:
                _sc3d_kwargs['title'] = title
            _r3d = draw_scatter3d(
                _df_3d, z_part, y_part, x_part,
                ax=ax, color=color, size=size,
                same=same, **_sc3d_kwargs,
            )
            if save is not None:
                _r3d[0].savefig(save, dpi=150, bbox_inches='tight')
            return _r3d

        # PHASE_13_103_DF B5-A: normalize ROOT type aliases before vector
        # routing. The historical scalar-only normalization was too late for
        # expressions such as [a,b] with type='histo'. Keep one owner.
        type = _TYPE_ALIASES.get(type, type)

        # Parse expression to determine dimensionality
        y_expr, x_expr = self._parse_expr(expr)
        
        # Phase 13.16.DF: Vector expression dispatch
        # Phase 13.16.DF FIX1: tuple-driven forwarding via _DRAW_FORWARDED_NAMES.
        # Note: facet check is performed inside the routed method (profile/hist/
        # scatter), not here, because draw() forwards type/method-specific kwargs
        # via _draw_vector which calls the routed method.
        if isinstance(y_expr, list):
            # P1-4: Auto-detect type for vectors
            if type is None:
                # x_expr is a list with None entries for 1D vectors
                type = "hist" if x_expr[0] is None else "scatter"

            # PHASE_13_83 BUG-05 / PHASE_13_86 Stage B-a: bracket-vector
            # profile requests whose semantics are owned by profile() must reach
            # that typed owner intact.  The generic draw()-level _draw_vector()
            # path scalarizes the expression first, which loses normalize= and
            # makes facet_by="vector" impossible because the facet coordinator
            # requires the complete list-valued y expression.  Delegate only
            # these owner-sensitive cases here; ordinary-facet vector
            # composition remains Stage B-b and is deliberately not widened.
            _profile_ordinary_vector_facet = (
                isinstance(facet_by, str)
                and facet_by not in ("vector", "group_by", "quantiles")
            )
            # PHASE_13_88_DF Bug C: histogram vector normalization is owned
            # atomically by hist(), before generic vector scalarization.
            # PHASE_13_91_DF: facet_by="vector" has the same ownership
            # requirement: the typed hist() owner must receive the complete
            # bracket vector so it can materialize each component once and
            # hand the list to the existing facet coordinator.
            # PHASE_13_103 B5-B: one ordinary histogram facet column is a
            # typed histogram owner, not a flattened generic vector overlay.
            # PHASE_13_107_DF: a histogram quantile request is owned by
            # hist() as well (the generic vector engine would read
            # quantiles= as profile quantiles and add profile channels).
            if type == "hist" and (
                normalize is not None or facet_by == "vector"
                or (isinstance(facet_by, str) and facet_by not in
                    ('vector', 'group_by', 'quantiles'))
                # PHASE_13_116_DF S2 (D116-03): several histograms in every
                # cell of a grid of ordinary facet columns.
                or isinstance(facet_by, (list, tuple))
                or kwargs.get('quantiles') is not None
                or kwargs.get('weighted_quantile_method') is not None
                or kwargs.get('quantile_text') is not None
            ):
                return self.hist(
                    expr, selection=selection, bins=bins, stats=stats,
                    norm=norm, title=title, ax=ax, sample=sample, save=save,
                    group_by=group_by, facet=facet, same=same,
                    group_by_scope=group_by_scope,
                    fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                    summary_fit=summary_fit,
                    legend=legend, show_legend=show_legend,
                    facet_by=facet_by, facet_by_bins=facet_by_bins,
                    facet_by_quantiles=facet_by_quantiles,
                    share_x=share_x, share_y=share_y,
                    share_across_figures=share_across_figures,
                    selection_vector=selection_vector,
                    weights_vector=weights_vector,
                    selection_labels=selection_labels,
                    weights_labels=weights_labels,
                    selection_categorical=selection_categorical,
                    weights_categorical=weights_categorical,
                    vector_compose=vector_compose,
                    delta_facet=delta_facet,
                    normalize=normalize, normalize_layout=normalize_layout,
                    nan_policy=nan_policy,
                    **({'figsize': figsize}
                       if (facet_by is not None or _hist_normalize_figure)
                       and figsize is not None else {}),
                    **kwargs
                )
            if type == "profile" and (
                stat_list is not None  # PHASE_13_96: typed profile owns B × S
                or normalize is not None
                or facet_by == "vector"
                or _profile_ordinary_vector_facet
                or isinstance(facet_by, list)
            ):
                return self.profile(
                    expr, selection=selection, bins=bins, stats=stats,
                    title=title, ax=ax, sample=sample, save=save,
                    group_by=group_by, same=same,
                    group_by_scope=group_by_scope,
                    stat_list=stat_list,
                    fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                    summary_fit=summary_fit,
                    legend=legend, show_legend=show_legend,
                    normalize=normalize, normalize_layout=normalize_layout,
                    facet_by=facet_by, facet_by_bins=facet_by_bins,
                    facet_by_quantiles=facet_by_quantiles,
                    facet_label_format=facet_label_format,
                    share_x=share_x, share_y=share_y,
                    share_across_figures=share_across_figures,
                    selection_vector=selection_vector,
                    weights_vector=weights_vector,
                    selection_labels=selection_labels,
                    weights_labels=weights_labels,
                    selection_categorical=selection_categorical,
                    weights_categorical=weights_categorical,
                    vector_compose=vector_compose,
                    delta_facet=delta_facet,
                    nan_policy=nan_policy,
                    color=color, marker=marker,
                    **({'figsize': figsize} if facet_by is not None
                       and figsize is not None else {}),
                    **kwargs
                )

            # PHASE_13_86 Stage B-b / B6: expression-vector × facet support is
            # implemented only for profile in this bounded stage.  Hist/scatter
            # currently have no owner that can compose expression components
            # inside each facet cell, so refuse explicitly rather than entering
            # generic _draw_vector() and failing later via same=True/axes-array
            # accidents.
            if facet_by is not None and type in ("hist", "scatter"):
                raise NotImplementedError(
                    f"expression-vector × facet_by is not supported for "
                    f"type={type!r} in PHASE_13_86 Stage B; profile is the "
                    f"supported vector-facet owner"
                )
            if facet_by in ("group_by", "quantiles") and type == "profile":
                raise NotImplementedError(
                    f"expression-vector × facet_by={facet_by!r} is not "
                    "supported in PHASE_13_86 Stage B; use an ordinary facet "
                    "column or facet_by='vector'"
                )

            # PHASE_13_83 BUG-01: draw() intercepts bracket-vector requests
            # before the typed method, so apply the same singleton lowering
            # here.  Scatter keeps its pre-existing weights-vector policy and
            # therefore lowers selection only.
            if type in ("hist", "profile"):
                _draw_weights = kwargs.get('weights')
                (selection, _draw_weights, selection_vector, weights_vector,
                 selection_labels, weights_labels) = self._lower_singleton_vectors(
                    selection=selection, weights=_draw_weights,
                    selection_vector=selection_vector,
                    weights_vector=weights_vector,
                    selection_labels=selection_labels,
                    weights_labels=weights_labels,
                )
                if _draw_weights is None:
                    kwargs.pop('weights', None)
                else:
                    kwargs['weights'] = _draw_weights
            elif type == "scatter":
                (selection, _unused_weights, selection_vector, _unused_wv,
                 selection_labels, _unused_wlabels) = self._lower_singleton_vectors(
                    selection=selection, weights=None,
                    selection_vector=selection_vector, weights_vector=None,
                    selection_labels=selection_labels, weights_labels=None,
                )
            
            # Map type to bound method
            method_map = {
                'hist': self.hist,
                'scatter': self.scatter,
                'profile': self.profile,
            }
            if type not in method_map:
                raise ValueError(
                    f"Vector expressions not supported for type={type!r}. "
                    f"Supported types: {sorted(method_map.keys())}"
                )
            
            # R4 mirror: facet=True + vector is undefined at draw() level too.
            if facet:
                raise ValueError(
                    "facet=True is not supported with vector expression. "
                    "Use a scalar expression with facet=True for subplot grids, "
                    "or a vector expression without facet for overlay."
                )
            
            # FIX1 B1a: forward every named param via tuple.
            # type/figsize/facet/group_by/expr deliberately excluded.
            vector_kwargs = dict(kwargs)
            _local = locals()
            for name in self._DRAW_FORWARDED_NAMES:
                val = _local.get(name, _MISSING)
                if val is not _MISSING and val is not None:
                    vector_kwargs.setdefault(name, val)
            
            _fig_sf, _axes_sf, _stats_sf = self._draw_vector(
                y_expr, x_expr, method_map[type],
                group_by=group_by, **vector_kwargs
            )
            self._maybe_attach_summary_fit(
                _stats_sf, summary_fit,
                group_by=group_by, facet_by=facet_by,
                expr_for_auto_title=expr)
            return _fig_sf, _axes_sf, _stats_sf
        
        # Auto-detect type (scalar path)
        if type is None:
            if x_expr is None:
                type = "hist"
            else:
                type = "scatter"
        
        # Phase 13.52.DF: declarative overlay string-form trigger.
        # If `type` is a string containing '+', desugar to layers=[...] and
        # delegate to the overlay engine. Sequenced earliest so the existing
        # _TYPE_ALIASES + dispatch ladder is short-circuited; engine guards
        # (P1-A/P1-B/P2-2) fire before any draw happens on either surface.
        # Reserved kwargs (ax, save) are passed through; everything else is
        # routed to layers by _desugar_overlay per §1.4 routing policy.
        if isinstance(type, str) and "+" in type:
            _overlay_kw_in = dict(kwargs)
            # Whole-plot + layer-shared params that may be named on draw()
            # are NOT in kwargs (Python signature binding). Splice them in
            # so the desugar router can resolve ownership uniformly.
            # Only splice if non-default (don't fabricate user intent).
            if selection is not None: _overlay_kw_in.setdefault('selection', selection)
            if sample is not None: _overlay_kw_in.setdefault('sample', sample)
            if bins is not None: _overlay_kw_in.setdefault('bins', bins)
            if stats is not None: _overlay_kw_in.setdefault('stats', stats)
            if title is not None: _overlay_kw_in.setdefault('title', title)
            if fit is not None: _overlay_kw_in.setdefault('fit', fit)
            if summary_fit is not None: _overlay_kw_in.setdefault('summary_fit', summary_fit)
            # PHASE_13_118_DF S1: fit_textbox_kwargs is a named draw()
            # parameter owned by the profile layer.  Before, the string-form
            # overlay dropped it silently (unfaceted) or refused it (faceted).
            if fit_textbox_kwargs is not None:
                _overlay_kw_in.setdefault('fit_textbox_kwargs', fit_textbox_kwargs)
            if group_by is not None: _overlay_kw_in.setdefault('group_by', group_by)
            # v1.5.1 P1-B (GPT panel finding): the prior splice missed
            # selection_vector and weights_vector — both declared in
            # _OVERLAY_WHOLE_PLOT (replicate to every layer per §1.4) — and
            # the scatter modifiers color/size/marker that must reach a
            # scatter overlay layer. nan_policy is also whole-plot. All
            # are named params of draw() so absent from **kwargs.
            if selection_vector is not None: _overlay_kw_in.setdefault('selection_vector', selection_vector)
            if weights_vector is not None: _overlay_kw_in.setdefault('weights_vector', weights_vector)
            if nan_policy is not None and nan_policy != 'filter':
                _overlay_kw_in.setdefault('nan_policy', nan_policy)
            if color is not None: _overlay_kw_in.setdefault('color', color)
            if size is not None: _overlay_kw_in.setdefault('size', size)
            if marker is not None: _overlay_kw_in.setdefault('marker', marker)
            # PHASE_13_106 C1: faceted overlay (the planned, never-delivered
            # Phase 13.53 scope).  An ordinary data-column facet is handed to
            # _faceted_overlay, where every facet cell is the existing
            # unfaceted overlay applied to that cell's rows.  Other facet
            # forms keep the clear refusal below.
            if facet_by is not None and not facet:
                # Named draw() parameters that belong to the Figure are not in
                # **kwargs; hand them over explicitly so none is ignored.
                _fo_kw = dict(_overlay_kw_in)
                if legend is not None: _fo_kw['legend'] = legend
                if show_legend is not None: _fo_kw['legend'] = show_legend
                if figsize is not None: _fo_kw['figsize'] = figsize
                # PHASE_13_106 v0.2 (review P1-2): named draw() parameters
                # that the overlay string form never forwards.  The faceted
                # overlay refuses them instead of dropping them silently.
                # (stat_list, group_by_scope and facet_label_format are
                # already refused for this type by earlier draw() guards.)
                _fo_unforwarded = [name for name, given in (
                    ('norm', norm is not None),
                    ('same', bool(same)),
                    ('normalize', normalize is not None),
                    ('normalize_layout', normalize_layout != 'overlay+diff'),
                    ('delta_facet', delta_facet is not None),
                    ('selection_labels', selection_labels is not None),
                    ('weights_labels', weights_labels is not None),
                    ('selection_categorical', bool(selection_categorical)),
                    ('weights_categorical', bool(weights_categorical)),
                    ('vector_compose', vector_compose != 'inner'),
                ) if given]
                return self._faceted_overlay(
                    expr, type,
                    facet_by=facet_by, facet_by_bins=facet_by_bins,
                    facet_by_quantiles=facet_by_quantiles, ax=ax, save=save,
                    share_changed=(share_x != 'all' or share_y != 'all'
                                   or share_across_figures is not True),
                    overlay_kw=_fo_kw, unforwarded=_fo_unforwarded,
                )
            # Faceting params: spliced so _desugar_overlay raises a clean
            # ValueError (not silently dropped). Match _OVERLAY_NO_FACET set.
            if facet_by is not None: _overlay_kw_in.setdefault('facet_by', facet_by)
            if facet_by_bins is not None: _overlay_kw_in.setdefault('facet_by_bins', facet_by_bins)
            if facet_by_quantiles is not None: _overlay_kw_in.setdefault('facet_by_quantiles', facet_by_quantiles)
            if facet: _overlay_kw_in.setdefault('facet', facet)
            # share_x/share_y/share_across_figures have non-None defaults
            # ('all', 'all', True) — only splice if user changed them.
            if share_x != 'all': _overlay_kw_in.setdefault('share_x', share_x)
            if share_y != 'all': _overlay_kw_in.setdefault('share_y', share_y)
            if share_across_figures is not True: _overlay_kw_in.setdefault('share_across_figures', share_across_figures)
            return self.overlay(
                expr,
                self._desugar_overlay(type, **_overlay_kw_in),
                ax=ax, save=save,
            )

        # Dispatch to specific plot method. ROOT aliases are already
        # normalized above, before vector and scalar routing converge.
        # Phase 13.57.DF K-3 (FB-1 fix, WARN half of the split disposition):
        # draw()'s per-type forwarding filters kwargs through the
        # _*_FORWARDED_NAMES tuples, so a dfdraw-semantic parameter that the
        # resolved type does not consume was DROPPED SILENTLY (probe FB-1:
        # draw(type='scatter', bins=50) rendered as if bins= were never
        # given). Architect decision DR-3/K-2: warn, naming the parameter
        # and the type that ignores it. Verified against the 84-call
        # production corpus: zero warnings (K-5 gate).
        if type in ('hist', 'scatter', 'profile', 'hist2d', 'hexbin'):
            import warnings as _w_k3
            _accepted_t = self._method_accepted_kwargs(type)
            _named_semantic = {
                'bins': bins, 'fit': fit, 'summary_fit': summary_fit,
                'normalize': normalize, 'norm': norm,
                'fit_textbox_kwargs': fit_textbox_kwargs,
            }
            for _sk, _sv in _named_semantic.items():
                if _sv is not None and _sk not in _accepted_t:
                    _w_k3.warn(
                        f"Parameter {_sk!r} is not used by type={type!r} "
                        f"and is ignored (dfdraw Phase 13.57.DF K-3).",
                        UserWarning, stacklevel=2,
                    )
            # Phase 13.57.DF FX-4 refinement: kwargs-borne semantic params
            # are NOT warned here — unlike the named params above (which
            # the per-type forwarding genuinely drops), **kwargs entries
            # are forwarded into the typed method, whose entry guard
            # raises the clean K-3 error if the method cannot consume
            # them. Warning "ignored" for a parameter that is about to be
            # cleanly rejected would be false messaging (panel RV-1
            # follow-through).
        # Phase 13.43.DF v1.0 R-2 (Sonnet54 panel finding): explicitly
        # forward fit / fit_textbox_kwargs / summary_fit at scalar dispatch.
        # These are NAMED params on DFDraw.draw (Phase 13.42 + 13.43), so
        # they are NOT in **kwargs after Python signature binding. The bug
        # was pre-existing for fit (Phase 13.42) and fit_textbox_kwargs
        # (Phase 13.42 FIX2 ADV-3); summary_fit (Phase 13.43) would have
        # silently dropped via the same route. Fixed all 3 together.
        # PHASE_13_103_DF B4/B4-legacy: figsize is a named draw() argument,
        # absent from **kwargs. Both ordinary facet_by= and legacy facet=True
        # delegate Figure creation to the typed owner. Preserve omitted sizes.
        _scalar_facet_size = (
            {'figsize': figsize}
            if (facet_by is not None or facet) and figsize is not None else {}
        )
        # PHASE_13_116_DF D116-05: hist() builds the normalize= Figure itself.
        _scalar_hist_size = (
            {'figsize': figsize}
            if (facet_by is not None or facet or _hist_normalize_figure)
            and figsize is not None else {}
        )
        if type == "hist":
            return self.hist(
                expr, selection=selection, bins=bins, stats=stats,
                norm=norm, title=title, ax=ax, sample=sample, 
                save=save, group_by=group_by, facet=facet,
                group_by_scope=group_by_scope,
                same=same,
                fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                summary_fit=summary_fit,
                # Phase 13.50 step 4: explicit forwarding (R-2 pattern)
                legend=legend, show_legend=show_legend,
                # Phase 13.51 R-2 extension (audit S-3): forward Phase 13.27-13.41 named params
                facet_by=facet_by, facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                share_x=share_x, share_y=share_y,
                share_across_figures=share_across_figures,
                selection_vector=selection_vector,
                weights_vector=weights_vector,
                selection_labels=selection_labels,
                weights_labels=weights_labels,
                selection_categorical=selection_categorical,
                weights_categorical=weights_categorical,
                vector_compose=vector_compose,
                delta_facet=delta_facet,
                # PHASE_13_84: normalize is a named draw() parameter and must
                # be forwarded explicitly to the hist owner.
                normalize=normalize, normalize_layout=normalize_layout,
                nan_policy=nan_policy,
                # PHASE_13_86 Stage A v1.1 / B-1: draw().color/marker are
                # mapping slots at the public draw/ADF boundary, while typed
                # hist().color/marker are literal matplotlib style slots.
                # Do NOT forward them here until that API collision is resolved.
                # NOTE: time_format, cumulative are NOT in draw() signature;
                # they reach hist() via **kwargs naturally. central also via **kwargs.
                **_scalar_hist_size,
                **kwargs
            )
        elif type == "scatter":
            return self.scatter(
                expr, selection=selection, color=color, size=size,
                marker=marker, stats=stats, title=title, ax=ax,
                sample=sample, save=save, group_by=group_by, 
                facet=facet, same=same,
                fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                summary_fit=summary_fit,
                # Phase 13.50 step 4: explicit forwarding (R-2 pattern)
                legend=legend, show_legend=show_legend,
                # Phase 13.51 R-2 extension (audit S-3): forward Phase 13.27-13.41 named params
                facet_by=facet_by, facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                share_x=share_x, share_y=share_y,
                share_across_figures=share_across_figures,
                selection_vector=selection_vector,
                weights_vector=weights_vector,
                selection_labels=selection_labels,
                weights_labels=weights_labels,
                selection_categorical=selection_categorical,
                weights_categorical=weights_categorical,
                vector_compose=vector_compose,
                delta_facet=delta_facet,
                nan_policy=nan_policy,
                # NOTE: time_format reaches scatter() via **kwargs (not in draw() signature)
                **_scalar_facet_size,
                **kwargs
            )
        elif type == "hist2d":
            return self.hist2d(
                expr, selection=selection, bins=bins, stats=stats,
                norm=norm, title=title, ax=ax, sample=sample, save=save,
                group_by=group_by, facet=facet, same=same,
                # Phase 13.51 R-2 extension (audit S-3 + F-5): forward named params
                summary_fit=summary_fit,
                facet_by=facet_by, facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                share_x=share_x, share_y=share_y,
                share_across_figures=share_across_figures,
                nan_policy=nan_policy,
                # PHASE_13_86 Stage A: direct hist2d() owns the fit refusal.
                # Forward fit= so draw(type='hist2d') cannot silently drop it.
                fit=fit,
                **kwargs
            )
        elif type == "profile":
            return self.profile(
                expr, selection=selection, bins=bins, stats=stats,
                title=title, ax=ax, sample=sample, save=save,
                group_by=group_by, facet=facet, same=same,
                fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                summary_fit=summary_fit,
                group_by_scope=group_by_scope,
                stat_list=stat_list,
                # Phase 13.50 step 4: explicit forwarding (R-2 pattern)
                legend=legend, show_legend=show_legend,
                # Phase 13.51 R-2 extension (audit S-3): forward Phase 13.27-13.41 named params
                normalize=normalize, normalize_layout=normalize_layout,
                facet_by=facet_by, facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                facet_label_format=facet_label_format,
                share_x=share_x, share_y=share_y,
                share_across_figures=share_across_figures,
                selection_vector=selection_vector,
                weights_vector=weights_vector,
                selection_labels=selection_labels,
                weights_labels=weights_labels,
                selection_categorical=selection_categorical,
                weights_categorical=weights_categorical,
                vector_compose=vector_compose,
                delta_facet=delta_facet,
                nan_policy=nan_policy,
                # PHASE_13_86 Stage A v1.1 / B-1: draw().color/marker are
                # mapping slots at the public draw/ADF boundary, while typed
                # profile().color/marker are literal style slots.  Preserve
                # backward compatibility by leaving this semantic collision
                # as an explicit known gap rather than forwarding blindly.
                # NOTE: central reaches profile() via **kwargs (not in draw() signature)
                **_scalar_facet_size,
                **kwargs
            )
        elif type == "hexbin":
            # Phase 13.51 §1.3 (audit S-11): hexbin in scalar dispatch.
            # Filtered kwargs pattern (mirrors scatter3d _sc3d_kwargs at line ~4327).
            #
            # Phase 13.51 FIX1 (audit F-1, Opus48_3 executed negative control):
            # explicitly forward facet_by= and range= so hexbin()'s own S-7
            # guards fire on the dispatch path. The original `_hexbin_allowed`
            # filter dropped these silently — the §2 CRR comment claiming
            # "hexbin()'s own guards raise via this dispatch" was inaccurate
            # because the filter stripped facet_by/range BEFORE they reached
            # the guards. With explicit forwarding the dispatch path now
            # behaves symmetrically with the direct hexbin() path: both raise
            # the same clean ValueError pointing at S-7 / Batch 4.
            #
            # Subtlety: `facet_by` IS a named param of draw() (forwarded as a
            # local variable); `range` is NOT (it's the Python builtin in this
            # scope). Use kwargs.pop for `range` to extract it without shadow.
            # Other unsupported modifiers (normalize, fit, summary_fit, etc.)
            # still drop silently here pending full S-7 implementation in
            # Batch 4 — registered as KNOWN.hexbin_dispatch_residual_drops.
            _hexbin_allowed = {
                'gridsize', 'cmap', 'vmin', 'vmax', 'colorbar', 'clabel',
                'mincnt', 'reduce_C_function', 'C', 'extent', 'edgecolors',
                'linewidths', 'norm',
            }
            _hexbin_kwargs = {k: v for k, v in kwargs.items() if k in _hexbin_allowed}
            # Phase 13.51 FIX1 F-1: extract range= via kwargs.pop because
            # `range` is the Python builtin in this lexical scope (not a
            # draw() named param). Default None preserves the no-range path.
            _user_range = kwargs.get('range', None)
            return self.hexbin(
                expr, selection=selection,
                title=title, ax=ax, sample=sample, save=save, same=same,
                facet_by=facet_by,     # Phase 13.51 FIX1 F-1: route to S-7 guard
                range=_user_range,     # Phase 13.51 FIX1 F-1: route to S-7 guard
                **_hexbin_kwargs,
            )
        else:
            raise ValueError(
                f"Unknown plot type '{type}'. "
                # Phase 13.57.DF AF-4: message derived from the live registry
                # (_DRAW_TYPE_NAMES + _TYPE_ALIASES); the pre-13.57 literal
                # omitted profile2d while the dispatch accepted it.
                f"Expected one of: {', '.join(_DRAW_TYPE_NAMES)}; "
                f"aliases: {', '.join(sorted(_TYPE_ALIASES))}; "
                f"or an overlay string like 'hist2d+profile'."
            )
    
    # =========================================================================
    # Plot Type Methods (Stubs - to be implemented in Phase 6.2-6.5)
    # =========================================================================
    
    @_with_label_post_steps
    @_with_group_legend_title
    def hist(
        self, 
        expr: str, 
        selection: Optional[Union[str, np.ndarray, callable]] = None,
        sample: Optional[int] = None,
        bins: Optional[int] = None,
        range: Optional[Tuple[float, float]] = None,
        norm: Optional[str] = None,
        stats: Optional[Union[bool, List[str]]] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        ax=None,
        save: Optional[str] = None,
        group_by: Optional[str] = None,
        facet: bool = False,
        ncols: Optional[int] = None,
        sharex: bool = True,
        sharey: bool = True,
        top_k: Optional[int] = None,
        # Phase 13.12.DF v1.2: Auto-title
        auto_title: Union[bool, str] = False,
        # Phase 13.13.DF: same=True (AD-15)
        same: bool = False,
        # Phase 13.18.DF: Robust statistics
        stat_fields: Optional[Union[str, List[str]]] = None,
        # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        nan_policy: str = "filter",
        # Phase 13.39.DF: time-axis formatting (pre-conversion approach)
        time_format: Optional[str] = None,
        # Phase 13.40.DF: cumulative histogram (CDF/ECDF/survival)
        cumulative: Union[bool, int] = False,
        # Phase 13.27.DF Commit 2 FIX1 (§7b): weights as column name or
        # df.eval-able expression. Mirrors profile()'s weights= semantics.
        # If both `weights=` and `norm="probability"` are passed, the
        # explicit per-row weights win and are additionally scaled by
        # 1/n_clean for probability normalization.
        weights: Optional[str] = None,
        # Phase 13.32.DF Sub-fix 3 (AD-79): extend AD-78 facet_by column-mode to hist
        facet_by: Optional[Union[str, List[str]]] = None,
        facet_by_bins: Optional[Union[int, List[Optional[int]]]] = None,
        facet_by_quantiles: Optional[Union[int, List]] = None,
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        share_x: str = 'all',
        share_y: str = 'all',
        share_across_figures: bool = True,
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        # AD-61, AD-62, AD-65, AD-66, AD-67. Method body wiring lands in Turn 3.
        selection_vector: Optional[List[str]] = None,
        weights_vector: Optional[List[str]] = None,
        selection_labels: Optional[List[str]] = None,
        weights_labels: Optional[List[str]] = None,
        selection_categorical: bool = False,
        weights_categorical: bool = False,
        vector_compose: str = "inner",
        delta_facet: Optional[str] = None,
        # Phase 13.35.DF: float group_by binning + per-group normalization
        # (BUG-013 fix). group_by_bins / group_by_quantiles bin a float
        # group_by column via pd.cut/qcut. min_entries skips groups below
        # threshold. hist_norm: None | "probability" | "density" (per-group).
        group_by_bins: Optional[int] = None,
        group_by_quantiles: Optional[int] = None,
        hist_norm: Optional[str] = None,
        min_entries: int = 0,
        # PHASE_13_116_DF S3 (BUG_DFDRAW_20261210): 'auto' | 'global' |
        # 'facet', as for profile(): where the group intervals of
        # group_by_bins/group_by_quantiles given as a count are computed.
        group_by_scope: str = "auto",
        # Phase 13.36.DF: user style overrides for group_by path (BUG-013 fix).
        # color applies uniformly to all groups. marker is consumed inside
        # _draw_hist_grouped() with a UserWarning (matplotlib's ax.hist does
        # not render markers — markers are meaningless for histograms).
        # NOTE: 'markersize' deliberately absent — draw_hist() has no
        # corresponding draw_hist() explicit param; adding it to
        # _HIST_FORWARDED_NAMES would crash ax.hist via vector dispatch.
        # See PHASE_13_36_DF_v1_2_Proposal §3.3 + Sonet51 P1.
        color: Optional[str] = None,
        marker: Optional[str] = None,
        # Phase 13.37.DF: hist_errors (Poisson overlay) + linestyle_cycle
        # (per-group linestyle mode). Both forwarded explicitly to draw_hist().
        hist_errors: bool = False,
        linestyle_cycle: bool = False,
        # PHASE_13_84: bounded 1D histogram differential normalization.
        # The whole request is owned here before vector iteration; normalize is
        # deliberately NOT added to _HIST_FORWARDED_NAMES.
        normalize: Optional[Union[str, "callable"]] = None,
        normalize_layout: str = "overlay+diff",
        # Phase 13.42.DF: Inline fit specification
        fit: Optional[Union[str, Dict, Callable, List]] = None,
        # Phase 13.42.DF FIX2 (ADV-3, Sonnet55 P2-2 carry-forward):
        # per-call fit textbox formatting overrides. Pattern B —
        # forwarded inward; consumed by inner draw_hist/profile/scatter
        # via render_fit_textbox.
        fit_textbox_kwargs: Optional[Dict] = None,
        # Phase 13.43.DF v1.2 (architect OQ-A1): standalone summary fit
        # figures (table + params trend). Pattern A — outer-layer
        # consume: popped from kwargs at THIS layer and rendered AFTER
        # _dispatch_faceted_render returns, NEVER forwarded into the
        # faceted renderer. NOT in _*_FORWARDED_NAMES (would fail R6
        # validator). See §4.2 / §9.1 of the v1.2 proposal.
        summary_fit: Optional[Union[str, List[str], Dict]] = None,
        # Phase 13.50.DF step 4 — see draw() signature for full rationale.
        legend: Optional[Union[bool, str, Dict]] = None,
        show_legend: Optional[bool] = None,
        # PHASE_13_107_DF: vertical X-quantile markers for every drawn
        # histogram curve, computed from all its selected finite values
        # (independent of range=/bins=).  weighted_quantile_method selects
        # the weighted estimator when weights= is given: 'inverted_cdf'
        # (default, NumPy's weighted method) or 'linear' (equals NumPy
        # 'linear' for equal weights).  Results: stats['hist_quantiles'].
        quantiles: Optional[List[float]] = None,
        weighted_quantile_method: Optional[str] = None,
        # PHASE_13_107_DF: optional text at the top of each quantile line:
        # None (default, no text), 'level' ('10%', 'median'), 'value' (the
        # X position) or 'both' ('10%: -1.28').
        quantile_text: Optional[str] = None,
        **kwargs
    ) -> DrawResult:
        """
        Draw 1D histogram.
        
        Parameters
        ----------
        expr : str
            Column expression (single variable).
        selection : optional
            Data selection/cut.
        sample : int, optional
            Max points to use.
        bins : int, optional
            Number of bins.
        range : tuple, optional
            (min, max) range.
        norm : str, optional
            Normalization: "count", "density", "probability".
        stats : bool or list, optional
            Show stats box.
        title : str, optional
            Plot title.
        xlabel, ylabel : str, optional
            Axis labels.
        ax : Axes, optional
            Existing axes.
        save : str, optional
            Save path.
        group_by : str, optional
            Column for grouping.
        facet : bool, default False
            Create subplots for groups (requires group_by).
        ncols : int, optional
            Number of columns for facet grid.
        sharex : bool, default True
            Share x-axis in facet mode.
        sharey : bool, default True
            Share y-axis in facet mode.
        top_k : int, optional
            Show only top K groups.
        same : bool, default False
            If True, overlay on last axes. Phase 13.13.DF (AD-15).
        legend, show_legend : optional
            Legend mode ('all', 'none', 'first', 'shared', or a dict).  On
            facets, 'shared' is one Figure legend composed from all cells and
            placed above the grid.  Faceted histograms with ``quantiles=``
            get that shared legend by default (PHASE_13_107_DF AD-5).
        quantiles : list of float, optional
            Probabilities in [0, 1], e.g. ``[0.05, 0.5, 0.95]``: one vertical
            line per level for every drawn curve (cell, group, branch),
            computed from all selected finite values of the curve, also
            those outside ``range=``/``bins=``.  X positions are returned in
            ``stats['hist_quantiles']``.
        weighted_quantile_method : {'inverted_cdf', 'linear'}, optional
            With ``weights=``: 'inverted_cdf' (default; first x whose
            cumulative weight reaches q*W, NumPy's weighted method) or
            'linear' (interpolated; equals NumPy 'linear' for equal weights).
        quantile_text : {None, 'level', 'value', 'both'}, optional
            Text at the top of each quantile line: 'level' ('10%', 'median'),
            'value' (the X position; a date on a time axis) or 'both'
            ('10%: -1.28').  Default None: no text.
        **kwargs
            Additional arguments to plt.hist().
        
        Returns
        -------
        tuple
            (fig, ax, stats_dict)
        """
        from .plots.histogram import draw_hist

        # Phase 13.57.DF AF-2' (K-1/K-3): C-7 typo guard extended to the
        # typed-method surface. Pre-13.57, a misspelled or inapplicable
        # kwarg on this surface bypassed the draw()-level guard and crashed
        # inside matplotlib (Line2D.set()/PathCollection.set()) or dropped
        # silently. Close-match -> error naming the proper parameter
        # (architect K-2 Option A); inapplicable dfdraw-semantic kwarg ->
        # clean error; genuinely unknown -> warning.
        # PHASE_13_111_DF CR-1 (S-8): private coordinator kwarg carrying the
        # ordered group identities of a faceted call; not a public parameter.
        _hist_group_order = kwargs.pop('_stat_group_order', None)
        if kwargs:
            self._kwarg_typo_guard(kwargs, method='hist')
        if _hist_group_order is not None:
            kwargs['_stat_group_order'] = _hist_group_order

        # PHASE_13_116_DF S3 (BUG_DFDRAW_20261210 GHB-01/GHB-06): the same
        # checks as profile(), before any Figure exists.  A non-faceted
        # histogram has one domain, so an explicit global scope there equals
        # 'auto'.
        if group_by_scope not in ('auto', 'global', 'facet'):
            raise ValueError("group_by_scope must be 'auto', 'global', or 'facet'")
        if group_by_scope != 'auto':
            _plain_global_116 = (group_by_scope == 'global'
                                 and group_by is not None
                                 and facet_by is None and not facet)
            if not _plain_global_116 and (
                    group_by is None or facet_by is None
                    or (isinstance(facet_by, list)
                        and len(facet_by) not in (1, 2))
                    or (isinstance(facet_by, str) and facet_by in (
                        'vector', 'group_by', 'quantiles'))):
                raise NotImplementedError(
                    'explicit group_by_scope requires group_by and either '
                    'a supported facet_by or a non-faceted global histogram')
            if top_k is not None and group_by_scope == 'global':
                raise NotImplementedError(
                    'group_by_scope="global" with top_k is not supported; '
                    'global top_k ranking must be resolved before faceting')

        # PHASE_13_107_DF: validate the quantile request before any Figure
        # exists, then carry it inward under private names that every
        # existing route (single, group, facet, vector, normalize) already
        # forwards to the one low-level owner draw_hist(), where the markers
        # are drawn per curve.  A recursive call receives the private names
        # through **kwargs and leaves them unchanged.
        # PHASE_13_107_DF: the Figure legend of a faceted histogram belongs
        # to the facet coordinator (as for profiles), which composes and
        # places one shared legend; per-cell modes are applied afterwards.
        _hist_legend_spec = _normalize_legend_spec(legend, show_legend)
        if (quantiles is not None or weighted_quantile_method is not None
                or quantile_text is not None):
            from .plots import _hist_quantiles as _hq
            if quantiles is None:
                raise ValueError(
                    'weighted_quantile_method= and quantile_text= need '
                    'quantiles=[...]')
            kwargs['_hist_quantiles'] = _hq.validate_levels(quantiles)
            kwargs['_hist_quantile_text'] = _hq.validate_text(quantile_text)
            kwargs['_hist_quantile_method'] = _hq.validate_method(
                weighted_quantile_method,
                has_weights=(weights is not None
                             or bool(weights_vector)))
            # Negative physical weights do not define a distribution: refuse
            # before any Figure.  S2e (review finding F4): checked only on
            # the rows that are drawn - selected, then sampled exactly as the
            # routes sample (fixed seed), with a finite X in at least one
            # expression and inside at least one selection_vector branch.
            # Before, rows dropped by sample= (or outside every branch, or
            # with a missing X) still caused a refusal.
            _w_exprs = [w for w in ([weights] + list(weights_vector or []))
                        if isinstance(w, str)]
            if _w_exprs:
                _w_df = self._apply_sampling(
                    self._apply_selection(self.df, selection), sample)
                _w_df = _w_df[self._hist_drawn_rows(
                    _w_df, expr, selection_vector)]
                for _w_expr in _w_exprs:
                    _w_vals = np.asarray(
                        _w_df[_w_expr] if _w_expr in _w_df.columns
                        else self._eval_column(_w_expr, df=_w_df),
                        dtype=float)
                    if np.any(_w_vals[np.isfinite(_w_vals)] < 0):
                        raise ValueError(
                            f'hist quantiles: weights {_w_expr!r} contain '
                            'negative values; weighted quantiles need '
                            'non-negative weights')

        # PHASE_13_83 BUG-01 / AD-67: singleton list-valued channels have
        # zero vector cost but retain their scalar semantic effect.  Lower
        # before vector/facet routing so no downstream coordinator can drop
        # the sole selection/weight.
        (selection, weights, selection_vector, weights_vector,
         selection_labels, weights_labels) = self._lower_singleton_vectors(
            selection=selection, weights=weights,
            selection_vector=selection_vector, weights_vector=weights_vector,
            selection_labels=selection_labels, weights_labels=weights_labels,
        )

        # PHASE_13_84_DF: a histogram normalization request is owned as a whole
        # before vector iteration (mirrors profile()). Compositions outside the
        # ratified two-branch 1D domain refuse loudly and name PHASE_13_82.
        if normalize is not None:
            if facet_by is not None or facet:
                raise NotImplementedError(
                    "hist normalize= with facet_by is not supported in "
                    "PHASE_13_84 (generalized in PHASE_13_82)."
                )
            if group_by is not None:
                raise NotImplementedError(
                    "hist normalize= with group_by is not supported in "
                    "PHASE_13_84 (generalized in PHASE_13_82)."
                )
            if cumulative:
                raise NotImplementedError(
                    "hist normalize= with cumulative= is not supported in "
                    "PHASE_13_84."
                )
            if fit is not None or summary_fit is not None:
                raise NotImplementedError(
                    "hist normalize= with fit=/summary_fit= is not supported in "
                    "PHASE_13_84 (generalized in PHASE_13_82)."
                )
            if same or ax is not None:
                raise NotImplementedError(
                    "hist normalize= builds its own two-panel figure; same=True "
                    "and ax= are not supported in PHASE_13_84."
                )
            _y_norm, _ = self._parse_expr(expr)
            _y_norm_list = _y_norm if isinstance(_y_norm, list) else [_y_norm]
            _norm_passthrough = dict(kwargs)
            _norm_passthrough.pop('stacked', None)
            return self._dispatch_hist_normalize_render(
                _y_norm_list,
                normalize=normalize,
                normalize_layout=normalize_layout,
                selection=selection,
                sample=sample,
                selection_vector=selection_vector,
                weights_vector=weights_vector,
                selection_labels=selection_labels,
                weights_labels=weights_labels,
                vector_compose=vector_compose,
                weights=weights,
                bins=bins,
                range=range,
                norm=norm,
                hist_norm=hist_norm,
                hist_errors=hist_errors,
                nan_policy=nan_policy,
                title=title,
                xlabel=xlabel,
                ylabel=ylabel,
                auto_title=auto_title,
                save=save,
                color=color,
                linestyle_cycle=linestyle_cycle,
                passthrough=_norm_passthrough,
            )

        # Parse expression (take first part only for 1D)
        y_expr, x_expr = self._parse_expr(expr)

        # Phase 13.42.DF FIX2 (ADV-1, Sonnet55 v1.2 panel finding, v1.2 §8
        # D9(d) commitment): stacked=True + selection_vector (>1 selection)
        # + fit= has ambiguous semantics in the current architecture (does
        # each selection get its own stack? overlay without sum? fit per
        # selection or per-stack-component or on the stacked total?).
        # Architect did not ratify any of these in v1.2. Until a concrete
        # use case drives the design, raise NotImplementedError with a clear
        # actionable suggestion so users don't get silently wrong output.
        # Placed BEFORE vector dispatch so the 3-axis-inner length-equality
        # validator inside _compute_vector_iteration_indices does not pre-empt
        # this more-specific architectural error.
        # Note: `stacked` is forwarded via **kwargs on DFDraw.hist (not a
        # named outer param), so we read it from kwargs.
        if (kwargs.get('stacked') is True
                and selection_vector is not None and len(selection_vector) > 1
                and fit is not None):
            raise NotImplementedError(
                "Phase 13.42.DF FIX2 (ADV-1): the combination "
                "stacked=True + selection_vector (>1 selection) + fit= is not "
                "supported. Selection-vector semantics for stacked-hist fits "
                "were not ratified in Phase 13.42 (v1.2 §8 D9(d) — coder did "
                "not specify which of {per-selection fit, per-stack-component "
                "fit, fit on the stacked total} applies). "
                "Fix options: "
                "(a) drop stacked=True (per-group fits work via D9/R4); or "
                "(b) loop over selections in user code with separate hist() "
                "calls; or "
                "(c) drop fit= and use Phase 13.43 summary_fit= when "
                "available."
            )

        # Phase 13.16.DF: Vector dispatch
        # Phase 13.16.DF FIX1: tuple-driven forwarding via _HIST_FORWARDED_NAMES
        # + R4 fail-fast guard on facet=True + vector.
        # Phase 13.27.DF Commit 2 FIX1 (§7a): single-X + selection_vector /
        # weights_vector also engages vector mode (single-X is wrapped as a
        # 1-element list). The previous silent-ignore + UserWarning guard
        # has been removed — list-valued selection/weights now compose with
        # single-X correctly via vector_compose='outer'. With default
        # vector_compose='inner' on n_y=1 + n_s>=2, the iteration helper
        # raises an actionable "3-axis inner requires equal lengths" error.
        _y_is_vector = isinstance(y_expr, list)
        # PHASE_13_91_DF: bounded histogram expression-vector ×
        # facet_by="vector" owner. This composes existing mechanisms only:
        # selection/sample -> existing expression evaluator -> existing facet
        # coordinator -> existing low-level histogram renderer.
        if _y_is_vector and facet_by == "vector":
            # Cross-products with active selection/weights vectors are outside
            # the ratified 13.91 scope. Singleton vectors were already lowered
            # to scalar semantics above, so only genuinely multi-branch inputs
            # reach these guards.
            if selection_vector is not None and len(selection_vector) >= 2:
                raise NotImplementedError(
                    "hist expression-vector × facet_by='vector' with active "
                    "selection_vector is not supported in PHASE_13_91; "
                    "use one global selection or separate calls"
                )
            if weights_vector is not None and len(weights_vector) >= 2:
                raise NotImplementedError(
                    "hist expression-vector × facet_by='vector' with active "
                    "weights_vector is not supported in PHASE_13_91; "
                    "use scalar weights= or separate calls"
                )
            if facet:
                raise ValueError(
                    "facet=True is not supported with histogram expression "
                    "vector + facet_by='vector'; facet_by='vector' already "
                    "owns the subplot layout"
                )

            # Existing faceted stats are keyed by expression identity. Equal
            # strings would overwrite one another, so reject before allocating
            # a Figure rather than returning incomplete statistics.
            _hist_vector_ids = [str(_e) for _e in y_expr]
            if len(set(_hist_vector_ids)) != len(_hist_vector_ids):
                raise ValueError(
                    "hist facet_by='vector' requires unique expression "
                    "identities; duplicate expression strings would overwrite "
                    "per-panel statistics"
                )

            # Apply outer selection/sample ONCE. Computed components are then
            # materialized on that active frame with the canonical evaluator,
            # matching the established profile vector-facet owner.
            df_for_facet = self._apply_selection(self.df, selection)
            df_for_facet = self._apply_sampling(df_for_facet, sample)
            for _hist_component in y_expr:
                if _hist_component not in df_for_facet.columns:
                    df_for_facet = df_for_facet.assign(**{
                        _hist_component: self._eval_column(
                            _hist_component, df=df_for_facet
                        )
                    })

            fig, axes, stats_dict = self._dispatch_faceted_render(
                df=df_for_facet, x_expr=None, y_expr=y_expr,
                facet_by="vector", plot_kind="hist",
                _facet_legend_spec=_hist_legend_spec,
                bins=bins, range=range, norm=norm,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                group_by=group_by, top_k=top_k, ncols=ncols,
                sharex=sharex, sharey=sharey,
                auto_title=auto_title, selection=selection,
                stat_fields=stat_fields, nan_policy=nan_policy,
                weights=weights,
                share_x=share_x, share_y=share_y,
                share_across_figures=share_across_figures,
                group_by_bins=group_by_bins,
                group_by_quantiles=group_by_quantiles,
                hist_norm=hist_norm, min_entries=min_entries,
                color=color, marker=marker,
                hist_errors=hist_errors, linestyle_cycle=linestyle_cycle,
                time_format=time_format, cumulative=cumulative,
                fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                summary_fit=summary_fit,
                **kwargs
            )

            if save:
                fig.savefig(
                    save, dpi=get_style_value("figure.dpi", 100),
                    bbox_inches="tight"
                )
            self._maybe_attach_summary_fit(
                stats_dict, summary_fit,
                group_by=group_by, facet_by=facet_by,
                expr_for_auto_title=expr, fig=fig
            )
            _apply_cell_legend_mode(fig, _hist_legend_spec)
            return fig, axes, stats_dict

        # PHASE_13_103_DF B5-B: compose an expression-vector histogram inside
        # each ONE ordinary column facet.  The existing faceting coordinator
        # owns the Figure and the existing vector histogram engine owns each
        # overlaid branch: no histogram estimator or statistics schema change.
        # PHASE_13_116_DF S2 (D116-03, Architect decisions 7 and 8): the same
        # composition on a grid of TWO ordinary facet columns, through the
        # existing N-D facet coordinator.  One set of bin edges for the whole
        # Figure; the existing histogram arithmetic in every cell.
        _grid_116 = (_y_is_vector and isinstance(facet_by, (list, tuple)))
        if _grid_116:
            _facet_cols_116 = list(facet_by)
            if len(_facet_cols_116) != 2 or any(
                    not isinstance(c, str)
                    or c in ('vector', 'group_by', 'quantiles')
                    for c in _facet_cols_116):
                raise NotImplementedError(
                    'hist expression-vector × facet_by list supports exactly '
                    'two ordinary facet columns (PHASE_13_116); got '
                    f'facet_by={facet_by!r}')
            for _name116, _value116 in (
                    ('cumulative', cumulative), ('fit', fit),
                    ('summary_fit', summary_fit),
                    ('stacked', kwargs.get('stacked'))):
                # quantiles= (PHASE_13_107 markers) stays allowed: one
                # marker per drawn curve in every cell, as on one facet.
                if _value116:
                    raise NotImplementedError(
                        f'hist expression-vector × two facet columns with '
                        f'{_name116}= is not supported (PHASE_13_116 S2)')
        if (_y_is_vector and (_grid_116 or (
                isinstance(facet_by, str)
                and facet_by not in ('vector', 'group_by', 'quantiles')))):
            if facet:
                raise ValueError('facet=True cannot combine with ordinary '
                                 'histogram vector facet_by=')
            # PHASE_13_107_DF: quantile markers are defined per drawn curve
            # (the former refusal is removed; the private request travels in
            # **kwargs to every branch of every cell).
            if selection_vector is not None and len(selection_vector) >= 2:
                raise NotImplementedError(
                    'hist vector × ordinary facet with selection_vector is '
                    'outside PHASE_13_103 B5-B; use scalar selection=')
            if weights_vector is not None and len(weights_vector) >= 2:
                raise NotImplementedError(
                    'hist vector × ordinary facet with weights_vector is '
                    'outside PHASE_13_103 B5-B; use scalar weights=')
            if group_by is not None:
                raise NotImplementedError(
                    'hist vector × ordinary facet with group_by is outside '
                    'PHASE_13_103 B5-B; use separate calls')
            if time_format is not None:
                raise NotImplementedError(
                    'hist vector × ordinary facet with time_format requires '
                    'a separately validated date-edge composition')
            if same or ax is not None:
                raise NotImplementedError(
                    'hist vector × ordinary facet owns a new Figure; '
                    'same=True and ax= are not supported')
            _ids = [str(item) for item in y_expr]
            if len(set(_ids)) != len(_ids):
                raise ValueError(
                    'hist vector ordinary facets require unique expression '
                    'identities; duplicate expressions would collide')
            df_for_facet = self._apply_selection(self.df, selection)
            df_for_facet = self._apply_sampling(df_for_facet, sample)
            for _col116 in (_facet_cols_116 if _grid_116 else [facet_by]):
                if _col116 not in df_for_facet.columns:
                    raise ValueError(
                        f'hist vector ordinary facet column {_col116!r} '
                        'does not exist')
                _facet_ids = [str(v) for v in
                              pd.unique(df_for_facet[_col116].dropna())]
                if len(set(_facet_ids)) != len(_facet_ids):
                    raise ValueError(
                        'hist vector ordinary facet values have duplicate string '
                        'identities; per-facet statistics would collide')
            for item in y_expr:
                if item not in df_for_facet.columns:
                    df_for_facet = df_for_facet.assign(**{
                        item: self._eval_column(item, df=df_for_facet)})
            if _grid_116 and _hist_legend_spec is None:
                # As on the vector profile grid: one Figure legend names the
                # expressions (the cells carry no legend of their own).
                _hist_legend_spec = _normalize_legend_spec('shared', None)
            if _grid_116 and not (bins is not None and not np.isscalar(bins)):
                # One set of bin edges for the whole Figure (decision 8):
                # an explicit range is kept; otherwise the range of all
                # selected finite values of all expressions in all cells,
                # by the same owner and style as every histogram range.
                range = self._resolve_profile_normalize_shared_range(
                    df_for_facet, list(y_expr), range)
            fig, axes, stats_dict = self._dispatch_faceted_render(
                df=df_for_facet, x_expr=None, y_expr=y_expr,
                facet_by=facet_by, plot_kind='hist',
                _facet_legend_spec=_hist_legend_spec,
                bins=bins, range=range, norm=norm,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                group_by=None, top_k=top_k, ncols=ncols,
                sharex=sharex, sharey=sharey,
                auto_title=auto_title, selection=selection,
                stat_fields=stat_fields, nan_policy=nan_policy,
                weights=weights, facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                share_x=share_x, share_y=share_y,
                share_across_figures=share_across_figures,
                group_by_bins=group_by_bins,
                group_by_quantiles=group_by_quantiles,
                hist_norm=hist_norm, min_entries=min_entries,
                color=color, marker=marker,
                hist_errors=hist_errors, linestyle_cycle=linestyle_cycle,
                time_format=time_format, cumulative=cumulative,
                fit=fit, fit_textbox_kwargs=fit_textbox_kwargs,
                summary_fit=summary_fit, **kwargs)
            if _grid_116:
                stats_dict = _grid_stats_per_expression(
                    stats_dict, list(y_expr), _facet_cols_116)
            if save:
                fig.savefig(save, dpi=get_style_value('figure.dpi', 100),
                            bbox_inches='tight')
            self._maybe_attach_summary_fit(
                stats_dict, summary_fit, group_by=None, facet_by=facet_by,
                expr_for_auto_title=expr, fig=fig)
            _apply_cell_legend_mode(fig, _hist_legend_spec)
            return fig, axes, stats_dict

        # Other histogram expression-vector × facet combinations remain
        # deliberately unsupported in this bounded phase.
        if _y_is_vector and facet_by is not None:
            raise NotImplementedError(
                "hist expression-vector × facet_by is supported only for "
                "facet_by='vector' in PHASE_13_91"
            )
        # Phase 13.27.DF Commit 2 FIX1 (§7a): single-Y vector dispatch is
        # gated on facet_by being absent or channel-mode 'vector' (which
        # requires _y_is_vector). When column-mode facet_by is set on
        # single-Y, defer to the facet path (Phase 13.32 dispatcher);
        # composition of column-mode facet_by + single-Y vector channels
        # is a Phase 13.33 concern (spec v1.2 §4.2.4: facet partitions
        # first, vector composes within each subplot).
        _column_mode_facet = (facet_by is not None and facet_by != 'vector')
        _need_vector_dispatch = (
            _y_is_vector
            or (
                not _column_mode_facet
                and (
                    (selection_vector is not None and len(selection_vector) >= 2)
                    or (weights_vector is not None and len(weights_vector) >= 2)
                )
            )
        )
        if _need_vector_dispatch:
            if not _y_is_vector:
                # Wrap single-X as 1-element list so _draw_vector path is uniform.
                y_expr = [y_expr]
                if not isinstance(x_expr, list):
                    x_expr = [x_expr]
            # R4: facet=True + vector is undefined; fail-fast.
            if facet:
                raise ValueError(
                    "facet=True is not supported with vector expression. "
                    "Use a scalar expression with facet=True for subplot grids, "
                    "or a vector expression without facet for overlay."
                )
            # FIX1 B1a: forward every named param via tuple.
            vector_kwargs = dict(kwargs)
            _local = locals()
            for name in self._HIST_FORWARDED_NAMES:
                val = _local.get(name, _MISSING)
                if val is not _MISSING and (val is not None or name == 'facet_label_format'):
                    # PHASE_13_97: explicit facet_label_format=None forces
                    # legacy and must not collapse into omission/style inheritance.
                    # FIX1: auto_title=False is signature default, not user choice.
                    if name == 'auto_title' and val is False:
                        continue
                    vector_kwargs.setdefault(name, val)
            _fig_sf, _axes_sf, _stats_sf = self._draw_vector(
                y_expr, x_expr, self.hist,
                group_by=group_by, **vector_kwargs
            )
            self._maybe_attach_summary_fit(
                _stats_sf, summary_fit,
                group_by=group_by, facet_by=facet_by,
                expr_for_auto_title=expr)
            return _fig_sf, _axes_sf, _stats_sf
        
        col_expr = y_expr  # Use y (first part) as the variable
        
        # Phase 13.13.DF: Resolve axes for same=True
        resolved_ax, is_new = self._resolve_axes(same, ax)
        if is_new:
            self._reset_color_cycle()
            ax = None
        else:
            ax = resolved_ax
        # PHASE_13_111_DF CR-6: artists present before this call.
        self._snapshot_pre_call_artists(ax)
        
        # Phase 13.13.DF: Inject color and label for same=True
        # Phase 13.16.DF: _suppress_color_cycle flag (P1-2)
        # Phase 13.36.DF: color is now explicit param. Two changes:
        # (1) Assign to local `color`, not `kwargs['color']` (collision with
        #     explicit forwarding to draw_hist below).
        # (2) Skip auto-color when group_by is active — same rationale as
        #     DFDraw.profile() (preserves effective pre-13.36 behavior where
        #     auto-color was silently dropped in the grouped path).
        _suppress_color_cycle = kwargs.pop('_suppress_color_cycle', False)
        save_auto_title = auto_title
        if same:
            if (color is None and not _suppress_color_cycle
                    and group_by is None):
                color = self._resolve_identity_color(True, ax)  # PHASE_13_111_DF CR-2
            if 'label' not in kwargs and group_by is None:
                kwargs['label'] = self._auto_label(col_expr)
            # Suppress title handling — we do it in _handle_same_post
            if ax is not None and ax.get_title():
                title = None
                auto_title = False
        
        # Apply selection and sampling
        df = self._apply_selection(self.df, selection)
        df = self._apply_sampling(df, sample)

        # Phase 13.32.DF Sub-fix 3: validate facet_by_bins/_quantiles at entry
        self._validate_facet_by_binning(
            facet_by, facet_by_bins, facet_by_quantiles, df
        )
        
        # Evaluate expression if needed
        if col_expr not in df.columns:
            df = df.assign(**{col_expr: self._eval_column(col_expr)})
        
        # Apply duck-typed label lookup if not explicitly set
        if xlabel is None:
            duck_label = self._get_label(col_expr)
            if duck_label is not None:
                xlabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF

        # Phase 13.32.DF Sub-fix 3 (AD-79): facet_by-driven dispatch via the
        # channel framework. Takes precedence over legacy facet=True path.
        # x_expr for hist is None (1D), so we pass y_expr=col_expr.
        _effective_facet_by = facet_by
        if not _effective_facet_by and facet and group_by is not None:
            _effective_facet_by = 'group_by'  # AD-67 backward-compat
        if _effective_facet_by is not None:
            fig, axes, stats_dict = self._dispatch_faceted_render(
                df=df, x_expr=None, y_expr=col_expr,
                facet_by=_effective_facet_by, plot_kind='hist',
                # PHASE_13_116_DF S3: the facet coordinator owns the scope.
                group_by_scope=group_by_scope,
                _facet_legend_spec=_hist_legend_spec,
                bins=bins, range=range, norm=norm,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                group_by=group_by, top_k=top_k, ncols=ncols,
                sharex=sharex, sharey=sharey,
                auto_title=auto_title, selection=selection,
                stat_fields=stat_fields,
                nan_policy=nan_policy,
                # Phase 13.27.DF Commit 2 FIX1 (§7b): forward column-name weights
                weights=weights,
                facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                # Phase 13.41.DF v1.6 + FIX1: forward N-D axis-sharing controls
                share_x=share_x,
                share_y=share_y,
                share_across_figures=share_across_figures,
                # Phase 13.35.DF: forward float group_by binning + per-group
                # normalization to per-subplot draw_hist (BUG-013 fix T3).
                # Without these, the architect's call
                #   d.hist('x', group_by='z', group_by_bins=5, facet_by='sec')
                # loses group_by_bins between method-level explicit-param
                # consumption and per-subplot draw_hist invocation.
                group_by_bins=group_by_bins,
                group_by_quantiles=group_by_quantiles,
                hist_norm=hist_norm,
                min_entries=min_entries,
                # PHASE_13_86 Stage A: recursive named-parameter forwarding.
                # These already work in the canonical single-panel hist owner
                # and must reach every facet cell unchanged.
                color=color, marker=marker,
                hist_errors=hist_errors, linestyle_cycle=linestyle_cycle,
                time_format=time_format,
                # Phase 13.40.DF: cumulative must be explicit through faceted
                # dispatch (recursive QRC v1.32 #6 — every forwarding layer
                # must pass the named param explicitly). Locked by §9.CH.8.
                cumulative=cumulative,
                # Phase 13.42.DF: inline fits — recursive forwarding through facet
                fit=fit,
                # Phase 13.42.DF FIX2 (ADV-3): fit_textbox_kwargs paired
                # with fit= (R6 validator now requires explicit forwarding).
                fit_textbox_kwargs=fit_textbox_kwargs,
                # Phase 13.50.DF step 5 R-2 fix: summary_fit is a named param
                # on hist, so NOT in **kwargs after Python binding. Without
                # explicit forwarding, _dispatch_faceted_render never sees the
                # spec and the GridSpec slot for placement='pad'/'subfigure'
                # is never pre-planned.
                summary_fit=summary_fit,
                # PHASE_13_83 BUG-02: these are named hist() parameters, so
                # they are not present in **kwargs after Python binding.
                # Forward them explicitly so the facet coordinator can reuse
                # the existing histogram vector owner within each facet.
                selection_vector=selection_vector,
                weights_vector=weights_vector,
                selection_labels=selection_labels,
                weights_labels=weights_labels,
                selection_categorical=selection_categorical,
                weights_categorical=weights_categorical,
                vector_compose=vector_compose,
                delta_facet=delta_facet,
                **kwargs
            )
        # Facet mode (legacy path, same=True ignored in facet mode)
        elif facet and group_by is not None:
            from .facet import facet_hist
            fig, axes, stats_dict = facet_hist(
                df, col_expr, group_by,
                top_k=top_k, ncols=ncols, sharex=sharex, sharey=sharey,
                suptitle=title, bins=bins, range=range, norm=norm,
                stats=stats, xlabel=xlabel, ylabel=ylabel, **kwargs
            )
        else:
            # PHASE_13_111_DF CR-1/CR-2: the first histogram of a call gets its
            # colour before drawing, so its fit line and quantile markers share it.
            if (not same and color is None and not _suppress_color_cycle
                    and group_by is None):
                color = self._resolve_identity_color(False, ax)
            # Standard mode (single plot or overlay)
            fig, ax, stats_dict = draw_hist(
                df, col_expr,
                ax=ax, bins=bins, range=range, norm=norm, stats=stats,
                title=title, xlabel=xlabel, ylabel=ylabel,
                group_by=group_by, top_k=top_k,
                # Phase 13.12.DF v1.2: auto-title
                auto_title=auto_title, selection=selection,
                # Phase 13.18.DF: robust statistics
                stat_fields=stat_fields,
                # Phase 13.28.DF: NaN/inf filter policy
                nan_policy=nan_policy,
                # Phase 13.27.DF Commit 2 FIX1 (§7b): column-name weights
                weights=weights,
                # Phase 13.35.DF: float group_by binning + per-group normalization
                group_by_bins=group_by_bins,
                group_by_quantiles=group_by_quantiles,
                hist_norm=hist_norm,
                min_entries=min_entries,
                # Phase 13.36.DF: user style overrides (color → draw_hist;
                # marker flows via **kwargs after FORWARDED_NAMES, popped at
                # _draw_hist_grouped first line). Without explicit forward,
                # consumed by DFDraw.hist signature and lost.
                color=color,
                marker=marker,
                # Phase 13.37.DF: Poisson error bars + linestyle cycle mode.
                hist_errors=hist_errors,
                linestyle_cycle=linestyle_cycle,
                # Phase 13.39.DF: time-axis formatting
                time_format=time_format,
                # Phase 13.40.DF: cumulative histogram (explicit forward)
                cumulative=cumulative,
                # Phase 13.42.DF: inline fits (QRC v1.32 #6 recursive forwarding)
                fit=fit,
                fit_textbox_kwargs=fit_textbox_kwargs,
                **kwargs
            )
            axes = ax
            
            # Phase 13.13.DF: Post-draw handling for same=True
            self._handle_same_post(
                ax, same, save_auto_title, selection,
                y_name=col_expr
            )
        
        # Save if requested
        if save:
            fig.savefig(save, dpi=get_style_value("figure.dpi", 100), 
                       bbox_inches="tight")
        
        self._maybe_attach_summary_fit(
            stats_dict, summary_fit,
            group_by=group_by, facet_by=facet_by,
            expr_for_auto_title=expr,
            # Phase 13.50 step 5: route to in-slot renderer when
            # placement="pad"/"subfigure" pre-planned a GridSpec slot.
            fig=fig)
        # Phase 13.50.DF step 4 — apply legend mode AFTER dispatch +
        # summary_fit. Both legend= and show_legend= are Pattern A
        # (popped at this layer; NOT in _*_FORWARDED_NAMES). Normalizer
        # returns None for "no override", in which case applier no-ops.
        if _effective_facet_by is not None:
            # PHASE_13_107_DF: the coordinator owns a shared Figure legend.
            _apply_cell_legend_mode(fig, _hist_legend_spec)
        else:
            _apply_legend_mode(fig, _hist_legend_spec)
        return fig, axes, stats_dict
    
    @_with_label_post_steps
    @_with_group_legend_title
    def scatter(
        self,
        expr: str,
        selection: Optional[Union[str, np.ndarray, callable]] = None,
        sample: Optional[int] = None,
        color: Optional[Union[str, np.ndarray]] = None,
        size: Optional[Union[str, float, np.ndarray]] = None,
        marker: Optional[str] = None,
        stats: Optional[Union[bool, List[str]]] = None,
        title: Optional[str] = None,
        # Phase 13.54.DF: BUG_dfdraw_20260609_scatter_auto_title — add the
        # named parameter here so the scalar dispatch path forwards it to
        # draw_scatter() (which now accepts it). Prior to Phase 13.54 the
        # absence of this parameter meant the scalar code path silently
        # dropped auto_title= via the L1621 strip; the vector path was
        # also blocked because draw_scatter()'s signature lacked it.
        auto_title: Union[bool, str] = False,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        ax=None,
        save: Optional[str] = None,
        group_by: Optional[str] = None,
        facet: bool = False,
        ncols: Optional[int] = None,
        sharex: bool = True,
        sharey: bool = True,
        top_k: Optional[int] = None,
        cmap: Optional[str] = None,
        colorbar: bool = True,
        clabel: Optional[str] = None,
        jitter: Optional[Union[bool, float, Tuple[float, float]]] = None,
        # Phase 13.13.DF: same=True (AD-15)
        same: bool = False,
        # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        nan_policy: str = "filter",
        # Phase 13.32.DF Sub-fix 3 (AD-79): extend AD-78 facet_by column-mode to scatter
        facet_by: Optional[Union[str, List[str]]] = None,
        facet_by_bins: Optional[Union[int, List[Optional[int]]]] = None,
        facet_by_quantiles: Optional[Union[int, List]] = None,
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        share_x: str = 'all',
        share_y: str = 'all',
        share_across_figures: bool = True,
        # Phase 13.38.DF: scatter error bars (column name or df.eval() expression).
        # When either is set, render via ax.errorbar() instead of ax.scatter().
        # NaN/inf policy in _eval_error(): raise on 100% non-finite, warn at >50%,
        # silent zeroing at <=50%. Locked by §9.SE.6 (3-part).
        xerr: Optional[str] = None,
        yerr: Optional[str] = None,
        time_format: Optional[str] = None,  # Phase 13.39.DF: time-axis formatting
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        # AD-61, AD-62, AD-65, AD-66, AD-67. Method body wiring lands in Turn 3.
        # NB: weights_vector is accepted to honor uniform-API contract (A-1), but
        # has no rendering effect on scatter — proposal §5.5; one-time UserWarning
        # emitted in Turn 3 implementation.
        selection_vector: Optional[List[str]] = None,
        weights_vector: Optional[List[str]] = None,
        selection_labels: Optional[List[str]] = None,
        weights_labels: Optional[List[str]] = None,
        selection_categorical: bool = False,
        weights_categorical: bool = False,
        vector_compose: str = "inner",
        delta_facet: Optional[str] = None,
        # Phase 13.42.DF: Inline fit specification
        fit: Optional[Union[str, Dict, Callable, List]] = None,
        # Phase 13.42.DF FIX2 (ADV-3, Sonnet55 P2-2 carry-forward):
        # per-call fit textbox formatting overrides. Pattern B —
        # forwarded inward; consumed by inner draw_hist/profile/scatter
        # via render_fit_textbox.
        fit_textbox_kwargs: Optional[Dict] = None,
        # Phase 13.43.DF v1.2 (architect OQ-A1): standalone summary fit
        # figures (table + params trend). Pattern A — outer-layer
        # consume: popped from kwargs at THIS layer and rendered AFTER
        # _dispatch_faceted_render returns, NEVER forwarded into the
        # faceted renderer. NOT in _*_FORWARDED_NAMES (would fail R6
        # validator). See §4.2 / §9.1 of the v1.2 proposal.
        summary_fit: Optional[Union[str, List[str], Dict]] = None,
        # Phase 13.50.DF step 4 — see draw() signature for full rationale.
        legend: Optional[Union[bool, str, Dict]] = None,
        show_legend: Optional[bool] = None,
        **kwargs
    ) -> DrawResult:
        """
        Draw scatter plot.
        
        Parameters
        ----------
        expr : str
            Expression in "y:x" format.
        selection : optional
            Data selection/cut.
        sample : int, optional
            Max points to plot.
        color : str, array, optional
            Color mapping column or fixed color.
        size : str, float, optional
            Size mapping column or fixed size.
        marker : str, optional
            Marker style.
        stats : bool or list, optional
            Show stats box.
        title : str, optional
            Plot title.
        xlabel, ylabel : str, optional
            Axis labels.
        ax : Axes, optional
            Existing axes.
        save : str, optional
            Save path.
        group_by : str, optional
            Column for grouping.
        facet : bool, default False
            Create subplots for groups (requires group_by).
        ncols : int, optional
            Number of columns for facet grid.
        sharex : bool, default True
            Share x-axis in facet mode.
        sharey : bool, default True
            Share y-axis in facet mode.
        top_k : int, optional
            Show only top K groups.
        cmap : str, optional
            Colormap name.
        colorbar : bool, default True
            Show colorbar.
        clabel : str, optional
            Colorbar label.
        jitter : bool, float, or tuple, optional
            Add jitter to points.
        same : bool, default False
            If True, overlay on last axes. Phase 13.13.DF (AD-15).
        **kwargs
            Additional arguments to plt.scatter().
        
        Returns
        -------
        tuple
            (fig, ax, stats_dict)
        """
        from .plots.scatter import draw_scatter

        # Phase 13.57.DF AF-2' (K-1/K-3): C-7 typo guard extended to the
        # typed-method surface. Pre-13.57, a misspelled or inapplicable
        # kwarg on this surface bypassed the draw()-level guard and crashed
        # inside matplotlib (Line2D.set()/PathCollection.set()) or dropped
        # silently. Close-match -> error naming the proper parameter
        # (architect K-2 Option A); inapplicable dfdraw-semantic kwarg ->
        # clean error; genuinely unknown -> warning.
        if kwargs:
            self._kwarg_typo_guard(kwargs, method='scatter')
        # Figure-level categorical legends currently belong to 2-D/3-D
        # facets. Fail loudly on scalar use, never leak to ax.scatter().
        if not (isinstance(facet_by, list) and len(facet_by) in (2, 3)):
            if (kwargs.get('color_display') is not None
                    or kwargs.get('max_legend_categories') is not None):
                raise ValueError(
                    'color_display/max_legend_categories require '
                    'facet_by=[row_dimension, column_dimension] '
                    '(optionally a third figure dimension)')
            kwargs.pop('color_display', None)
            kwargs.pop('max_legend_categories', None)


        # PHASE_13_86 Stage A: faceted scatter has no safe multi-branch
        # selection/weights-vector owner.  The previous behavior silently
        # collapsed the request to scalar semantics (and could draw excluded
        # rows).  Bounded Stage-A policy is an explicit refusal; single-panel
        # historical behavior remains unchanged and is documented in the CRR.
        _has_effective_facet = (
            facet_by is not None or (facet and group_by is not None)
        )
        if _has_effective_facet:
            if selection_vector is not None and len(selection_vector) >= 2:
                raise ValueError(
                    "scatter facet composition with multi-branch "
                    "selection_vector is unsupported in PHASE_13_86 Stage A; "
                    "refusing rather than silently drawing scalar/wrong rows"
                )
            if weights_vector is not None and len(weights_vector) >= 2:
                raise ValueError(
                    "scatter facet composition with multi-branch "
                    "weights_vector is unsupported in PHASE_13_86 Stage A; "
                    "scatter has no per-panel statistical-weight owner"
                )

        # Phase 13.27.DF Commit 2 (v1.2 §5.5, §9.WDS.1): weights_vector has no
        # effect on scatter (point-size weighting deferred to Phase E). Emit
        # one-time UserWarning at method entry — fires for both single-Y scalar
        # path AND vector path, ensuring users see the message regardless of
        # whether _draw_vector is engaged. The kwarg is silently dropped after.
        if weights_vector is not None:
            import warnings as _warnings
            _warnings.warn(
                "weights_vector has no effect on scatter (point-size weighting "
                "deferred to Phase E)",
                UserWarning,
                stacklevel=2,
            )
            weights_vector = None

        # PHASE_13_83 BUG-01: selection singleton lowering applies to scatter;
        # weights deliberately do not, preserving scatter's existing deferred
        # weights policy above.
        (selection, _unused_weights, selection_vector, _unused_wv,
         selection_labels, _unused_wlabels) = self._lower_singleton_vectors(
            selection=selection, weights=None,
            selection_vector=selection_vector, weights_vector=None,
            selection_labels=selection_labels, weights_labels=None,
        )

        # Phase 13.27 Commit 2 FIX1-pending guard (Sonnet52_R1 P1-2 / Hard
        # Constraint §3) REMOVED in FIX1 §7a: single-Y + selection_vector now
        # engages vector mode below. The earlier `weights_vector` warning
        # block (Phase E deferral — point-size weighting) is preserved.

        # Parse expression
        y_expr, x_expr = self._parse_expr(expr)

        # Phase 13.16.DF: Vector dispatch
        # Phase 13.16.DF FIX1: tuple-driven forwarding via _SCATTER_FORWARDED_NAMES
        # + R4 fail-fast guard on facet=True + vector.
        # Phase 13.27.DF Commit 2 FIX1 (§7a): single-Y + selection_vector
        # also engages vector mode.
        _y_is_vector = isinstance(y_expr, list)
        # PHASE_13_86 Stage B / B6: scatter expression-vector × facet has no
        # canonical per-cell expression-vector owner.  Refuse explicitly; do
        # not let generic vector overlay recurse into facet axes.
        if _y_is_vector and facet_by is not None:
            raise NotImplementedError(
                "scatter expression-vector × facet_by is not supported in "
                "PHASE_13_86 Stage B; profile is the supported vector-facet "
                "owner"
            )
        # Phase 13.27.DF Commit 2 FIX1 (§7a): see note in hist()/profile().
        _column_mode_facet = (facet_by is not None and facet_by != 'vector')
        _need_vector_dispatch = (
            _y_is_vector
            or (
                not _column_mode_facet
                and (selection_vector is not None and len(selection_vector) >= 2)
            )
            # weights_vector is already None by here (warn-then-drop above)
        )
        if _need_vector_dispatch:
            if not _y_is_vector:
                y_expr = [y_expr]
                if not isinstance(x_expr, list):
                    x_expr = [x_expr]
            if x_expr[0] is None:
                raise ValueError(
                    f"Scatter plot requires 'y:x' format, got vector 1D '{expr}'"
                )
            # R4: facet=True + vector is undefined; fail-fast.
            if facet:
                raise ValueError(
                    "facet=True is not supported with vector expression. "
                    "Use a scalar expression with facet=True for subplot grids, "
                    "or a vector expression without facet for overlay."
                )
            # FIX1 B1a: forward every named param via tuple.
            vector_kwargs = dict(kwargs)
            _local = locals()
            for name in self._SCATTER_FORWARDED_NAMES:
                val = _local.get(name, _MISSING)
                if val is not _MISSING and val is not None:
                    vector_kwargs.setdefault(name, val)
            _fig_sf, _axes_sf, _stats_sf = self._draw_vector(
                y_expr, x_expr, self.scatter,
                group_by=group_by, **vector_kwargs
            )
            self._maybe_attach_summary_fit(
                _stats_sf, summary_fit,
                group_by=group_by, facet_by=facet_by,
                expr_for_auto_title=expr)
            return _fig_sf, _axes_sf, _stats_sf
        
        if x_expr is None:
            raise ValueError(
                f"Scatter plot requires 'y:x' format, got '{expr}'"
            )
        
        # Phase 13.13.DF: Resolve axes for same=True
        resolved_ax, is_new = self._resolve_axes(same, ax)
        if is_new:
            self._reset_color_cycle()
            ax = None
        else:
            ax = resolved_ax
        # PHASE_13_111_DF CR-6: artists present before this call.
        self._snapshot_pre_call_artists(ax)
        
        # Phase 13.13.DF: Inject color and label for same=True
        # Phase 13.16.DF: _suppress_color_cycle flag (P1-2)
        _suppress_color_cycle = kwargs.pop('_suppress_color_cycle', False)
        if same:
            if color is None and not _suppress_color_cycle:
                # PHASE_13_112_DF F-1: through the resolver, so a chain
                # continued by a new drawer keeps its colour state.
                color = self._resolve_identity_color(True, ax)
            if 'label' not in kwargs and group_by is None:
                kwargs['label'] = self._auto_label(y_expr, x_expr)
            # Suppress title — handled in _handle_same_post
            if ax is not None and ax.get_title():
                title = None
        
        # Apply selection and sampling
        df = self._apply_selection(self.df, selection)
        df = self._apply_sampling(df, sample)

        # Phase 13.32.DF Sub-fix 3: validate facet_by_bins/_quantiles at entry
        self._validate_facet_by_binning(
            facet_by, facet_by_bins, facet_by_quantiles, df
        )
        
        # Evaluate expressions if needed
        if y_expr not in df.columns:
            df = df.assign(**{y_expr: self._eval_column(y_expr)})
        if x_expr not in df.columns:
            df = df.assign(**{x_expr: self._eval_column(x_expr)})

        # Apply duck-typed label lookup if not explicitly set
        if xlabel is None:
            duck_label = self._get_label(x_expr)
            if duck_label is not None:
                xlabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF
        if ylabel is None:
            duck_label = self._get_label(y_expr)
            if duck_label is not None:
                ylabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF

        # Phase 13.32.DF Sub-fix 3 (AD-79): facet_by-driven dispatch via the
        # channel framework. Takes precedence over legacy facet=True path.
        _effective_facet_by = facet_by
        if not _effective_facet_by and facet and group_by is not None:
            _effective_facet_by = 'group_by'  # AD-67 backward-compat
        if _effective_facet_by is not None:
            fig, axes, stats_dict = self._dispatch_faceted_render(
                df=df, x_expr=x_expr, y_expr=y_expr,
                facet_by=_effective_facet_by, plot_kind='scatter',
                color=color, size=size, marker=marker,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                # Phase 13.54.DF: BUG_dfdraw_20260609_scatter_auto_title —
                # forward auto_title= through the faceted scatter path
                # (mirror of hist2d at drawer.py:~6669). Without this the
                # faceted scatter would silently drop auto_title even
                # though the standard path now honors it.
                auto_title=auto_title,
                group_by=group_by, top_k=top_k, ncols=ncols,
                sharex=sharex, sharey=sharey,
                cmap=cmap, colorbar=colorbar, clabel=clabel, jitter=jitter,
                selection=selection,
                nan_policy=nan_policy,
                # PHASE_13_86 Stage A: these named scatter parameters already
                # have canonical single-panel owners; preserve them per facet.
                xerr=xerr, yerr=yerr, time_format=time_format,
                facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                # Phase 13.41.DF v1.6 + FIX1: forward N-D axis-sharing controls
                share_x=share_x,
                share_y=share_y,
                share_across_figures=share_across_figures,
                # Phase 13.42.DF: inline fits
                fit=fit,
                fit_textbox_kwargs=fit_textbox_kwargs,
                # Phase 13.50.DF step 5 R-2 fix: summary_fit MUST be
                # explicitly forwarded — it is a named param on
                # hist/scatter/profile, so it is NOT in **kwargs after
                # Python signature binding. Without this, _dispatch_faceted_render
                # never sees the spec and cannot pre-plan the GridSpec slot for
                # placement="pad"/"subfigure". Same fix shape as Phase 13.43 R-2
                # at the outer draw→inner-dispatch boundary.
                summary_fit=summary_fit,
                **kwargs
            )
        # Facet mode (legacy path, same=True ignored in facet mode)
        elif facet and group_by is not None:
            from .facet import facet_scatter
            fig, axes, stats_dict = facet_scatter(
                df, x_expr, y_expr, group_by,
                top_k=top_k, ncols=ncols, sharex=sharex, sharey=sharey,
                suptitle=title, color=color, size=size, marker=marker,
                stats=stats, xlabel=xlabel, ylabel=ylabel,
                cmap=cmap, colorbar=colorbar, clabel=clabel,
                jitter=jitter, **kwargs
            )
        else:
            # Standard mode (single plot or overlay)
            fig, ax, stats_dict = draw_scatter(
                df, x_expr, y_expr,
                ax=ax, color=color, size=size, marker=marker,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                # Phase 13.54.DF: BUG_dfdraw_20260609_scatter_auto_title —
                # forward the named param so the standard scalar path
                # produces auto-titles like hist/profile (G1.04 in the
                # ADF gallery).
                auto_title=auto_title,
                group_by=group_by, top_k=top_k, cmap=cmap, colorbar=colorbar,
                clabel=clabel, jitter=jitter,
                # Phase 13.28.DF: NaN/inf filter policy
                nan_policy=nan_policy,
                # Phase 13.38.DF: scatter error bars
                xerr=xerr, yerr=yerr,
                # Phase 13.39.DF: time-axis formatting
                time_format=time_format,
                # Phase 13.42.DF: inline fits
                fit=fit,
                fit_textbox_kwargs=fit_textbox_kwargs,
                **kwargs
            )
            axes = ax
            
            # Phase 13.13.DF: Post-draw handling for same=True
            self._handle_same_post(
                ax, same, False, selection,
                y_name=y_expr, x_name=x_expr
            )
        
        # Save if requested
        if save:
            fig.savefig(save, dpi=get_style_value("figure.dpi", 100),
                       bbox_inches="tight")
        
        self._maybe_attach_summary_fit(
            stats_dict, summary_fit,
            group_by=group_by, facet_by=facet_by,
            expr_for_auto_title=expr,
            # Phase 13.50 step 5: route to in-slot renderer when
            # placement="pad"/"subfigure" pre-planned a GridSpec slot.
            fig=fig)
        # Phase 13.50.DF step 4 — apply legend mode AFTER dispatch +
        # summary_fit. Both legend= and show_legend= are Pattern A
        # (popped at this layer; NOT in _*_FORWARDED_NAMES). Normalizer
        # returns None for "no override", in which case applier no-ops.
        _apply_legend_mode(fig, _normalize_legend_spec(legend, show_legend))
        return fig, axes, stats_dict
    
    def explain(
        self, expr, type="profile", *, view="effective", format="dict",
        door="draw", **kwargs
    ):
        """Explain a dfdraw request without drawing anything.

        Experimental diagnostic API introduced by PHASE_13_82_DF. The schema
        may grow while the phase remains open. Gate 1A / CRR-1 exposes the
        static SUPPLIED and EFFECTIVE views for representative profile
        semantics; data-derived RESOLVED semantics remain a later CRR.

        Parameters
        ----------
        expr : str
            dfdraw expression, for example ``"y:x"``.
        type : str, default "profile"
            Plot family. Gate 1A currently supports ``"profile"`` only.
        view : {"supplied", "effective", "resolved", "all"}
            ``"supplied"`` records only what the request supplied.
            ``"effective"`` additionally applies static configuration/default
            and contract lowering. ``"resolved"`` and ``"all"`` are reserved
            for the later resolved/runtime CRR and fail loudly for now.
        format : {"dict", "pretty"}, default "dict"
            Machine-readable nested data or a human-readable rendering of the
            same description.
        door : {"draw", "profile"}, default "draw"
            Public frontend whose contract is being described. The explicit
            door exists for declared-equivalence calibration; it does not run
            either frontend.
        **kwargs
            Plot options to describe. No figure is rendered and no global
            configuration or input data is mutated.

        Notes
        -----
        ``explain`` describes contract/current-implementation state; it is not
        an independent correctness oracle. PHASE_13_81 owns those oracles.
        Known product defects remain visible as ``KNOWN_GAP`` with evidence
        rather than being normalized away.
        """
        allowed_views = ("supplied", "effective", "resolved", "all")
        if view not in allowed_views:
            raise ValueError(
                f"unknown explain view {view!r}; expected one of "
                f"{allowed_views}"
            )
        if view in ("resolved", "all"):
            raise NotImplementedError(
                f"explain view={view!r} is reserved for the resolved/runtime "
                "Gate-1A CRR-2; use view='supplied' or view='effective'"
            )

        allowed_formats = ("dict", "pretty")
        if format not in allowed_formats:
            raise ValueError(
                f"unknown explain format {format!r}; expected one of "
                f"{allowed_formats}"
            )

        allowed_doors = ("draw", "profile")
        if door not in allowed_doors:
            raise ValueError(
                f"unknown explain door {door!r}; expected one of "
                f"{allowed_doors}"
            )

        description = self._explain(
            expr, type=type, view=view, door=door, **kwargs
        )
        if format == "dict":
            return description.as_dict()
        return description.pretty()

    def _explain(
        self, expr, type="profile", *, view="effective", door="draw", **kwargs
    ):
        """Build the current Gate-1A static semantic description.

        This function is deliberately data-free. It reuses the Stage-A field
        declarations/resolution owner for configuration-backed fields and
        existing pure parsing/composition helpers for static lowering. It does
        not inspect facet/group membership, axes state, or any other live
        production resolution; those belong to Gate-1A CRR-2.
        """
        from .plots._semantic import (
            PROFILE_STATIC_FIELDS,
            CONTRACT_REFUSE_BY_DESIGN,
            CONTRACT_UNRESOLVED,
            Description,
            IMPLEMENTATION_KNOWN_GAP,
            IMPLEMENTATION_PASSING,
            IMPLEMENTATION_REFUSES_CORRECTLY,
            IMPLEMENTATION_UNMEASURED,
            record_supplied_fields,
            resolve_fields,
        )

        if type != "profile":
            raise NotImplementedError(
                f"_explain currently covers type='profile' only; got "
                f"{type!r}. PHASE_13_82_DF Gate 1A."
            )
        if door == "profile" and type != "profile":
            raise ValueError("door='profile' requires type='profile'")

        modeled_args = {
            *(spec.arg for spec in PROFILE_STATIC_FIELDS),
            "selection",
            "selection_vector",
            "vector_compose",
            "group_by",
            "group_by_bins",
            "group_by_quantiles",
            "normalize",
        }
        unknown_args = sorted(set(kwargs) - modeled_args)
        if unknown_args:
            raise NotImplementedError(
                "Gate-1A CRR-1 does not yet describe these profile options: "
                + ", ".join(unknown_args)
            )

        d = Description(view=view, door=door)
        d.record_semantic("request.expr", expr)
        d.record_semantic("request.type", type)
        d.record_semantic("request.equivalence_domain", "profile")

        if view == "supplied":
            record_supplied_fields(PROFILE_STATIC_FIELDS, kwargs, d)
        elif view == "effective":
            resolve_fields(PROFILE_STATIC_FIELDS, kwargs, description=d)
        else:
            raise ValueError(f"unsupported private explain view {view!r}")

        # Selection / branch semantics (S3).  The production iteration helper
        # is the single owner of vector cardinality/composition/refusal rules.
        # Explain derives its coordinate description from those returned
        # indices instead of re-implementing the same decisions.
        selection = kwargs.get("selection")
        selection_vector = kwargs.get("selection_vector")
        if selection is not None:
            d.record_semantic("selection.scalar", selection)
        if selection_vector is not None:
            sv = list(selection_vector)
            vector_compose = kwargs.get("vector_compose", "inner")
            parsed_y, _ = self._parse_expr(expr)
            n_y = len(parsed_y) if isinstance(parsed_y, list) else 1

            try:
                iteration_indices = self._compute_vector_iteration_indices(
                    n_y=n_y,
                    selection_vector=sv,
                    weights_vector=None,
                    vector_compose=vector_compose,
                )
            except ValueError as exc:
                d.record_semantic("selection.vector", sv)
                d.record_semantic("composition.vector_compose", vector_compose)
                # The existing production owner defines this request as a
                # refusal (empty vector, inner-cardinality mismatch, invalid
                # composition mode).  Describe the refusal; do not invent an
                # explain-only branch state.
                d.record_semantic("composition.refusal_reason", str(exc))
                d.set_status(
                    contract_status=CONTRACT_REFUSE_BY_DESIGN,
                    implementation_status=IMPLEMENTATION_REFUSES_CORRECTLY,
                )
            else:
                sel_order = []
                for _, sel_idx, _ in iteration_indices:
                    if sel_idx is not None and sel_idx not in sel_order:
                        sel_order.append(sel_idx)

                if len(sv) == 1:
                    if view == "supplied":
                        d.record_semantic("selection.vector", sv)
                    # AD-67 contract: one-element vector lowers to scalar at
                    # zero channel cost.  The iteration owner confirms there
                    # is no active selection-vector coordinate (all sel_idx
                    # are None).  PHASE_13_83 repaired the historical ORACLE-01
                    # product gap, so the lowered request is now PASSING.
                    if view == "effective":
                        d.record_semantic(
                            "selection.scalar",
                            self._combine_selections(selection, sv[0]),
                        )
                        d.record_semantic(
                            "selection.lowered_from", "selection_vector"
                        )
                        d.record_semantic("selection.vector_channel_cost", 0)
                    d.set_status(
                        implementation_status=IMPLEMENTATION_PASSING,
                    )
                else:
                    d.record_semantic("selection.vector", sv)
                    d.record_semantic("composition.vector_compose", vector_compose)
                if sel_order and view == "effective":
                    d.record_semantic(
                        "coordinates.branch",
                        {
                            "kind": "selection_vector",
                            "cardinality": len(sel_order),
                            "order": sel_order,
                        },
                    )
                    d.record_semantic(
                        "composition.iteration_count", len(iteration_indices)
                    )

        # Group identity (S6). CRR-1 describes only the supplied/effective
        # coordinate contract; concrete labels/membership are CRR-2.  Companion
        # kwargs are never silently omitted: if bins/quantiles are supplied
        # without group_by, the current contract is not established, so the
        # diagnostic says UNRESOLVED/UNMEASURED explicitly.
        group_by = kwargs.get("group_by")
        group_by_bins = kwargs.get("group_by_bins")
        group_by_quantiles = kwargs.get("group_by_quantiles")
        if group_by is not None:
            group_desc = {"expression": group_by}
            if group_by_bins is not None:
                group_desc["bins"] = group_by_bins
            if group_by_quantiles is not None:
                group_desc["quantiles"] = group_by_quantiles
            d.record_semantic("coordinates.group", group_desc)
        elif group_by_bins is not None or group_by_quantiles is not None:
            if group_by_bins is not None:
                d.record_semantic("grouping.bins", group_by_bins)
            if group_by_quantiles is not None:
                d.record_semantic("grouping.quantiles", group_by_quantiles)
            d.record_semantic("grouping.parent", None)
            d.record_semantic(
                "grouping.note",
                "group_by_bins/group_by_quantiles supplied without group_by; "
                "contract not yet specified",
            )
            d.set_status(
                contract_status=CONTRACT_UNRESOLVED,
                implementation_status=IMPLEMENTATION_UNMEASURED,
            )

        # Derived transform / declared-door calibration (S7). This records the
        # contract on both doors. PHASE_13_83 repaired the historical ORACLE-05
        # top-level bracket-vector delta routing gap; delta now passes on both
        # declared-equivalent profile doors.
        normalize = kwargs.get("normalize")
        if normalize is not None:
            d.record_semantic("transform.normalize", normalize)
            parsed_y, _ = self._parse_expr(expr)
            bracket_vector = isinstance(parsed_y, list) and len(parsed_y) >= 2
            if bracket_vector and door == "draw":
                if normalize == "delta":
                    d.set_status(
                        implementation_status=IMPLEMENTATION_PASSING,
                    )
                else:
                    # The repaired ORACLE-05 contract establishes the delta
                    # case only. Other normalize modes remain unmeasured here.
                    d.set_status(
                        implementation_status=IMPLEMENTATION_UNMEASURED
                    )
            elif bracket_vector and door == "profile":
                # ORACLE-05 includes the typed-profile positive control for
                # the repaired delta case. Other modes remain unmeasured here.
                d.set_status(
                    implementation_status=(
                        IMPLEMENTATION_PASSING
                        if normalize == "delta"
                        else IMPLEMENTATION_UNMEASURED
                    )
                )

        return d

    @_with_label_post_steps
    @_with_group_legend_title
    def profile(
        self,
        expr: str,
        selection: Optional[Union[str, np.ndarray, callable]] = None,
        sample: Optional[int] = None,
        bins: Optional[Union[int, List[int]]] = None,
        bins2: Optional[int] = None,  # Phase 13.39.DF: y-axis bin count for 2D profile
        time_format: Optional[str] = None,  # Phase 13.39.DF: time-axis formatting
        range: Optional[Tuple[float, float]] = None,
        error: Optional[str] = None,   # FIX1: None → resolve per context
        stats: Optional[Union[bool, List[str]]] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        ax=None,
        save: Optional[str] = None,
        group_by: Optional[str] = None,
        facet: bool = False,
        ncols: Optional[int] = None,
        sharex: bool = True,
        sharey: bool = True,
        top_k: Optional[int] = None,
        # Phase 13.12.DF: New parameters
        return_data: bool = False,
        min_entries: int = 3,
        group_by_bins: Optional[int] = None,
        group_by_quantiles: Optional[int] = None,
        sort_groups: bool = True,
        # Phase 13.12.DF v1.1: Weights support
        weights: Optional[str] = None,
        # Phase 13.12.DF v1.2: Auto-title
        auto_title: Union[bool, str] = False,
        # Phase 13.13.DF: same=True (AD-15)
        same: bool = False,
        # Phase 13.18.DF: Robust statistics
        stat_fields: Optional[Union[str, List[str]]] = None,
        # Phase 13.25.DF (Phase A): Quantile rendering
        quantiles: Optional[List[float]] = None,
        central: Optional[str] = None,
        quantile_mode: str = "auto",
        # Phase 13.26.DF (Phase B): Channel-aware quantile rendering
        quantile_style: Optional[str] = None,
        # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        nan_policy: str = "filter",
        # Phase 13.27.DF (Phase D): Facet routing through channel framework (AD-61, AD-67)
        facet_by: Optional[Union[str, List[str]]] = None,
        # Phase 13.32.DF Sub-fix 3 (AD-79): symmetric binning on facet_by axis
        facet_by_bins: Optional[Union[int, List[Optional[int]]]] = None,
        facet_by_quantiles: Optional[Union[int, List]] = None,
        facet_label_format: Any = _FACET_LABEL_FORMAT_UNSET,  # PHASE_13_97_DF
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        share_x: str = 'all',
        share_y: str = 'all',
        share_across_figures: bool = True,
        # Phase 13.27.DF Commit 2 (Phase D): selection/weights vectors + per-curve label management
        # AD-61, AD-62, AD-65, AD-66, AD-67. Method body wiring lands in Turn 3.
        selection_vector: Optional[List[str]] = None,
        weights_vector: Optional[List[str]] = None,
        selection_labels: Optional[List[str]] = None,
        weights_labels: Optional[List[str]] = None,
        selection_categorical: bool = False,
        weights_categorical: bool = False,
        vector_compose: str = "inner",
        delta_facet: Optional[str] = None,
        # Phase 13.33.DF: Normalized differential profiles (AD-80/81/82)
        # When set, profile() requires exactly 2 vector elements (vector[0]=signal,
        # vector[1]=reference per AD-80) and renders a bottom panel showing the
        # differential transform of the two. Mutually exclusive with same=True
        # (the diff panel can't share an existing figure). See
        # PHASE_13_33_DF_v1_1_Proposal_NormalizedDifferentialProfiles.md.
        normalize: Optional[Union[str, "callable"]] = None,
        normalize_layout: str = "overlay+diff",
        # Phase 13.36.DF: user style overrides for group_by path (BUG-013 fix).
        # When passed, applies uniformly to ALL groups in the call (overrides
        # the per-group auto-cycle). None = use auto-cycle (default).
        # See PHASE_13_36_DF_v1_2_Proposal_UserStyleOverride.md.
        color: Optional[str] = None,
        marker: Optional[str] = None,
        markersize: Optional[float] = None,
        # Phase 13.37.DF: per-group linestyle cycling mode flag. Composes with
        # Phase 13.36 sentinel (user explicit linestyle= wins via
        # _ud_user_linestyle capture).
        linestyle_cycle: bool = False,
        # Phase 13.42.DF: Inline fit specification
        fit: Optional[Union[str, Dict, Callable, List]] = None,
        # Phase 13.42.DF FIX2 (ADV-3, Sonnet55 P2-2 carry-forward):
        # per-call fit textbox formatting overrides. Pattern B —
        # forwarded inward; consumed by inner draw_hist/profile/scatter
        # via render_fit_textbox.
        fit_textbox_kwargs: Optional[Dict] = None,
        # Phase 13.43.DF v1.2 (architect OQ-A1): standalone summary fit
        # figures (table + params trend). Pattern A — outer-layer
        # consume: popped from kwargs at THIS layer and rendered AFTER
        # _dispatch_faceted_render returns, NEVER forwarded into the
        # faceted renderer. NOT in _*_FORWARDED_NAMES (would fail R6
        # validator). See §4.2 / §9.1 of the v1.2 proposal.
        summary_fit: Optional[Union[str, List[str], Dict]] = None,
        # Phase 13.50.DF step 4 — see draw() signature for full rationale.
        legend: Optional[Union[bool, str, Dict]] = None,
        show_legend: Optional[bool] = None,
        group_by_scope: str = "auto",  # PHASE_13_95 deterministic compatibility policy
        stat_list: Optional[List[str]] = None,  # PHASE_13_96 existing statistic curves
        **kwargs
    ) -> DrawResult:
        """
        Draw profile plot (mean of y vs binned x).
        
        Parameters
        ----------
        expr : str
            Expression in "y:x" format.
        selection : optional
            Data selection/cut.
        sample : int, optional
            Max points to use.
        bins : int, optional
            Number of bins for x.
        range : tuple, optional
            (min, max) range for x.
        error : str, default "sem"
            Error type: "sem", "std", "none".
        stats : bool or list, optional
            Show stats box.
        title : str, optional
            Plot title.
        xlabel, ylabel : str, optional
            Axis labels.
        ax : Axes, optional
            Existing axes.
        save : str, optional
            Save path.
        group_by : str, optional
            Column for grouping.
        facet : bool, default False
            Create subplots for groups (requires group_by).
        ncols : int, optional
            Number of columns for facet grid.
        sharex : bool, default True
            Share x-axis in facet mode.
        sharey : bool, default True
            Share y-axis in facet mode.
        top_k : int, optional
            Show only top K groups.
        return_data : bool, default False
            If True, include 'profile_data' DataFrame in stats_dict.
            Phase 13.12.DF F1.
        min_entries : int, default 3
            Minimum entries per bin to be plotted. Bins with fewer entries
            are excluded from the plot but included in profile_data.
            AD-1: default=3 for stable error bars. Phase 13.12.DF F2.
        group_by_bins : int, optional
            Number of equal-width bins for float group_by column.
            Mutually exclusive with group_by_quantiles. Phase 13.12.DF F3.
        group_by_quantiles : int, optional
            Number of equal-count quantile bins for float group_by column.
            Mutually exclusive with group_by_bins. Phase 13.12.DF F3.
        group_by_scope : {'auto', 'global', 'facet'}, default 'auto'
            For grouped faceted profiles, choose the domain used to define
            numerical group bins/quantiles. 'global' classifies the complete
            selected/sampled Figure domain before facets; 'facet' classifies
            each cell independently. 'auto' preserves the established route:
            historical scalar faceting is local, PHASE_13_94 expression-vector
            by two-column N-D faceting is global. With no facet, 'global'
            and 'auto' use the same complete selected/sampled plot domain;
            explicit 'facet' without a facet remains unsupported.
        sort_groups : bool, default True
            If True, sort groups numerically/alphabetically in legend.
            Phase 13.12.DF F4.
        weights : str, optional
            Column name for weights. If provided, computes weighted mean/std/sem.
            Useful for reconstructing distributions from importance sampling.
            Phase 13.12.DF v1.1.
        auto_title : bool or str, default False
            Automatic title. True/"all", "expr", "expr+group", "expr+sel".
            Phase 13.12.DF v1.2.
        same : bool, default False
            If True, overlay on last axes. Phase 13.13.DF (AD-15).
        **kwargs
            Additional arguments.
        
        Returns
        -------
        tuple
            (fig, ax, stats_dict)
            
            If return_data=True, stats_dict['profile_data'] contains DataFrame
            with columns: x_center, x_low, x_high, y_mean, y_std, y_sem, count,
            and 'group' if group_by is used.
        """
        from .plots.profile import draw_profile, validate_quantile_display

        # PHASE_13_111_DF D-4/D-7: refuse an explicit band that is not one
        # symmetric triple, and central='both' with discrete quantile lines,
        # before any facet, vector or normalize route creates a Figure.
        validate_quantile_display(
            quantiles, quantile_mode,
            central if central is not None
            else get_style_value("quantile.central_default", "mean"))

        # Phase 13.57.DF AF-2' (K-1/K-3): C-7 typo guard extended to the
        # typed-method surface. Pre-13.57, a misspelled or inapplicable
        # kwarg on this surface bypassed the draw()-level guard and crashed
        # inside matplotlib (Line2D.set()/PathCollection.set()) or dropped
        # silently. Close-match -> error naming the proper parameter
        # (architect K-2 Option A); inapplicable dfdraw-semantic kwarg ->
        # clean error; genuinely unknown -> warning.
        _stat_group_order = kwargs.pop('_stat_group_order', None)
        # PHASE_13_112_DF F-7: private flag set by the global-scope facet
        # route (binned group); consumed by plots/profile.py.  It is not a
        # public parameter, so it must not reach the typo guard.
        _group_is_interval_flag = kwargs.pop('_group_is_interval', None)
        # PHASE_13_96 Stage F: private coordinator sentinel. It is created only
        # by the validated two-expression × global-group × 2-D-facet route and
        # is consumed by the per-cell vector/statistic owners. It is never a
        # public API parameter.
        _stagef_token = kwargs.pop('_stagef_singleton_std_nd', None)
        if _stagef_token is not None and _stagef_token is not _STAGEF_SINGLETON_STD_TOKEN:
            raise TypeError("_stagef_singleton_std_nd is an internal dfdraw parameter")
        _stagef_singleton_std_nd = (_stagef_token is _STAGEF_SINGLETON_STD_TOKEN)
        if kwargs:
            self._kwarg_typo_guard(kwargs, method='profile')
        if _stat_group_order is not None:
            kwargs['_stat_group_order'] = _stat_group_order
        if _group_is_interval_flag:
            kwargs['_group_is_interval'] = True

        # PHASE_13_96 Stage B: deliberately bounded scalar profile surface.
        # Vector/group/facet composition is scheduled for later phase units.
        if stat_list is not None:
            if self._count_colons_outside_brackets(expr) != 1:
                raise NotImplementedError("stat_list only supports 1-D profiles ('y:x')")
            if normalize is not None:
                raise NotImplementedError(
                    "stat_list with normalize is unsupported in PHASE_13_96")
            if isinstance(facet_by, list) and len(facet_by) > 2:
                raise NotImplementedError(
                    "stat_list supports up to two facet dimensions in PHASE_13_96")
            if group_by is not None and color is not None:
                raise NotImplementedError(
                    "stat_list grouped facets cannot use one explicit color "
                    "for all groups; omit color= for stable group identity")
            if group_by is not None and any(
                    name not in ('mean', 'std', 'sem') for name in stat_list):
                raise NotImplementedError(
                    "stat_list grouped profiles support mean/std/sem only; "
                    "grouped median and quantile statistics have no approved owner")
            if (facet or facet_by is not None) and any(
                    name not in ('mean', 'std', 'sem') for name in stat_list):
                raise NotImplementedError(
                    "stat_list faceted profiles support mean/std/sem only "
                    "in PHASE_13_96 Stage E")
            _parsed_y, _parsed_x = self._parse_expr(expr)
            _stagef_public = (
                isinstance(_parsed_y, list) and len(_parsed_y) == 2
                and isinstance(_parsed_x, list) and len(set(_parsed_x)) == 1
                and list(stat_list) == ['std']
                and group_by is not None
                and group_by_bins == 5 and group_by_quantiles is None
                and group_by_scope == 'global'
                and isinstance(facet_by, list) and len(facet_by) == 2
                and list(facet_by_bins or []) == [3, 5]
                and not facet
                and weights is None
                and not (selection_vector is not None and len(selection_vector) > 1)
                and not (weights_vector is not None and len(weights_vector) > 1)
                and normalize is None and fit is None
                and color is None and marker is None
                and kwargs.get('group_style', 'color') == 'color'
                and kwargs.get('vector_style') == 'marker'
                and str(kwargs.get('linestyle', '')).lower() == 'none'
            )
            # PHASE_13_103 B1: capability-based admission for the simpler
            # expression-vector × singleton std × ordinary 1-D/2-D facets.
            # The existing facet coordinator owns the cells and _draw_vector
            # owns the per-cell branches/statistics.  No special Stage-F
            # visual-channel token is needed without a group dimension.
            _b1_simple_std_facets = (
                isinstance(_parsed_y, list) and len(_parsed_y) > 1
                and isinstance(_parsed_x, list)
                and len(set(_parsed_x)) == 1
                and list(stat_list) == ['std']
                and group_by is None and not facet
                and (isinstance(facet_by, str)
                     and facet_by not in ('vector', 'group_by', 'quantiles')
                     or isinstance(facet_by, list)
                     and 1 <= len(facet_by) <= 2)
                and selection_vector is None and weights_vector is None
                and normalize is None and fit is None
                and weights is None and color is None
                and kwargs.get('vector_style') != 'marker'
            )
            if ((group_by is not None or facet or facet_by is not None) and (
                    ('[' in str(expr) or
                    selection_vector is not None and len(selection_vector) > 1 or
                    weights_vector is not None and len(weights_vector) > 1))
                    and not (_stagef_singleton_std_nd or _stagef_public
                             or _b1_simple_std_facets)):
                raise NotImplementedError(
                    "stat_list with grouped/faceted vector branches exceeds "
                    "the supported Stage E visual-channel contract")
            if _stagef_public:
                # Carry the approved exception inward. The N-D coordinator
                # remains the owner of facets/global groups; per-cell profile()
                # calls may not broaden this exception on their own.
                _stagef_singleton_std_nd = True

        if _stagef_singleton_std_nd:
            kwargs['_stagef_singleton_std_nd'] = _STAGEF_SINGLETON_STD_TOKEN

        if group_by_scope not in ('auto', 'global', 'facet'):
            raise ValueError("group_by_scope must be 'auto', 'global', or 'facet'")
        if group_by_scope != 'auto':
            # PHASE_13_96 Stage E Fix1: a single-panel grouped profile has
            # exactly one domain. Explicit global is equivalent to auto there;
            # do not reject it merely because there is no facet_by. No new
            # classifier or renderer is needed (the grouped owner already
            # operates on the complete selected/sampled input frame).
            plain_global = (group_by_scope == 'global' and group_by is not None
                            and facet_by is None and not facet)
            if not plain_global and (group_by is None or facet_by is None or (
                isinstance(facet_by, list) and len(facet_by) not in (1, 2)
            ) or facet_by in ('vector', 'group_by', 'quantiles')):
                raise NotImplementedError(
                    'explicit group_by_scope requires group_by and either '
                    'a supported facet_by or a non-faceted global profile')
            if top_k is not None and group_by_scope == 'global':
                raise NotImplementedError(
                    'group_by_scope="global" with top_k is not supported; '
                    'global top_k ranking must be resolved before faceting')

        # Phase 13.57.DF D4 (architect-ratified alias, kept forever): the
        # prefixed spelling quantiles_mode= is a synonym of quantile_mode=
        # (it sorts beside quantiles in help/autocomplete). Conflict with an
        # explicit non-default quantile_mode= raises.
        if 'quantiles_mode' in kwargs:
            _qm_alias = kwargs.pop('quantiles_mode')
            if quantile_mode != "auto" and _qm_alias != quantile_mode:
                raise ValueError(
                    f"Both quantile_mode={quantile_mode!r} and its alias "
                    f"quantiles_mode={_qm_alias!r} were given with different "
                    f"values. Pass only one (they are synonyms, Phase "
                    f"13.57.DF D4)."
                )
            quantile_mode = _qm_alias

        # Phase 13.57.DF AF-1 guards: dict (or other non-conforming) inputs
        # previously died UNCLEAN deep in strftime / a numeric comparison
        # (audit probes TF-2, Q-2). The dict forms were evaluated and DROPPED
        # at the P-0 gate (zero corpus demand); these guards make the
        # rejection clean and instructive instead.
        if time_format is not None and not isinstance(time_format, str):
            raise ValueError(
                f"time_format must be a strftime string like '%H:%M' (or "
                f"'auto'); got {type(time_format).__name__}. The dict form "
                f"is not supported (dfdraw Phase 13.57.DF AF-1 guard)."
            )
        if quantiles is not None:
            _q_ok = (isinstance(quantiles, (list, tuple, np.ndarray))
                     and len(quantiles) > 0
                     and all(isinstance(_q, (int, float, np.integer,
                                             np.floating))
                             for _q in quantiles))
            if not _q_ok:
                raise ValueError(
                    f"quantiles must be a non-empty list of numbers in "
                    f"[0, 1], e.g. quantiles=[0.05, 0.5, 0.95]; got "
                    f"{quantiles!r}. The dict form is not supported (dfdraw "
                    f"Phase 13.57.DF AF-1 guard)."
                )


        # Phase 13.27 Commit 2 FIX1-pending guard (Sonnet52_R1 P1-2 / Hard
        # Constraint §3) REMOVED in FIX1 §7a: single-Y + selection_vector /
        # weights_vector now engages vector mode below.

        # =====================================================================
        # Phase 13.39.DF CP1-5: 2D Profile dispatch (z:y:x expression).
        # Intercept BEFORE _parse_expr() rejects colon_count > 1 at line ~210.
        # =====================================================================
        colon_count = self._count_colons_outside_brackets(expr)
        if colon_count == 2:
            # CP2-1 (§9.P2D.10) scope boundary: group_by + profile2d raises
            if group_by is not None:
                raise ValueError(
                    "group_by is not supported with 2D profile (z:y:x) "
                    "expression. Use 1D profile (y:x) with group_by, or wait "
                    "for a future phase. Got: expr={!r}, group_by={!r}".format(
                        expr, group_by)
                )
            # Apply selection + sampling before dispatching (mirrors how
            # draw_profile would do internally; needed because draw_profile2d
            # expects pre-filtered df).
            _df_2d = self._apply_selection(self.df, selection)
            _df_2d = self._apply_sampling(_df_2d, sample)
            z_part, y_part, x_part = self._split_top_level_colons_3(expr)
            from .plots.profile import draw_profile2d
            # Surface kwargs accepted by draw_profile2d; ignore unknown.
            _allowed = {
                'cmap', 'vmin', 'vmax', 'clabel', 'colorbar', 'norm',
                'auto_title', 'title', 'xlabel', 'ylabel',
                'nan_policy', 'x_range', 'y_range', 'central',
            }
            _profile2d_kwargs = {k: v for k, v in kwargs.items() if k in _allowed}
            # min_entries_2d is via kwargs (separate from 1D min_entries semantics)
            _min_entries_2d = kwargs.get('min_entries_2d', 0)
            # Phase 13.51 §1.2.2 (audit S-2 F-1): central is a named param
            # of profile() so it was consumed by Python binding and never
            # appeared in **kwargs. The _allowed filter at line 5511 was dead
            # code for this param. Forward only when non-None to preserve
            # draw_profile2d's default ('mean'); None would crash scipy
            # binned_statistic_2d which requires a string statistic.
            _p2d_extra = {}
            if central is not None:
                _p2d_extra['central'] = central
            return draw_profile2d(
                _df_2d, z_part, y_part, x_part,
                ax=ax, bins=bins if bins is not None else 50,
                bins2=bins2, min_entries=_min_entries_2d,
                time_format=time_format,
                **_p2d_extra,
                **_profile2d_kwargs,
            )
        # =====================================================================

        # PHASE_13_83 BUG-01 / AD-67: lower one-element selection/weights
        # vectors once before 1D profile vector/facet routing.  The 2D profile
        # early-return above is intentionally unchanged by this bounded fix.
        (selection, weights, selection_vector, weights_vector,
         selection_labels, weights_labels) = self._lower_singleton_vectors(
            selection=selection, weights=weights,
            selection_vector=selection_vector, weights_vector=weights_vector,
            selection_labels=selection_labels, weights_labels=weights_labels,
        )

        # Parse expression
        y_expr, x_expr = self._parse_expr(expr)

        # Phase 13.16.DF: Vector dispatch
        # Phase 13.16.DF FIX1: tuple-driven forwarding via _PROFILE_FORWARDED_NAMES
        # + R4 fail-fast guard on facet=True + vector.
        # Phase 13.27.DF Commit 2 FIX1 (§7a): single-Y + selection_vector /
        # weights_vector also engages vector mode. The facet_by='vector'
        # short-circuit still requires _y_is_vector (it splits subplots per
        # vector y element — undefined for single-Y).
        _y_is_vector = isinstance(y_expr, list)

        # PHASE_13_106 C4: a one-element facet list means exactly the same as
        # the plain string facet.  Without this, an expression vector with
        # facet_by=['col'] reached the two-column PHASE_13_94 path below and
        # was refused, while facet_by='col' worked.  Scalar expressions already
        # accept both forms downstream, so only the vector route is touched.
        # Genuine two-column lists keep the PHASE_13_94 path unchanged.
        # PHASE_13_106 v0.2 (review P2-1): an empty list gets the same clear
        # error as for scalar expressions, not the two-column message.
        if _y_is_vector and isinstance(facet_by, list) and not facet_by:
            raise ValueError("facet_by list cannot be empty")
        if (_y_is_vector and isinstance(facet_by, list)
                and len(facet_by) == 1 and isinstance(facet_by[0], str)):
            facet_by = facet_by[0]
            if isinstance(facet_by_bins, (list, tuple)) and len(facet_by_bins) == 1:
                facet_by_bins = facet_by_bins[0]

        # =====================================================================
        # Phase 13.33.DF (AD-80/81/82): normalize= validation + §6 directive.
        # =====================================================================
        # Validation block runs BEFORE vector-dispatch decision so error
        # messages are actionable at the public API entry. The §6 directive
        # (Phase 13.27 FIX1.FIX1 deferral, option c) follows.
        if normalize is not None:
            # (a) Mode validation — string in NORMALIZE_MODES or callable.
            from .plots.profile import NORMALIZE_MODES
            if not callable(normalize) and normalize not in NORMALIZE_MODES:
                raise ValueError(
                    f"normalize must be one of {NORMALIZE_MODES} or a callable, "
                    f"got {normalize!r}."
                )
            # (b) Layout validation.
            if normalize_layout not in ("overlay+diff", "diff_only"):
                raise ValueError(
                    f"normalize_layout must be 'overlay+diff' or 'diff_only', "
                    f"got {normalize_layout!r}."
                )
            # (c) same=True is incompatible — the diff panel needs its own
            # figure and gridspec; cannot overlay on existing axes.
            if same:
                raise ValueError(
                    "normalize= is mutually exclusive with same=True — the "
                    "differential bottom panel requires a dedicated layout. Either "
                    "drop same=True or call normalize-mode profile() separately."
                )
            # PHASE_13_89_DF: caller-owned Figure contract. Reject unsupported
            # compositions before any normalize dispatcher can allocate/mutate.
            if ax is not None and save is not None:
                raise NotImplementedError(
                    "profile normalize= with ax= and save= is not supported: "
                    "the caller owns saving the supplied Figure"
                )
            if ax is not None and group_by is not None:
                raise NotImplementedError(
                    "profile normalize= with group_by and ax= is not supported "
                    "in PHASE_13_89; grouped embedding requires its own reviewed layout"
                )
            if ax is not None and facet_by is not None:
                raise NotImplementedError(
                    "profile normalize= with facet_by and ax= is not supported "
                    "in PHASE_13_89; faceted embedding requires its own reviewed layout"
                )
            # (d) Exactly 2 vector elements required (AD-80: vector[0]=signal,
            # vector[1]=reference). The vector source is either y (multi-Y),
            # selection_vector, or weights_vector.
            n_y_eff = len(y_expr) if _y_is_vector else 1
            n_sel = len(selection_vector) if selection_vector is not None else 0
            n_w = len(weights_vector) if weights_vector is not None else 0
            # The "effective vector length" is the max of these three.
            n_vec = max(n_y_eff, n_sel, n_w)
            # PHASE 13.63 §8.2: widened from "exactly 2" to ">= 2". The 2-curve
            # fold generalizes to an N-ary user f(S) over the resolved-curve
            # list (AD-80 sign convention preserved: S[0] numerator at N=2).
            # n_vec < 2 is still rejected — normalize needs at least a
            # signal+reference pair; a single curve is not a comparison.
            if n_vec < 2:
                raise ValueError(
                    f"normalize= requires at least 2 vector elements (signal + "
                    f"reference per AD-80; N>=2 for the generalized f(S) diff, "
                    f"PHASE 13.63). Got n_y={n_y_eff}, "
                    f"n_selection_vector={n_sel}, n_weights_vector={n_w} "
                    f"(effective vector length {n_vec})."
                )
            # PHASE 13.63 §2: the built-in STRING modes (delta/ratio/log_ratio/
            # pull) are 2-curve presets and require EXACTLY 2 vector elements.
            # Only a user callable normalize=f(S) accepts N>=2 (the generalized
            # diff). This preserves R-7 string-mode semantics and avoids the
            # silent-ignore of curves 3..N for a string mode. (test NV-1)
            if not callable(normalize) and n_vec != 2:
                raise ValueError(
                    f"normalize= with a string mode requires exactly 2 vector "
                    f"elements (signal + reference per AD-80); got {n_vec}. "
                    f"Use a callable normalize=f(S) for N>2 curves (PHASE 13.63)."
                )
            # (e) §6 directive — Phase 13.27 FIX1.FIX1 deferred closure
            # (option c, panel vote 3/5 incl. Main Reviewer). When normalize
            # is set with single-Y + 2-element selection_vector, force
            # vector_compose='outer' transparently. The normalize= API hides
            # vector_compose mechanics — user writes normalize='delta' and
            # gets the right result without touching compose semantics. This
            # is convention application, not a workaround.
            # PHASE 13.63 §8.3: widened "== 2" to ">= 2" so single-Y + N
            # selections auto-compose 'outer' on the raw surface (ADF-parity).
            if (not _y_is_vector
                    and selection_vector is not None
                    and len(selection_vector) >= 2):
                vector_compose = "outer"
        # =====================================================================

        # Phase 13.27.DF Commit 2 FIX1 (§7a): single-Y vector dispatch is
        # gated on facet_by being absent or channel-mode 'vector' (which
        # requires _y_is_vector). When column-mode facet_by is set on
        # single-Y, defer to the facet path (Phase 13.32 dispatcher);
        # composition of column-mode facet_by + single-Y vector channels
        # is a Phase 13.33 concern (spec v1.2 §4.2.4: facet partitions
        # first, vector composes within each subplot).
        _column_mode_facet = (facet_by is not None and facet_by != 'vector')
        # PHASE_13_86 Stage B-b: an ordinary column facet owns partitioning
        # before expression-vector composition.  Keep the list-valued y
        # expression intact and let the existing facet dispatcher invoke the
        # existing profile vector owner inside each filtered cell.
        _ordinary_expression_vector_facet = (
            _y_is_vector
            and (isinstance(facet_by, list) or (
                isinstance(facet_by, str)
                and facet_by not in ('vector', 'group_by', 'quantiles')))
            and normalize is None
        )
        # PHASE_13_94: only profile expression-vectors with a two-column
        # N-D facet use the new per-cell vector owner. Do not accidentally
        # admit vector normalize, extra selection/weight channels or embedding.
        _nd94_vector_facet = _y_is_vector and isinstance(facet_by, list)
        if _nd94_vector_facet:
            if len(facet_by) != 2:
                raise NotImplementedError(
                    "profile expression-vector N-D facet supports exactly "
                    "two facet columns in PHASE_13_94")
            if (normalize is not None or selection_vector is not None
                    or weights_vector is not None or ax is not None or same):
                raise NotImplementedError(
                    "profile expression-vector N-D facet does not support "
                    "normalize, selection_vector, weights_vector, ax or same")
        if (_y_is_vector and facet_by in ('group_by', 'quantiles')
                and normalize is None):
            raise NotImplementedError(
                f"profile expression-vector × facet_by={facet_by!r} is not "
                "supported in PHASE_13_86 Stage B; use an ordinary facet "
                "column or facet_by='vector'"
            )
        # Phase 13.33.DF M2: normalize= always engages vector dispatch
        # (regardless of facet_by). The normalize routing fork below then
        # picks the appropriate dispatcher (faceted / grouped / single).
        # This pre-empts the _column_mode_facet short-circuit that would
        # otherwise route to the regular faceted path which knows nothing
        # about normalize.
        _need_vector_dispatch = (
            (_y_is_vector and not _ordinary_expression_vector_facet)
            or (normalize is not None)
            or (
                not _column_mode_facet
                and (
                    (selection_vector is not None and len(selection_vector) >= 2)
                    or (weights_vector is not None and len(weights_vector) >= 2)
                )
            )
        )
        if _need_vector_dispatch:
            if not _y_is_vector:
                y_expr = [y_expr]
                if not isinstance(x_expr, list):
                    x_expr = [x_expr]
            # Confirm 2D — profile requires x
            if x_expr[0] is None:
                raise ValueError(
                    f"Profile plot requires 'y:x' format, got vector 1D '{expr}'"
                )
            # R4: facet=True + vector is undefined; fail-fast with actionable message.
            if facet:
                raise ValueError(
                    "facet=True is not supported with vector expression. "
                    "Use a scalar expression with facet=True for subplot grids, "
                    "or a vector expression without facet for overlay."
                )
            # Phase 13.27.DF: facet_by='vector' on a vector expression splits
            # into one subplot per vector element (intercept BEFORE _draw_vector
            # which would otherwise overlay all curves). All other facet_by
            # values are not yet defined for vector y; route through _draw_vector.
            # FIX1 §7a: gate on _y_is_vector — single-Y wrapped as 1-element
            # list has no vector channel to split.
            if facet_by == 'vector' and _y_is_vector:
                # Apply selection / sampling at the dispatch level (same as
                # the scalar branch below) so each subplot sees clean data.
                df_for_facet = self._apply_selection(self.df, selection)
                df_for_facet = self._apply_sampling(df_for_facet, sample)

                # PHASE_13_86 Stage B-c: bracket-vector components are full
                # dfdraw expressions, not necessarily physical column names.
                # Materialize them on the already selected/sampled frame
                # before the vector-facet coordinator hands one component to
                # the low-level profile renderer.
                for _y_component in y_expr:
                    if _y_component not in df_for_facet.columns:
                        df_for_facet = df_for_facet.assign(**{
                            _y_component: self._eval_column(
                                _y_component, df=df_for_facet
                            )
                        })

                # The bracket grammar broadcasts one shared x expression
                # across all y components. Materialize a computed x expression
                # on the same active frame before entering the facet renderer.
                x_for_facet = x_expr[0] if isinstance(x_expr, list) else x_expr
                if x_for_facet not in df_for_facet.columns:
                    df_for_facet = df_for_facet.assign(**{
                        x_for_facet: self._eval_column(
                            x_for_facet, df=df_for_facet
                        )
                    })
                _fig_sf, _axes_sf, _stats_sf = self._dispatch_faceted_render(
                    df=df_for_facet, x_expr=x_for_facet, y_expr=y_expr,
                    facet_by='vector', plot_kind='profile',
                    bins=bins, x_range=range, error=error,
                    stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                    group_by=group_by, top_k=top_k, ncols=ncols,
                    group_by_scope=group_by_scope,
                    facet_label_format=facet_label_format,
                    sharex=sharex, sharey=sharey,
                    return_data=return_data, min_entries=min_entries,
                    group_by_bins=group_by_bins, group_by_quantiles=group_by_quantiles,
                    sort_groups=sort_groups, weights=weights,
                    auto_title=auto_title, selection=selection,
                    stat_fields=stat_fields,
                    quantiles=quantiles, central=central, quantile_mode=quantile_mode,
                    quantile_style=quantile_style,
                    nan_policy=nan_policy,
                    # Phase 13.50.DF step 5 R-2 fix: see scatter/profile-regular
                    # sites above for rationale.
                    summary_fit=summary_fit,
                    **kwargs
                )
                self._maybe_attach_summary_fit(
                    _stats_sf, summary_fit,
                    fig=_fig_sf,
                    group_by=group_by, facet_by=facet_by,
                    expr_for_auto_title=expr)
                return _fig_sf, _axes_sf, _stats_sf
            # FIX1 B1a: forward every named param via tuple + locals().get(name, _MISSING).
            # _MISSING distinguishes "caller didn't pass" from "caller passed None".
            vector_kwargs = dict(kwargs)
            # Legend is a named parameter on the typed profile surface;
            # preserve explicit suppression at the B × S legend owner.
            if stat_list is not None:
                if legend is not None:
                    vector_kwargs['legend'] = legend
                if show_legend is not None:
                    vector_kwargs['show_legend'] = show_legend
            _local = locals()
            for name in self._PROFILE_FORWARDED_NAMES:
                val = _local.get(name, _MISSING)
                if val is not _MISSING and val is not None:
                    # FIX1: auto_title=False is signature default, not user choice.
                    if name == 'auto_title' and val is False:
                        continue
                    vector_kwargs.setdefault(name, val)
            # Phase 13.33.DF: Normalize-mode dispatch routes to two-pass
            # orchestrator instead of the standard _draw_vector overlay path.
            # The orchestrator handles signal/reference roles, gridspec layout,
            # transform computation, and bottom-panel rendering atomically.
            #
            # M2 (group_by / facet_by composition): when group_by is set,
            # route to _dispatch_normalize_grouped_render (per-group differential).
            # When facet_by is set, route to _dispatch_normalize_faceted_render
            # (K×2 grid). When both are set, the panel approved facet_by as
            # the outer dimension — facet wins.
            if normalize is not None:
                _consumed = {
                    'normalize', 'normalize_layout',
                    'selection', 'sample',
                    'selection_vector', 'weights_vector', 'vector_compose',
                    'bins', 'range', 'error', 'central',
                    'title', 'xlabel', 'ylabel',
                    'weights', 'nan_policy',
                    'group_by', 'facet_by', 'facet_by_bins', 'facet_by_quantiles',
                    # Phase 13.34.DF FIX1 BUG-010: 'auto_title' REMOVED from _consumed.
                    # The 3 normalize dispatchers (_dispatch_normalize_render,
                    # _grouped_render, _faceted_render) now read auto_title from
                    # **passthrough to handle the figure-level suptitle, matching
                    # the Phase 13.32 FIX1 BUG-002 pattern in _dispatch_faceted_render.
                    'same', 'return_data', 'min_entries',
                    'stats', 'stat_fields', 'top_k', 'group_by_bins',
                    'group_by_quantiles', 'sort_groups', 'ax', 'save',
                    'quantiles', 'quantile_mode', 'quantile_style',
                    'selection_labels', 'weights_labels',
                    'selection_categorical', 'weights_categorical',
                    'delta_facet',
                    # ────────────────────────────────────────────────────────
                    # Phase 13.41.DF FIX1.1 + FIX2 item 3 (Sonnet51/52/54 P2):
                    # When normalize= AND facet_by= are BOTH set, routing goes
                    # to the legacy K×2 normalize+facet dispatcher (predates
                    # Phase 13.41 N-D faceting). That dispatcher uses its own
                    # GridSpec layout and does NOT honor share_x/share_y/
                    # share_across_figures. We filter these out of _passthrough
                    # so they don't reach _dispatch_normalize_faceted_render
                    # via **passthrough (which would silently swallow them
                    # anyway — but explicit filtering documents intent and
                    # avoids surprise in future maintenance).
                    #
                    # BEHAVIOR: d.profile(normalize=..., facet_by=['a','b'],
                    # share_x='row')  →  K×2 grid, share_x SILENTLY IGNORED.
                    # WORKAROUND: use normalize= or facet_by=List[str], not both.
                    # FIX2 BACKLOG: add N-D faceting support to normalize
                    # dispatcher (or raise NotImplementedError with hint).
                    # ────────────────────────────────────────────────────────
                    'share_x', 'share_y', 'share_across_figures',
                    # Phase 13.42.DF §4.2b (CP1-5): fit silently consumed when
                    # normalize is active. The legacy normalize dispatcher
                    # predates inline fits and doesn't honor fit=. Workaround:
                    # compute the normalized values into an alias column with
                    # adf.add_alias(), then call draw() on the alias with fit=.
                    'fit',
                    # Phase 13.43.DF v1.2 §4.6 (C-3 lock): summary_fit also
                    # consumed when normalize= is active — there's no fit to
                    # summarize. The outer dispatch detects "summary_fit
                    # requested but stats['fit'] empty" and produces
                    # Scenario E: stats['summary_fit'] = {} +
                    # stats['summary_fit_note'].
                    # Also consume fit_textbox_kwargs (Phase 13.42 FIX2 ADV-3
                    # promoted to outer-named param): no fit textbox to format
                    # when fit is consumed.
                    'summary_fit',
                    'fit_textbox_kwargs',
                }
                _passthrough = {k: v for k, v in vector_kwargs.items()
                                if k not in _consumed}

                # Route hierarchy (panel-decided priority):
                #   facet_by → faceted dispatcher (K×2 grid, outer dimension)
                #   group_by → grouped dispatcher (per-group diff curves)
                #   else    → M1 single-render dispatcher
                if facet_by is not None:
                    _fig_sf, _ax_sf, _stats_sf = self._dispatch_normalize_faceted_render(
                        y_expr, x_expr,
                        normalize=normalize, normalize_layout=normalize_layout,
                        facet_by=facet_by,
                        facet_by_bins=facet_by_bins,
                        facet_by_quantiles=facet_by_quantiles,
                        selection=selection, sample=sample,
                        selection_vector=selection_vector,
                        weights_vector=weights_vector,
                        vector_compose=vector_compose,
                        bins=bins, x_range=range, error=error,
                        central=central, title=title,
                        xlabel=xlabel, ylabel=ylabel,
                        weights=weights, nan_policy=nan_policy,
                        ncols=ncols,
                        **_passthrough,
                    )
                    self._maybe_attach_summary_fit(
                        _stats_sf, summary_fit,
                        group_by=group_by, facet_by=facet_by,
                        expr_for_auto_title=expr,
                        consumed_by_normalize=True)
                    return _fig_sf, _ax_sf, _stats_sf
                if group_by is not None:
                    _fig_sf, _ax_sf, _stats_sf = self._dispatch_normalize_grouped_render(
                        y_expr, x_expr,
                        normalize=normalize, normalize_layout=normalize_layout,
                        group_by=group_by,
                        selection=selection, sample=sample,
                        selection_vector=selection_vector,
                        weights_vector=weights_vector,
                        vector_compose=vector_compose,
                        bins=bins, x_range=range, error=error,
                        central=central, title=title,
                        xlabel=xlabel, ylabel=ylabel,
                        weights=weights, nan_policy=nan_policy,
                        **_passthrough,
                    )
                    self._maybe_attach_summary_fit(
                        _stats_sf, summary_fit,
                        group_by=group_by, facet_by=facet_by,
                        expr_for_auto_title=expr,
                        consumed_by_normalize=True)
                    return _fig_sf, _ax_sf, _stats_sf
                _fig_sf, _ax_sf, _stats_sf = self._dispatch_normalize_render(
                    y_expr, x_expr,
                    normalize=normalize,
                    normalize_layout=normalize_layout,
                    selection=selection,
                    sample=sample,
                    selection_vector=selection_vector,
                    weights_vector=weights_vector,
                    vector_compose=vector_compose,
                    bins=bins,
                    x_range=range,
                    error=error,
                    central=central,
                    title=title,
                    xlabel=xlabel,
                    ylabel=ylabel,
                    weights=weights,
                    nan_policy=nan_policy,
                    ax=ax,
                    **_passthrough,
                )
                self._maybe_attach_summary_fit(
                    _stats_sf, summary_fit,
                    group_by=group_by, facet_by=facet_by,
                    expr_for_auto_title=expr,
                    consumed_by_normalize=True)
                return _fig_sf, _ax_sf, _stats_sf
            _fig_sf, _axes_sf, _stats_sf = self._draw_vector(
                y_expr, x_expr, self.profile,
                group_by=group_by, **vector_kwargs
            )
            self._maybe_attach_summary_fit(
                _stats_sf, summary_fit,
                group_by=group_by, facet_by=facet_by,
                expr_for_auto_title=expr)
            return _fig_sf, _axes_sf, _stats_sf
        
        if x_expr is None:
            raise ValueError(
                f"Profile plot requires 'y:x' format, got '{expr}'"
            )
        
        # Phase 13.13.DF: Resolve axes for same=True
        resolved_ax, is_new = self._resolve_axes(same, ax)
        if is_new:
            self._reset_color_cycle()
            ax = None
        else:
            ax = resolved_ax
        # PHASE_13_111_DF CR-6: artists present before this call.
        self._snapshot_pre_call_artists(ax)
        
        # Phase 13.13.DF: Inject color and label for same=True
        # Phase 13.16.DF: _suppress_color_cycle flag (P1-2)
        # Phase 13.36.DF: color is now explicit param of DFDraw.profile().
        # Two changes vs pre-13.36:
        # (1) Assign auto-color to local `color`, not `kwargs['color']`
        #     (would collide with explicit forwarding at line ~4262).
        # (2) Skip auto-color injection when group_by is active. Pre-13.36
        #     dropped auto-color silently in the grouped path; post-13.36
        #     it would flow through and force all groups uniform, defeating
        #     the per-group color cycle. The cycle already distinguishes
        #     groups; same=True overlay distinguishes via marker (cycle or
        #     user-passed). This preserves the effective pre-13.36 behavior.
        _suppress_color_cycle = kwargs.pop('_suppress_color_cycle', False)
        save_auto_title = auto_title
        if same:
            if (color is None and not _suppress_color_cycle
                    and group_by is None):
                color = self._resolve_identity_color(True, ax)  # PHASE_13_111_DF CR-2
            if 'label' not in kwargs and group_by is None:
                kwargs['label'] = self._auto_label(y_expr, x_expr)
            # Suppress title — handled in _handle_same_post
            if ax is not None and ax.get_title():
                title = None
                auto_title = False
        
        # Apply selection and sampling
        df = self._apply_selection(self.df, selection)
        df = self._apply_sampling(df, sample)

        # Phase 13.32.DF Sub-fix 3 (v1.2 §3.3): validate facet_by_bins/_quantiles
        # against facet_by + df at plot-method entry, BEFORE dispatch.
        self._validate_facet_by_binning(
            facet_by, facet_by_bins, facet_by_quantiles, df
        )
        
        # Evaluate each expression on the selected/sampled outer frame.
        # PHASE_13_100 permits positional X/Y pairs only for ordinary facets;
        # other vector/facet combinations retain their established guards.
        if isinstance(y_expr, list):
            for _y_component in y_expr:
                if _y_component not in df.columns:
                    df = df.assign(**{
                        _y_component: self._eval_column(_y_component, df=df)
                    })
        elif y_expr not in df.columns:
            df = df.assign(**{y_expr: self._eval_column(y_expr)})

        if isinstance(x_expr, list):
            _x_unique = list(dict.fromkeys(x_expr))
            if len(_x_unique) == 1:
                x_expr = _x_unique[0]  # preserve pre-13.100 shared-X behavior
            elif not (isinstance(y_expr, list)
                      and isinstance(facet_by, str)
                      and facet_by not in ('vector', 'group_by', 'quantiles')
                      and normalize is None):
                raise NotImplementedError(
                    'paired X/Y vector profiles require an ordinary facet column')
            else:
                for _x_component in _x_unique:
                    if _x_component not in df.columns:
                        df = df.assign(**{
                            _x_component: self._eval_column(_x_component, df=df)
                        })
        if isinstance(x_expr, str) and x_expr not in df.columns:
            df = df.assign(**{
                x_expr: self._eval_column(x_expr, df=df)
            })
        
        # Apply duck-typed label lookup if not explicitly set.  For vector y,
        # the inner vector owner constructs the semantic y label after branch
        # composition; do not ask the scalar label resolver to hash a list.
        if xlabel is None and isinstance(x_expr, list):
            xlabel = '[' + ', '.join(str(_x) for _x in x_expr) + ']'
        elif xlabel is None:
            duck_label = self._get_label(x_expr)
            if duck_label is not None:
                xlabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF
        if ylabel is None and isinstance(y_expr, str):
            duck_label = self._get_label(y_expr)
            if duck_label is not None:
                ylabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF
        
        # Phase 13.27.DF (Phase D): Facet routing through channel framework.
        # Backward compat: facet=True is normalized to facet_by='group_by' (AD-67).
        # Mutual exclusion: facet_by + same=True is invalid (architect rule §5.4).
        _effective_facet_by = facet_by
        if _effective_facet_by is None and facet and group_by is not None:
            _effective_facet_by = 'group_by'

        if _effective_facet_by is not None and same:
            raise ValueError(
                "facet_by and same=True are mutually exclusive — facet creates "
                "a new figure; same=True overlays on existing axes"
            )

        # Facet mode dispatch
        if _effective_facet_by is not None:
            fig, axes, stats_dict = self._dispatch_faceted_render(
                df=df, x_expr=x_expr, y_expr=y_expr,
                facet_by=_effective_facet_by, plot_kind='profile',
                # PHASE_13_99: Figure legend request belongs to its coordinator.
                _facet_legend_spec=_normalize_legend_spec(legend, show_legend),
                # Forwarded to per-subplot draw_profile call
                bins=bins, x_range=range, error=error,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                group_by=group_by, top_k=top_k, ncols=ncols,
                group_by_scope=group_by_scope,
                facet_label_format=facet_label_format,
                sharex=sharex, sharey=sharey,
                # Phase 13.12.DF
                return_data=return_data, min_entries=min_entries,
                group_by_bins=group_by_bins, group_by_quantiles=group_by_quantiles,
                sort_groups=sort_groups, weights=weights,
                # Phase 13.12.DF v1.2: auto-title
                auto_title=auto_title, selection=selection,
                # Phase 13.18.DF: robust statistics
                stat_fields=stat_fields,
                stat_list=stat_list,
                # Phase 13.25.DF: quantile rendering
                quantiles=quantiles, central=central, quantile_mode=quantile_mode,
                # Phase 13.26.DF: channel quantile_style
                quantile_style=quantile_style,
                # Phase 13.28.DF: nan_policy
                nan_policy=nan_policy,
                # PHASE_13_86 Stage A: preserve already-supported public
                # profile styling/time semantics through every facet cell.
                color=color, marker=marker, markersize=markersize,
                linestyle_cycle=linestyle_cycle, time_format=time_format,
                # Phase 13.32.DF Sub-fix 3 (AD-79): symmetric binning on facet axis
                facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                # Phase 13.41.DF v1.6 + FIX1: forward N-D axis-sharing controls
                share_x=share_x,
                share_y=share_y,
                share_across_figures=share_across_figures,
                # BUG-A/BUG-B: preserve selection/weights-vector semantics
                # inside each facet panel. The faceted dispatcher stays the
                # owner of facet partition/layout; its per-cell profile path
                # delegates vector iteration to the existing
                # profile()/_draw_vector owner, with channel assignment
                # resolved once for the whole figure.
                selection_vector=selection_vector,
                weights_vector=weights_vector,
                selection_labels=selection_labels,
                weights_labels=weights_labels,
                selection_categorical=selection_categorical,
                weights_categorical=weights_categorical,
                vector_compose=vector_compose,
                delta_facet=delta_facet,
                # Phase 13.42.DF: inline fits
                fit=fit,
                fit_textbox_kwargs=fit_textbox_kwargs,
                # Phase 13.50.DF step 5 R-2 fix: summary_fit MUST be
                # explicitly forwarded — it is a named param on
                # hist/scatter/profile, so it is NOT in **kwargs after
                # Python signature binding. Without this, _dispatch_faceted_render
                # never sees the spec and cannot pre-plan the GridSpec slot for
                # placement="pad"/"subfigure". Same fix shape as Phase 13.43 R-2
                # at the outer draw→inner-dispatch boundary.
                summary_fit=summary_fit,
                **kwargs
            )
        else:
            # PHASE_13_111_DF CR-1/CR-2: the first curve of a call gets its
            # colour before drawing, like every later curve, so its quantile
            # lines, labels, fit and median line never take the axes' cycle.
            if (not same and color is None and not _suppress_color_cycle
                    and group_by is None):
                color = self._resolve_identity_color(False, ax)
            # Standard mode (single plot or overlay)
            fig, ax, stats_dict = draw_profile(
                df, x_expr, y_expr,
                ax=ax, bins=bins, x_range=range, error=error,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                group_by=group_by, top_k=top_k,
                # Phase 13.12.DF: pass new parameters
                return_data=return_data, min_entries=min_entries,
                group_by_bins=group_by_bins, group_by_quantiles=group_by_quantiles,
                sort_groups=sort_groups, weights=weights,
                # Phase 13.12.DF v1.2: auto-title
                auto_title=auto_title, selection=selection,
                # Phase 13.18.DF: robust statistics
                stat_fields=stat_fields,
                stat_list=stat_list,
                # Phase 13.25.DF: quantile rendering
                quantiles=quantiles, central=central, quantile_mode=quantile_mode,
                # Phase 13.28.DF: NaN/inf filter policy
                nan_policy=nan_policy,
                # Phase 13.36.DF: user style overrides — all three forwarded
                # from DFDraw.profile() explicit signature. draw_profile() has
                # all three as explicit params at lines 162-164. Without these,
                # consumed by DFDraw.profile() signature and lost.
                color=color, marker=marker, markersize=markersize,
                # Phase 13.37.DF: per-group linestyle cycle mode flag.
                linestyle_cycle=linestyle_cycle,
                # Phase 13.39.DF: time-axis formatting
                time_format=time_format,
                # Phase 13.42.DF: inline fits
                fit=fit,
                fit_textbox_kwargs=fit_textbox_kwargs,
                **kwargs
            )
            axes = ax
            
            # Phase 13.13.DF: Post-draw handling for same=True
            self._handle_same_post(
                ax, same, save_auto_title, selection,
                y_name=y_expr, x_name=x_expr,
                group_by=group_by, weights=weights
            )
        
        # Save if requested
        if save:
            fig.savefig(save, dpi=get_style_value("figure.dpi", 100),
                       bbox_inches="tight")
        
        self._maybe_attach_summary_fit(
            stats_dict, summary_fit,
            group_by=group_by, facet_by=facet_by,
            expr_for_auto_title=expr,
            # Phase 13.50 step 5: route to in-slot renderer when
            # placement="pad"/"subfigure" pre-planned a GridSpec slot.
            fig=fig)
        # Phase 13.50.DF step 4 — apply legend mode AFTER dispatch +
        # summary_fit. Both legend= and show_legend= are Pattern A
        # (popped at this layer; NOT in _*_FORWARDED_NAMES). Normalizer
        # returns None for "no override", in which case applier no-ops.
        _apply_legend_mode(fig, _normalize_legend_spec(legend, show_legend))
        if (group_by_scope == 'global' or
                (group_by_scope == 'auto' and _nd94_vector_facet)):
            _apply_global_group_legend_override(fig, legend, show_legend)
        return fig, axes, stats_dict

    # =========================================================================
    # Phase 13.51 §1.3 (audit S-5): first-class wrapper methods for symmetry
    # with hist2d/scatter — peer primitives all have top-level methods.
    # =========================================================================

    def profile2d(self, expr: str, **kwargs):
        """Alias for `profile()` with a 3-colon expression (2D heatmap profile).

        Equivalent to ``self.profile(expr, **kwargs)`` when ``expr`` is
        ``"z:y:x"``. Added in Phase 13.51 for method-surface symmetry with
        ``hist2d``, ``hexbin``, ``scatter``, etc. (audit finding S-5).

        Examples
        --------
        >>> d.profile2d("z:y:x")              # 2D profile of <z> in (x,y) bins
        >>> d.profile2d("z:y:x", central='median')
        >>> d.profile2d("z:y:x", x_range=(0,10), y_range=(0,10), bins=50)
        """
        return self.profile(expr, **kwargs)

    def scatter3d(self, expr: str, **kwargs):
        """Alias for ``draw(type='scatter3d')``.

        Added in Phase 13.51 for method-surface symmetry (audit finding S-5).

        Notes
        -----
        Phase 13.51 V-4 guard: passing ``type=`` as a keyword raises
        ``ValueError`` if it is not None or 'scatter3d', preventing the
        silent intent mismatch ``d.scatter3d('z:y:x', type='profile')``.

        Examples
        --------
        >>> d.scatter3d("z:y:x")
        >>> d.scatter3d("z:y:x", color='sector')
        """
        # Phase 13.51 V-4: explicit collision guard, not silent pop.
        # If caller passes type='scatter3d' explicitly, allow it (no-op).
        # If caller passes any other type, raise to surface the intent error.
        _user_type = kwargs.pop('type', None)
        if _user_type is not None and _user_type != 'scatter3d':
            raise ValueError(
                f"scatter3d() received type={_user_type!r}; expected None or "
                "'scatter3d'. Use d.draw(expr, type=...) for other types."
            )
        return self.draw(expr, type='scatter3d', **kwargs)

    # =========================================================================
    # Phase 13.52.DF — Declarative Overlay Capability (v1.5 spec)
    # =========================================================================

    def overlay(
        self,
        expr: str,
        layers: List[Dict[str, Any]],
        *,
        ax: Optional[Any] = None,
        save: Optional[str] = None,
        facet_by: Optional[Any] = None,
        facet_by_bins: Optional[Any] = None,
        facet_by_quantiles: Optional[Any] = None,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """Compose multiple plot primitives onto one shared axes.

        Phase 13.52.DF engine: one density base layer (hist2d / hexbin /
        profile2d) plus optional overlay layers (profile / scatter) on the
        same Axes. Shared x/y range locked post-draw; single colorbar from
        the base; layer-level stats returned under stats['layers'].

        Parameters
        ----------
        expr : str
            Plot expression (e.g. ``"y:x"``). Used by every layer.
        layers : list of dict
            Per-layer config. Each dict has a ``'type'`` key (one of
            ``'hist2d'``, ``'hexbin'``, ``'profile2d'``, ``'profile'``,
            ``'scatter'``) plus any kwargs the typed method accepts.
            ``layers[0]`` is the density base.
        ax : matplotlib Axes, optional
            Existing axes to render into. None creates a new figure.
        save : str, optional
            File path; if provided, ``fig.savefig(save)`` after all layers.

        Returns
        -------
        (fig, ax, stats) : tuple
            ``stats['layers']`` is a list of per-layer stats dicts.

        Raises
        ------
        ValueError
            Empty layers; non-method type token; >1 density layer;
            non-density base; 3D layer (scatter3d); any
            faceting/``share_*`` param on any layer (overlay uses one
            shared axes; faceted overlay is Phase 13.53 scope).

        Notes
        -----
        Sugar surface: ``d.draw("y:x", type="hist2d+profile", ...)``
        desugars to ``layers=[...]`` via :meth:`_desugar_overlay` and
        calls this engine. Both surfaces share the same guards.

        Coordination (per spec §1.3):
        1. Shared range: ``ax.set_xlim``/``set_ylim`` applied after each
           layer (no primitive has ``x_range=`` on the public signature).
        2. Single colorbar: the engine enforces exactly one density layer.
        3. No faceting: rejected at engine entry on BOTH surfaces.

        Examples
        --------
        >>> d.overlay("y:x", layers=[{"type":"hist2d","bins":40},
        ...                          {"type":"profile","bins":15,"fit":"gauss"}])
        """
        # -------------------- Guards (hoisted; raise before any draw) -------
        if not layers:
            raise ValueError("overlay() requires a non-empty `layers` list")

        # PHASE_13_106 C1 / D106-3: the explicit layers= form does not facet.
        # Faceting is supported through draw(expr, type='a+b', facet_by=col).
        if (facet_by is not None or facet_by_bins is not None
                or facet_by_quantiles is not None):
            raise ValueError(
                "overlay(layers=[...]) does not facet; use "
                "draw(expr, type='hist2d+profile', facet_by=<column>) "
                "(PHASE_13_106)")
        for l in layers:
            t = l.get("type")
            # P1-A: real DFDraw method required, no AttributeError later.
            if not (isinstance(t, str) and hasattr(self, t)):
                raise ValueError(
                    f"overlay: '{t}' is not a DFDraw method. Valid: hist2d, "
                    "hexbin, profile2d, profile, scatter. ('quantiles'/"
                    "'fit-line' are kwargs, not types.)"
                )
            # P1-A v1.5.1 (GPT panel finding): the hasattr check alone is
            # permissive — accepts hist, draw, overlay, _desugar_overlay, etc.
            # Spec §1.2 restricts overlay layers to density bases + overlays.
            # Without this whitelist, `layers=[{hist2d},{hist}]` would render
            # a 1D hist onto the shared 2D axes — silently wrong.
            # Note: scatter3d is handled separately below (more helpful 3D
            # message than the generic "not allowed" — preserves error UX).
            if t == "scatter3d":
                raise ValueError(
                    "overlay: 3D layers are not supported (no shared 2D axes)."
                )
            if t not in _OVERLAY_ALLOWED:
                raise ValueError(
                    f"overlay: '{t}' is not an allowed overlay type. "
                    f"Density base: {sorted(_OVERLAY_DENSITY)}. "
                    f"Overlay layers: {sorted(_OVERLAY_OVERLAYS)}."
                )
            # P1-B: faceting/share params reject at engine level, both surfaces.
            # Faceted primitives return ndarray-of-axes; single-ax threading
            # in this engine cannot consume that (Appendix C reproduction).
            if t == "profile":
                # PHASE_13_111_DF D-4/D-7: the profile layer's quantile
                # display is checked before the density layer is drawn.
                from .plots.profile import validate_quantile_display
                validate_quantile_display(
                    l.get("quantiles"), l.get("quantile_mode"),
                    l.get("central") if l.get("central") is not None
                    else get_style_value("quantile.central_default", "mean"))
            bad = _OVERLAY_NO_FACET & set(l)
            if bad:
                raise ValueError(
                    f"overlay: faceting/share params {sorted(bad)} are not "
                    "supported inside a layer (overlay uses one shared axes). "
                    "Faceted overlay: draw(expr, type='a+b', facet_by=<column>) "
                    "(PHASE_13_106)."
                )

        density = [l["type"] for l in layers if l["type"] in _OVERLAY_DENSITY]
        if len(density) > 1:
            raise ValueError(
                f"overlay: at most one density layer "
                f"{sorted(_OVERLAY_DENSITY)}; got {density}."
            )
        # P2-2: base must be a density type (z-order + colorbar ownership).
        if layers[0]["type"] not in _OVERLAY_DENSITY:
            raise ValueError(
                f"overlay: base layer must be a density type "
                f"{sorted(_OVERLAY_DENSITY)}; got '{layers[0]['type']}'."
            )
        if any(l["type"] == "scatter3d" for l in layers):
            raise ValueError(
                "overlay: 3D layers are not supported (no shared 2D axes)."
            )

        # -------------------- Draw base, lock extent, draw overlays ---------
        base = layers[0]
        fig, ax, base_stats = getattr(self, base["type"])(
            expr, ax=ax, **_overlay_kw(base)
        )
        xr, yr = ax.get_xlim(), ax.get_ylim()
        stats = [base_stats]
        for l in layers[1:]:
            _, _, s = getattr(self, l["type"])(
                expr, ax=ax, **_overlay_kw(l)
            )
            # Post-draw range lock — no primitive has a public x_range=/y_range=
            # kwarg, so we synchronize via set_xlim/set_ylim after each layer.
            ax.set_xlim(xr)
            ax.set_ylim(yr)
            stats.append(s)
        if save:
            fig.savefig(save)
        return fig, ax, {"layers": stats}

    # PHASE_13_106 C1: Figure-level keywords of a faceted overlay.  They
    # belong to the facet grid, never to an individual layer.
    _FACETED_OVERLAY_FIGURE_KEYS = (
        'ncols', 'sharex', 'sharey', 'legend', 'figsize', 'shared_xlabel',
        'shared_ylabel', 'facet_labels', 'figure_margins', 'subplot_spacing',
    )

    # PHASE_13_106 v0.2 (review P1-1): the only faceted overlay type pair.
    # Architect choice D106-3 approved C1 for this ordered pair; other pairs
    # keep the pre-PHASE_13_106 refusal until separately approved.
    _FACETED_OVERLAY_TYPE = 'hist2d+profile'

    # PHASE_13_106 v0.2 (review P1-2): the complete list of keywords a faceted
    # overlay accepts.  Everything else is refused before any Figure is
    # created, so no keyword can reach only one of the two layers (density
    # and profile would then describe different populations) or be dropped.
    #   applied once to the whole frame or to the Figure: selection, sample,
    #       title, auto_title, the Figure keys above, and the internal
    #       draw_batch flag _suppress_layout;
    #   density layer only (hist2d): bins (historical routing of a keyword
    #       both layers accept: the profile keeps its own default X bins),
    #       cmap, colorbar, clabel, vmin, vmax;
    #   profile layer only: quantiles, quantile_mode (PHASE_13_108);
    #   Figure legend: legend (PHASE_13_108, existing legend system).
    _FACETED_OVERLAY_ALLOWED = frozenset((
        'selection', 'sample', 'title', 'auto_title', '_suppress_layout',
        'bins', 'cmap', 'colorbar', 'clabel', 'vmin', 'vmax',
        'quantiles',
        # PHASE_13_108: explicit quantile drawing switch of the profile layer
        # ('auto', 'discrete' lines, 'band', 'nested_band'); presentation only.
        'quantile_mode',
        # PHASE_13_118_DF S1 (Architect decisions A2/A4, 2026-12-10): the fit
        # of the profile layer, by the existing profile fitter on the
        # profile points of each cell, and its text box styling.  The
        # density layer never owns fit= (_OVERLAY_GUARD_PARAMS).
        'fit', 'fit_textbox_kwargs',
    ) + _FACETED_OVERLAY_FIGURE_KEYS)

    def _faceted_overlay(self, expr, type_str, *, facet_by, facet_by_bins,
                         facet_by_quantiles, ax, save, share_changed,
                         overlay_kw, unforwarded=()):
        """Faceted ``type='a+b'`` overlay: one overlay per facet cell.

        PHASE_13_106 C1 (the planned Phase 13.53 scope).  Contract:

        * Global ``selection`` and ``sample`` are applied once to the whole
          frame; the frame is then split by the facet column with the
          existing facet machinery (``facet_by_bins`` /
          ``facet_by_quantiles``).
        * Each cell is the existing unfaceted overlay applied to that cell's
          rows: same layers, same keyword routing (``_desugar_overlay``),
          facet-local automatic edges, one colorbar per cell.
        * Axes are independent by default (``sharex=False``,
          ``sharey=False``) so no cell is clipped to another cell's range;
          the caller may pass ``sharex``/``sharey`` explicitly.
        * Figure presentation follows the faceted profile (PHASE_13_108):
          shared axis titles and one Figure legend by default, ``legend=``
          and ``shared_xlabel``/``shared_ylabel`` override it; one colorbar
          per cell.
        * Returns ``(fig, axes, stats)`` with the faceted envelope
          (``faceted``, ``facet_by``, ``groups``, ``per_group``,
          ``n_total``); each ``per_group[label]`` is
          ``{'layers': [...], 'n': <density-layer entries>}``.  ``n`` counts
          the rows the density layer actually plots (selected, sampled and
          finite in x and y under the default ``nan_policy``), not every
          row that passes ``selection``; ``n_total`` is the sum over cells.
        * Only ``type='hist2d+profile'`` is faceted, and only the keywords in
          ``_FACETED_OVERLAY_ALLOWED`` are accepted.  ``bins=`` sets the
          density bins only; the profile keeps its default X binning (the
          existing overlay routing of a keyword both layers accept).
        * ``fit=`` and ``fit_textbox_kwargs=`` (PHASE_13_118_DF S1) go to
          the profile layer only: each cell is fitted by the existing
          profile fitter on its drawn profile points, so the result equals a
          standalone faceted profile on the same rows; it is stored in
          ``per_group[label]['layers'][1]['fit']``.  A malformed fit spec
          or ``fit_textbox_kwargs`` value is refused before any Figure.

        Refused, before any Figure is created: other type pairs
        (``ValueError``, as before PHASE_13_106); ``weights=`` (with
        quantiles: weighted quantiles are deferred; without: the density map
        would stay unweighted while the profile is weighted); every other
        keyword not in the accepted list, including ``selection_vector``,
        ``weights_vector`` and their label/categorical options, ``group_by``,
        ``same``, ``normalize``, ``summary_fit``, ``range`` and
        ``nan_policy``;
        channel facets (``'vector'``, ``'group_by'``,
        ``'quantiles'``); more than one facet column; vector expressions;
        ``ax=``; and non-default ``share_x``/``share_y``/
        ``share_across_figures``.
        """
        if type_str != self._FACETED_OVERLAY_TYPE:
            raise ValueError(
                f"overlay string form: facet_by= is supported only for "
                f"type='{self._FACETED_OVERLAY_TYPE}' (PHASE_13_106); "
                f"got type='{type_str}'")
        if isinstance(facet_by, list):
            if not facet_by:
                raise ValueError("facet_by list cannot be empty")
            if len(facet_by) != 1 or not isinstance(facet_by[0], str):
                raise NotImplementedError(
                    "faceted overlay supports exactly one ordinary facet "
                    f"column (PHASE_13_106); got facet_by={facet_by!r}")
            facet_by = facet_by[0]
            if isinstance(facet_by_bins, (list, tuple)) and len(facet_by_bins) == 1:
                facet_by_bins = facet_by_bins[0]
        if facet_by in self._VALID_FACET_BY_VALUES_COMMIT1:
            raise NotImplementedError(
                "faceted overlay supports an ordinary data-column facet, not "
                f"facet_by={facet_by!r} (PHASE_13_106)")
        if ax is not None:
            raise ValueError(
                "faceted overlay creates its own Figure; ax= is not supported")
        if share_changed:
            raise NotImplementedError(
                "faceted overlay does not support share_x/share_y/"
                "share_across_figures (PHASE_13_106)")
        kw = dict(overlay_kw)
        selection = kw.pop('selection', None)
        sample = kw.pop('sample', None)
        title = kw.pop('title', None)
        auto_title = kw.pop('auto_title', False)
        figure_kw = {k: kw.pop(k) for k in self._FACETED_OVERLAY_FIGURE_KEYS
                     if k in kw}
        # PHASE_13_108_DF D108-C: legend= / show_legend= use the existing
        # legend system.  "shared" (and the dict form) goes to the facet
        # coordinator's Figure legend composer; per-cell modes ('all',
        # 'first', 'none', False) are applied after drawing; unset means the
        # D108-B default (one Figure legend when the cells draw one).
        # (PHASE_13_106 refused legend= here: test S2_06[legend], replaced.)
        legend_spec = _normalize_legend_spec(figure_kw.pop('legend', None))
        # A cell is the unfaceted overlay of its rows, with its own automatic
        # x/y range.  Shared axes would clip cells with a wider range, so the
        # default is independent axes; the caller may still ask for sharing.
        figure_kw.setdefault('sharex', False)
        figure_kw.setdefault('sharey', False)
        if kw.get('weights') is not None:
            if kw.get('quantiles'):
                raise NotImplementedError(
                    "weighted quantiles deferred to Phase B "
                    "(faceted overlay, PHASE_13_106)")
            raise NotImplementedError(
                "faceted overlay does not support weights=: the density map "
                "would stay unweighted while the profile is weighted "
                "(PHASE_13_106)")
        refused = sorted(set(unforwarded) | {
            k for k, v in kw.items()
            if k not in self._FACETED_OVERLAY_ALLOWED
            and v is not None and v is not False})
        if refused:
            accepted = sorted(k for k in self._FACETED_OVERLAY_ALLOWED
                              if not k.startswith('_'))
            raise NotImplementedError(
                "faceted overlay (PHASE_13_106) does not support "
                + ", ".join(f"{k}=" for k in refused)
                + "; accepted keywords: " + ", ".join(accepted))
        # PHASE_13_118_DF S1: a fit specification or text box option the
        # profile layer would reject is refused here, before any Figure
        # exists, with the owner's own message (inside the first cell it
        # would leave an empty Figure behind).  v0.2 (review findings C01,
        # C02): the checks are the fitter's and the text box's own,
        # check_fit_dict and check_fit_textbox_kwargs, not a copy.
        if kw.get('fit') is not None:
            from .plots.fits import validate_fit_spec, read_one_pass_fit_values
            # S1r (re-review C118-S1-RR-01): read a one-pass 'initial' once,
            # so the check and every cell use the same values.
            kw['fit'] = read_one_pass_fit_values(kw['fit'])
            validate_fit_spec(kw['fit'], 1)
        if kw.get('fit_textbox_kwargs') is not None:
            from .plots._fit_render import check_fit_textbox_kwargs
            check_fit_textbox_kwargs(kw['fit_textbox_kwargs'])
        # PHASE_13_108: check the quantile drawing switch before any Figure
        # exists (the profile owner would only reject it inside the first
        # cell).  Same values and message as plots/profile.py.
        _quantile_mode = kw.get('quantile_mode')
        if _quantile_mode is not None and _quantile_mode not in (
                'auto', 'error_bars', 'band', 'discrete', 'nested_band'):
            raise ValueError(
                f"quantile_mode must be 'auto', 'error_bars', 'band', "
                f"'discrete', or 'nested_band', got {_quantile_mode!r}")
        # PHASE_13_111_DF D-4/D-7: also before any Figure exists.
        from .plots.profile import validate_quantile_display
        validate_quantile_display(
            kw.get('quantiles'), _quantile_mode,
            kw.get('central') if kw.get('central') is not None
            else get_style_value("quantile.central_default", "mean"))
        y_expr, x_expr = self._parse_expr(expr)
        if isinstance(y_expr, list) or isinstance(x_expr, list):
            raise NotImplementedError(
                "faceted overlay does not support expression vectors "
                "(PHASE_13_106)")
        # Same layer ownership and refusals as the unfaceted overlay.
        layers = self._desugar_overlay(type_str, **kw)
        df = self._apply_selection(self.df, selection)
        df = self._apply_sampling(df, sample)
        self._validate_facet_by_binning(
            facet_by, facet_by_bins, facet_by_quantiles, df)
        if y_expr not in df.columns:
            df = df.assign(**{y_expr: self._eval_column(y_expr)})
        if x_expr not in df.columns:
            df = df.assign(**{x_expr: self._eval_column(x_expr)})
        fig, axes, stats = self._dispatch_faceted_render(
            df=df, x_expr=x_expr, y_expr=y_expr, facet_by=facet_by,
            plot_kind='overlay', title=title, auto_title=auto_title,
            quantiles=kw.get('quantiles'),
            selection=selection, facet_by_bins=facet_by_bins,
            facet_by_quantiles=facet_by_quantiles,
            _overlay_layers=layers,
            _facet_legend_spec=legend_spec,
            **figure_kw)
        if legend_spec is not None and legend_spec['mode'] != 'shared':
            _apply_legend_mode(fig, legend_spec)
        if save:
            fig.savefig(save)
        return fig, axes, stats

    def _desugar_overlay(
        self, type_str: str, **kw: Any
    ) -> List[Dict[str, Any]]:
        """Convert ``"A+B"``-form to ``layers=[{'type':A,...}, {'type':B,...}]``.

        Routing policy (spec §1.4):

        - faceting/share params → ``ValueError`` (rejected; Phase 13.53 scope)
        - whole-plot params (``selection``, ``sample``, ``nan_policy``,
          ``selection_vector``, ``weights_vector``) → replicated to every layer
        - layer-unique params (accepted by exactly one of the layer types) →
          that layer
        - shared layer-specific params (accepted by ≥2 layers) → base layer only
        - params accepted by no layer → ``ValueError`` (use ``layers=[...]``)

        The cheap string-form guards repeat what the engine also checks,
        producing a clearer early message before signature inspection.
        """
        parts = type_str.split("+")
        # P1-A early: validate every token before reading signatures.
        for p in parts:
            if not hasattr(self, p):
                raise ValueError(
                    f"overlay: '{p}' is not a DFDraw method. "
                    "Valid: hist2d, hexbin, profile2d, profile, scatter."
                )
            # P1-A v1.5.1 (GPT panel finding): whitelist enforcement at sugar
            # surface mirrors the engine guard, so messaging is clear in both
            # surfaces. Without this, `type="hist2d+hist"` would pass the
            # hasattr check and reach the engine, where the v1.5.1 whitelist
            # guard above raises — but the sugar-surface error is clearer.
            if p not in _OVERLAY_ALLOWED:
                raise ValueError(
                    f"overlay: '{p}' is not an allowed overlay type. "
                    f"Density base: {sorted(_OVERLAY_DENSITY)}. "
                    f"Overlay layers: {sorted(_OVERLAY_OVERLAYS)}."
                )
        sigs = {
            p: (set(inspect.signature(getattr(self, p)).parameters)
                - _OVERLAY_GUARD_PARAMS.get(p, set()))
            for p in parts
        }
        layers: List[Dict[str, Any]] = [{"type": p} for p in parts]
        for k, v in kw.items():
            # Phase 13.55.DF: _suppress_layout is a dfdraw-internal flag
            # set by draw_batch list-form to defer tight_layout to
            # constrained_layout. It does not belong on any specific
            # overlay layer; the typed methods consume it via **kwargs.
            # Skip the per-layer accept-check (it would always reject)
            # and forward to all layers so whichever renders first
            # consumes it.
            if k == '_suppress_layout':
                for i in range(len(layers)):
                    layers[i][k] = v
                continue
            # P1-B: faceting/share rejected on string surface too (engine
            # would also reject, but a clearer early message is helpful).
            if k in _OVERLAY_NO_FACET:
                raise ValueError(
                    f"overlay string form: {k}= is not supported; faceting "
                    "uses facet_by=<column> with one overlay per facet cell "
                    "(PHASE_13_106)."
                )
            owners = [i for i, p in enumerate(parts) if k in sigs[p]]
            if not owners:
                raise ValueError(
                    f"overlay: {k}= not accepted by any of {parts}; "
                    "use layers=[...]"
                )
            if k in _OVERLAY_WHOLE_PLOT:
                # Whole-plot: replicate to every accepting layer.
                for i in owners:
                    layers[i][k] = v
            elif len(owners) == 1:
                # Unique to one layer → that layer owns it.
                layers[owners[0]][k] = v
            else:
                # Shared, layer-specific → base layer only.
                # Per-layer values require the layers=[...] form.
                layers[0][k] = v
        return layers

    def hist2d(
        self,
        expr: str,
        selection: Optional[Union[str, np.ndarray, callable]] = None,
        sample: Optional[int] = None,
        bins: Optional[Union[int, List[int], Tuple[int, int]]] = None,
        range: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
        norm: Optional[str] = None,
        stats: Optional[Union[bool, List[str]]] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        ax=None,
        save: Optional[str] = None,
        group_by: Optional[str] = None,
        facet: bool = False,
        ncols: Optional[int] = None,
        sharex: bool = True,
        sharey: bool = True,
        top_k: Optional[int] = None,
        cmap: Optional[str] = None,
        colorbar: bool = True,
        clabel: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        # Phase 13.12.DF v1.2: Auto-title
        auto_title: Union[bool, str] = False,
        # Phase 13.13.DF: same=True (AD-15)
        same: bool = False,
        # Phase 13.18.DF: Robust statistics
        stat_fields: Optional[Union[str, List[str]]] = None,
        # Phase 13.28.DF: NaN/inf filter policy (AD-70)
        nan_policy: str = "filter",
        # Phase 13.32.DF Sub-fix 3 (AD-79): extend AD-78 facet_by column-mode to hist2d
        facet_by: Optional[Union[str, List[str]]] = None,
        facet_by_bins: Optional[Union[int, List[Optional[int]]]] = None,
        facet_by_quantiles: Optional[Union[int, List]] = None,
        # Phase 13.41.DF v1.6 + FIX1: N-D faceting axis-sharing controls
        share_x: str = 'all',
        share_y: str = 'all',
        share_across_figures: bool = True,
        # Phase 13.50.DF step 7f R4 spec-conformance — summary_fit kwarg
        # exposed on hist2d. v2.5 §2 IN-scope listed summary_fit.placement
        # with no exclusion for hist2d; the step-5 ship omitted forwarding
        # at the hist2d dispatch call site (drawer.py:6140), which was an
        # undisclosed partial implementation. R4 of the v2.5 panel feedback
        # called this out as a should-have-been-in-scope miss. Pattern A
        # discipline: named param here, explicit forwarding below at
        # _dispatch_faceted_render call site, NEVER in
        # _HIST2D_FORWARDED_NAMES (would leak through to ax.hist2d() and
        # raise an unexpected-kwarg error).
        summary_fit: Optional[Union[str, List[str], Dict]] = None,
        # Phase 13.51 §1.3 (audit S-8 I-1): time_format= for hist2d
        # — forwarded to draw_hist2d() which applies the DateFormatter
        # in post-render mirroring draw_hist() pattern.
        time_format: Optional[str] = None,
        # Phase 13.51 §1.3 (audit S-8 fit-guard): hist2d does not support
        # inline fit overlays in this phase. A future Batch 4 phase may
        # add it. Raise a clean ValueError instead of leaking matplotlib's
        # `QuadMesh.set() got unexpected keyword argument 'fit'`.
        fit: Optional[Any] = None,
        **kwargs
    ) -> DrawResult:
        """
        Draw 2D histogram (density plot).
        
        Parameters
        ----------
        expr : str
            Expression in "y:x" format.
        selection : optional
            Data selection/cut.
        sample : int, optional
            Max points to use.
        bins : int, list, or tuple, optional
            Number of bins ([nx, ny] or single int).
        range : tuple, optional
            ((xmin, xmax), (ymin, ymax)) range.
        norm : str, optional
            Normalization: "count", "density", "log".
        stats : bool or list, optional
            Show stats box.
        title : str, optional
            Plot title.
        xlabel, ylabel : str, optional
            Axis labels.
        ax : Axes, optional
            Existing axes.
        save : str, optional
            Save path.
        group_by : str, optional
            Column for grouping.
        facet : bool, default False
            Create subplots for groups (requires group_by).
        ncols : int, optional
            Number of columns for facet grid.
        sharex : bool, default True
            Share x-axis in facet mode.
        sharey : bool, default True
            Share y-axis in facet mode.
        top_k : int, optional
            Show only top K groups.
        cmap : str, optional
            Colormap name.
        colorbar : bool, default True
            Show colorbar.
        clabel : str, optional
            Colorbar label.
        vmin, vmax : float, optional
            Color scale limits.
        same : bool, default False
            If True, overlay on last axes. Phase 13.13.DF (AD-15).
            Useful for overlaying profile on hist2d.
        **kwargs
            Additional arguments.
        
        Returns
        -------
        tuple
            (fig, ax, stats_dict)
        """
        from .plots.histogram import draw_hist2d

        # Phase 13.57.DF AF-2' (K-1/K-3): C-7 typo guard extended to the
        # typed-method surface. Pre-13.57, a misspelled or inapplicable
        # kwarg on this surface bypassed the draw()-level guard and crashed
        # inside matplotlib (Line2D.set()/PathCollection.set()) or dropped
        # silently. Close-match -> error naming the proper parameter
        # (architect K-2 Option A); inapplicable dfdraw-semantic kwarg ->
        # clean error; genuinely unknown -> warning.
        if kwargs:
            self._kwarg_typo_guard(kwargs, method='hist2d')

        
        # Phase 13.51 §1.3 (audit S-8 fit-guard): hist2d does not support
        # inline fit overlays in this phase. Convert the previously-cryptic
        # matplotlib error (`QuadMesh.set() got unexpected keyword argument
        # 'fit'`) into a clean ValueError with workaround guidance.
        if fit is not None:
            raise ValueError(
                "hist2d() does not support fit= in Phase 13.51. "
                "Fit overlays on 2D density are tracked as audit finding "
                "S-8 for Batch 4. Workaround: use d.profile('z:y:x', fit=...) "
                "if you want a fit on per-cell aggregates, or compute the "
                "fit externally and add it as a contour."
            )

        # Parse expression
        y_expr, x_expr = self._parse_expr(expr)
        
        # Phase 13.27.DF Commit 2 (v1.2 §4.1.1, §5.5): hist2d does not support
        # per-curve selection/weights vectors (2D density is single-surface).
        # The _HIST2D_FORWARDED_NAMES tuple already excludes them, but **kwargs
        # catch-all permits direct calls — surface a clear TypeError before
        # the kwargs leak through matplotlib's QuadMesh.set().
        for _bad in ('selection_vector', 'weights_vector'):
            if _bad in kwargs:
                raise TypeError(
                    f"hist2d() got an unexpected keyword argument {_bad!r} "
                    f"(Phase 13.27 Commit 2: hist2d does not support per-curve "
                    f"selection/weights vectors; use hist or profile instead)"
                )

        # Phase 13.16.DF: vector not supported in hist2d (2D density is single-surface)
        if isinstance(y_expr, list):
            raise ValueError(
                "Vector expressions are not supported by hist2d(). "
                "2D density plots are fundamentally single-surface. "
                "Use profile(), hist(), or scatter() for vector overlays."
            )
        
        if x_expr is None:
            raise ValueError(
                f"hist2d requires 'y:x' format, got '{expr}'"
            )
        
        # Phase 13.13.DF: Resolve axes for same=True
        resolved_ax, is_new = self._resolve_axes(same, ax)
        if is_new:
            self._reset_color_cycle()
            ax = None
        else:
            ax = resolved_ax
        
        # Apply selection and sampling
        df = self._apply_selection(self.df, selection)
        df = self._apply_sampling(df, sample)

        # Phase 13.32.DF Sub-fix 3: validate facet_by_bins/_quantiles at entry
        self._validate_facet_by_binning(
            facet_by, facet_by_bins, facet_by_quantiles, df
        )
        
        # Evaluate expressions if needed
        if y_expr not in df.columns:
            df = df.assign(**{y_expr: self._eval_column(y_expr)})
        if x_expr not in df.columns:
            df = df.assign(**{x_expr: self._eval_column(x_expr)})
        
        # Apply duck-typed label lookup if not explicitly set
        if xlabel is None:
            duck_label = self._get_label(x_expr)
            if duck_label is not None:
                xlabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF
        if ylabel is None:
            duck_label = self._get_label(y_expr)
            if duck_label is not None:
                ylabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF

        # Phase 13.32.DF Sub-fix 3 (AD-79): facet_by-driven dispatch via the
        # channel framework. Takes precedence over legacy facet=True path.
        _effective_facet_by = facet_by
        if not _effective_facet_by and facet and group_by is not None:
            _effective_facet_by = 'group_by'  # AD-67 backward-compat
        if _effective_facet_by is not None:
            fig, axes, stats_dict = self._dispatch_faceted_render(
                df=df, x_expr=x_expr, y_expr=y_expr,
                facet_by=_effective_facet_by, plot_kind='hist2d',
                bins=bins, range=range, norm=norm,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                group_by=group_by, top_k=top_k, ncols=ncols,
                sharex=sharex, sharey=sharey,
                cmap=cmap, colorbar=colorbar, clabel=clabel,
                vmin=vmin, vmax=vmax,
                auto_title=auto_title, selection=selection,
                stat_fields=stat_fields,
                nan_policy=nan_policy,
                # PHASE_13_86 Stage A: hist2d time formatting is already
                # supported by the scalar owner; preserve it in facet cells.
                time_format=time_format,
                facet_by_bins=facet_by_bins,
                facet_by_quantiles=facet_by_quantiles,
                # Phase 13.41.DF v1.6 + FIX1: forward N-D axis-sharing controls
                share_x=share_x,
                share_y=share_y,
                share_across_figures=share_across_figures,
                # Phase 13.50.DF step 7f R4 — explicit summary_fit forwarding
                # (Pattern A: named here, never in _HIST2D_FORWARDED_NAMES;
                # _dispatch_faceted_render.pop()s it out of plot_kwargs and
                # routes via _maybe_attach_summary_fit AFTER per-subplot
                # render returns). This call site was the v2.5 §2 / R4 miss.
                summary_fit=summary_fit,
                **kwargs
            )
        # Facet mode (legacy path, same=True ignored in facet mode)
        elif facet and group_by is not None:
            from .facet import facet_hist2d
            fig, axes, stats_dict = facet_hist2d(
                df, x_expr, y_expr, group_by,
                top_k=top_k, ncols=ncols, sharex=sharex, sharey=sharey,
                suptitle=title, bins=bins, range=range, norm=norm,
                stats=stats, xlabel=xlabel, ylabel=ylabel,
                cmap=cmap, colorbar=colorbar, clabel=clabel,
                vmin=vmin, vmax=vmax, **kwargs
            )
        else:
            # Standard mode
            fig, ax, stats_dict = draw_hist2d(
                df, x_expr, y_expr,
                ax=ax, bins=bins, range=range, norm=norm,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                cmap=cmap, colorbar=colorbar, clabel=clabel,
                vmin=vmin, vmax=vmax,
                # Phase 13.12.DF v1.2: auto-title
                auto_title=auto_title, selection=selection,
                # Phase 13.18.DF: robust statistics
                stat_fields=stat_fields,
                # Phase 13.28.DF: NaN/inf filter policy
                nan_policy=nan_policy,
                # Phase 13.51 §1.3 (audit S-8 I-1)
                time_format=time_format,
                **kwargs
            )
            axes = ax
            
            # Phase 13.13.DF: Store axes for same=True chain
            self._last_ax = ax
        
        # Save if requested
        if save:
            fig.savefig(save, dpi=get_style_value("figure.dpi", 100),
                       bbox_inches="tight")
        
        return fig, axes, stats_dict
    
    def hexbin(
        self,
        expr: str,
        selection: Optional[Union[str, np.ndarray, callable]] = None,
        sample: Optional[int] = None,
        gridsize: int = 50,
        extent: Optional[Tuple[float, float, float, float]] = None,
        norm: Optional[str] = None,
        stats: Optional[Union[bool, List[str]]] = None,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        ax=None,
        save: Optional[str] = None,
        group_by: Optional[str] = None,
        facet: bool = False,
        ncols: Optional[int] = None,
        sharex: bool = True,
        sharey: bool = True,
        top_k: Optional[int] = None,
        cmap: Optional[str] = None,
        colorbar: bool = True,
        clabel: Optional[str] = None,
        mincnt: Optional[int] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        # Phase 13.12.DF v1.2: Auto-title
        auto_title: Union[bool, str] = False,
        # Phase 13.13.DF: same=True (AD-15)
        same: bool = False,
        # Phase 13.51 §1.3 (audit S-7 guards): hexbin does not yet support
        # range=/facet_by= in this phase. Convert previously-cryptic
        # matplotlib errors (`PolyCollection.set() got unexpected keyword
        # argument 'facet_by'`) into clean ValueErrors with workaround.
        range: Optional[Any] = None,
        facet_by: Optional[Any] = None,
        **kwargs
    ) -> DrawResult:
        """
        Draw hexbin plot (2D density with hexagonal bins).
        
        Better than hist2d for large datasets - hexagons tile more 
        efficiently and avoid alignment artifacts.
        
        Parameters
        ----------
        expr : str
            Expression in "y:x" format.
        selection : optional
            Data selection/cut.
        sample : int, optional
            Max points to use.
        gridsize : int, default 50
            Number of hexagons in x-direction.
        extent : tuple, optional
            (xmin, xmax, ymin, ymax) extent.
        norm : str, optional
            Normalization: None (count), "log".
        stats : bool or list, optional
            Show stats box.
        title : str, optional
            Plot title.
        xlabel, ylabel : str, optional
            Axis labels.
        ax : Axes, optional
            Existing axes.
        save : str, optional
            Save path.
        group_by : str, optional
            Column for grouping.
        facet : bool, default False
            Create subplots for groups (requires group_by).
        ncols : int, optional
            Number of columns for facet grid.
        sharex : bool, default True
            Share x-axis in facet mode.
        sharey : bool, default True
            Share y-axis in facet mode.
        top_k : int, optional
            Show only top K groups.
        cmap : str, optional
            Colormap name.
        colorbar : bool, default True
            Show colorbar.
        clabel : str, optional
            Colorbar label.
        mincnt : int, optional
            Minimum count to display a hexagon.
        vmin, vmax : float, optional
            Color scale limits.
        same : bool, default False
            If True, overlay on last axes. Phase 13.13.DF (AD-15).
            Useful for overlaying profile on hexbin.
        **kwargs
            Additional arguments to plt.hexbin().
        
        Returns
        -------
        tuple
            (fig, ax, stats_dict)
        """
        from .plots.histogram import draw_hexbin

        # Phase 13.57.DF AF-2' (K-1/K-3): C-7 typo guard extended to the
        # typed-method surface. Pre-13.57, a misspelled or inapplicable
        # kwarg on this surface bypassed the draw()-level guard and crashed
        # inside matplotlib (Line2D.set()/PathCollection.set()) or dropped
        # silently. Close-match -> error naming the proper parameter
        # (architect K-2 Option A); inapplicable dfdraw-semantic kwarg ->
        # clean error; genuinely unknown -> warning.
        if kwargs:
            self._kwarg_typo_guard(kwargs, method='hexbin')

        
        # Phase 13.51 §1.3 (audit S-7 guards): hexbin does not support
        # range=/facet_by= in this phase. Tracked as audit finding S-7 for
        # Batch 4 (full hexbin modifier parity).
        if facet_by is not None:
            raise ValueError(
                "hexbin() does not support facet_by= in Phase 13.51. "
                "Use hist2d() or profile('z:y:x') for faceted 2D rendering. "
                "Tracked as audit finding S-7 for Batch 4."
            )
        if range is not None:
            raise ValueError(
                "hexbin() does not accept range=; use extent=(xlo,xhi,ylo,yhi) instead. "
                "(hexbin grammar; range= harmonization tracked as audit finding S-7 "
                "for Batch 4.)"
            )

        # Parse expression
        y_expr, x_expr = self._parse_expr(expr)
        
        # Phase 13.16.DF: vector not supported in hexbin (2D density is single-surface)
        if isinstance(y_expr, list):
            raise ValueError(
                "Vector expressions are not supported by hexbin(). "
                "2D density plots are fundamentally single-surface. "
                "Use profile(), hist(), or scatter() for vector overlays."
            )
        
        if x_expr is None:
            raise ValueError(
                f"hexbin requires 'y:x' format, got '{expr}'"
            )
        
        # Phase 13.13.DF: Resolve axes for same=True
        resolved_ax, is_new = self._resolve_axes(same, ax)
        if is_new:
            self._reset_color_cycle()
            ax = None
        else:
            ax = resolved_ax
        
        # Apply selection and sampling
        df = self._apply_selection(self.df, selection)
        df = self._apply_sampling(df, sample)
        
        # Evaluate expressions if needed
        if y_expr not in df.columns:
            df = df.assign(**{y_expr: self._eval_column(y_expr)})
        if x_expr not in df.columns:
            df = df.assign(**{x_expr: self._eval_column(x_expr)})
        
        # Apply duck-typed label lookup if not explicitly set
        if xlabel is None:
            duck_label = self._get_label(x_expr)
            if duck_label is not None:
                xlabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF
        if ylabel is None:
            duck_label = self._get_label(y_expr)
            if duck_label is not None:
                ylabel = _MetadataLabel(duck_label)   # PHASE_13_114_DF
        
        # Facet mode (same=True ignored in facet mode)
        if facet and group_by is not None:
            from .facet import facet_hexbin
            fig, axes, stats_dict = facet_hexbin(
                df, x_expr, y_expr, group_by,
                top_k=top_k, ncols=ncols, sharex=sharex, sharey=sharey,
                suptitle=title, gridsize=gridsize, extent=extent, norm=norm,
                stats=stats, xlabel=xlabel, ylabel=ylabel,
                cmap=cmap, colorbar=colorbar, clabel=clabel,
                mincnt=mincnt, vmin=vmin, vmax=vmax, **kwargs
            )
        else:
            # Standard mode
            fig, ax, stats_dict = draw_hexbin(
                df, x_expr, y_expr,
                ax=ax, gridsize=gridsize, extent=extent, norm=norm,
                stats=stats, title=title, xlabel=xlabel, ylabel=ylabel,
                cmap=cmap, colorbar=colorbar, clabel=clabel,
                mincnt=mincnt, vmin=vmin, vmax=vmax,
                # Phase 13.12.DF v1.2: auto-title
                auto_title=auto_title, selection=selection,
                **kwargs
            )
            axes = ax
            
            # Phase 13.13.DF: Store axes for same=True chain
            self._last_ax = ax
        
        # Save if requested
        if save:
            fig.savefig(save, dpi=get_style_value("figure.dpi", 100),
                       bbox_inches="tight")
        
        return fig, axes, stats_dict
    
    # =========================================================================
    # Statistics Method
    # =========================================================================
    
    def stats(
        self,
        expr: str,
        selection: Optional[Union[str, np.ndarray, callable]] = None,
        group_by: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Compute statistics without plotting.
        
        Parameters
        ----------
        expr : str
            Expression in "y:x" or "x" format.
        selection : optional
            Data selection.
        group_by : str, optional
            Compute stats per group.
        
        Returns
        -------
        DataFrame
            Statistics table.
        """
        from .stats import compute_stats
        
        df = self._apply_selection(self.df, selection)
        y_expr, x_expr = self._parse_expr(expr)
        
        # Phase 13.16.DF: vector support - per-pair stats
        if isinstance(y_expr, list):
            stats_list = []
            for y, x in zip(y_expr, x_expr):
                stats_list.append(compute_stats(df, y, x, group_by=group_by))
            return stats_list
        
        return compute_stats(df, y_expr, x_expr, group_by=group_by)
    
    # =========================================================================
    # Annotation Methods (Phase 12.4b5)
    # =========================================================================
    
    def add_statistics_box(
        self, 
        ax, 
        values, 
        position: str = 'upper right',
        expected_mean: Optional[float] = None, 
        expected_std: Optional[float] = None,
        precision: int = 3, 
        fontsize: int = 8, 
        alpha: float = 0.5
    ):
        """
        Add statistics annotation box to axis.
        
        Generic method for any histogram.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Matplotlib axis to annotate.
        values : array-like
            Array of values for statistics computation.
        position : str, default 'upper right'
            Box position: 'upper right', 'upper left', 'lower right', 'lower left'.
        expected_mean : float, optional
            If provided, show Δμ = mean - expected.
        expected_std : float, optional
            If provided, show Δσ = std - expected.
        precision : int, default 3
            Decimal places for values.
        fontsize : int, default 8
            Font size for text.
        alpha : float, default 0.5
            Background transparency.
            
        Returns
        -------
        matplotlib.text.Text
            The created text artist.
        """
        values = np.asarray(values)
        values = values[~np.isnan(values)]
        
        if len(values) == 0:
            return None
        
        mean = np.mean(values)
        std = np.std(values)
        n = len(values)
        
        # Build annotation text
        lines = [
            f"n = {n:,}",
            f"μ = {mean:.{precision}f}",
            f"σ = {std:.{precision}f}",
        ]
        
        if expected_mean is not None:
            delta_mean = mean - expected_mean
            lines.append(f"Δμ = {delta_mean:+.{precision}f}")
        
        if expected_std is not None:
            delta_std = std - expected_std
            lines.append(f"Δσ = {delta_std:+.{precision}f}")
        
        text = "\n".join(lines)
        
        # Position mapping
        positions = {
            'upper right': (0.95, 0.95, 'top', 'right'),
            'upper left': (0.05, 0.95, 'top', 'left'),
            'lower right': (0.95, 0.05, 'bottom', 'right'),
            'lower left': (0.05, 0.05, 'bottom', 'left'),
        }
        x, y, va, ha = positions.get(position, positions['upper right'])
        
        text_artist = ax.text(
            x, y, text, transform=ax.transAxes,
            verticalalignment=va, horizontalalignment=ha,
            fontsize=fontsize, fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=alpha)
        )
        
        return text_artist
    
    def add_reference_overlay(
        self, 
        ax, 
        func: str = 'gaussian', 
        mu: float = 0, 
        sigma: float = 1,
        label: Optional[str] = None, 
        color: str = 'red', 
        linestyle: str = '--',
        linewidth: float = 1.5, 
        show_legend: bool = True, 
        n_points: int = 100
    ):
        """
        Add reference function overlay scaled to histogram.
        
        Generic method for any histogram.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Matplotlib axis containing a histogram.
        func : str or callable, default 'gaussian'
            'gaussian' or callable f(x) -> y.
        mu : float, default 0
            Mean parameter for gaussian.
        sigma : float, default 1
            Std parameter for gaussian.
        label : str, optional
            Legend label (default: 'N(μ,σ)' for gaussian).
        color : str, default 'red'
            Line color.
        linestyle : str, default '--'
            Line style.
        linewidth : float, default 1.5
            Line width.
        show_legend : bool, default True
            Whether to add legend.
        n_points : int, default 100
            Number of points for curve.
            
        Returns
        -------
        matplotlib.lines.Line2D or None
            The created line artist, or None if no histogram found.
        """
        # Get histogram data for scaling
        patches = ax.patches
        if not patches:
            return None
        
        # Handle both Rectangle and Polygon patches
        heights = []
        widths = []
        lefts = []
        
        for p in patches:
            if hasattr(p, 'get_height') and hasattr(p, 'get_width'):
                # Rectangle patch (standard bar histogram)
                heights.append(p.get_height())
                widths.append(p.get_width())
                lefts.append(p.get_x())
            elif hasattr(p, 'get_xy'):
                # Polygon patch (stepfilled histogram from DFDraw)
                # Extract bounds from polygon vertices
                xy = p.get_xy()
                if len(xy) > 0:
                    x_coords = xy[:, 0]
                    y_coords = xy[:, 1]
                    lefts.append(np.min(x_coords))
                    # Approximate height and width from polygon bounds
                    heights.append(np.max(y_coords))
                    widths.append(np.max(x_coords) - np.min(x_coords))
        
        if not heights or not widths:
            return None
        
        # Calculate total area for scaling
        if len(heights) > 1:
            # Multiple patches - sum individual areas
            total_area = sum(h * w for h, w in zip(heights, widths))
            x_min = min(lefts)
            x_max = max(lefts) + widths[-1] if widths else max(lefts)
        else:
            # Single polygon - use axis limits
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            x_min, x_max = xlim
            # Estimate area from visible histogram
            total_area = heights[0] * (x_max - x_min) / 2  # Rough estimate
        
        # Extend range slightly
        x_range = x_max - x_min
        x = np.linspace(x_min - 0.1 * x_range, x_max + 0.1 * x_range, n_points)
        
        # Generate reference curve
        if func == 'gaussian':
            y = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2)
            if label is None:
                label = f'N({mu},{sigma})' if (mu != 0 or sigma != 1) else 'N(0,1)'
        elif callable(func):
            y = func(x)
            if label is None:
                label = 'Reference'
        else:
            raise ValueError(f"func must be 'gaussian' or callable, got {func}")
        
        # Scale to histogram
        y_scaled = y * total_area
        
        line_artist, = ax.plot(x, y_scaled, color=color, linestyle=linestyle,
                               linewidth=linewidth, label=label)
        
        if show_legend:
            ax.legend(loc='upper left', fontsize=8)
        
        return line_artist
    
    # =========================================================================
    # Batch Processing
    # =========================================================================
    
    def draw_batch(
        self,
        specs: Union[Dict[str, Dict[str, Any]], List[Dict[str, Any]], str],
        save_dir: Optional[str] = None,
        defaults: Optional[Dict[str, Any]] = None,
        on_error: str = 'raise',  # Phase 13.55.DF D-2: changed from 'skip' (BREAKING); silent-skip available via explicit on_error='skip'
        verbose: Union[bool, int] = True,
        save_format: str = 'png',
        dpi: int = 150,
        close_figures: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Draw multiple figures from specification.
        
        Supports two formats:
        
        **Dict format (original):** Each key is a plot name, value is a spec dict.
        Each spec produces one independent figure.
        
        **List format (Phase 13.14.DF):** List of group dicts. Each group produces
        one figure with subplots. Group-level defaults cascade to individual plots
        (option hierarchy: kwargs < batch defaults < group defaults < plot spec).
        
        Parameters
        ----------
        specs : dict, list, or str
            Dict format: ``{'name': {'expr': 'y:x', ...}, ...}``
            List format: ``[{'name': 'fig1', 'defaults': {...}, 'plots': [...]}, ...]``
            String: path to YAML/JSON file (dict format only).
        save_dir : str, optional
            Directory to save figures. Created if doesn't exist.
        defaults : dict, optional
            Default parameters applied to all plots (overridden by per-plot specs).
        on_error : str, default 'raise' (Phase 13.55.DF D-2 BREAKING; was 'skip' prior to v1.13)
            'skip': Continue on errors, collect in results['_errors']
            'raise': Stop on first error
        verbose : bool or int, default True
            Verbosity level:
            - ``False`` / ``0``: Silent — no output.
            - ``True`` / ``1``: Progress — group names, save paths, summary.
            - ``2``: Debug — also prints merged parameters per plot.
        save_format : str, default 'png'
            Output format: 'png', 'pdf', 'svg', etc.
        dpi : int, default 150
            Figure resolution for saving.
        close_figures : bool, default True
            Close figures after saving (recommended for large batches).
        **kwargs
            Additional parameters passed to all plot methods.
        
        Returns
        -------
        dict
            Results dictionary with plot results, errors, and summary.
            
            Dict format: ``{'name': {'stats': dict, 'fig': Figure, 'ax': Axes, 'path': str}, ...}``
            List format: ``{'name': {'fig': Figure, 'axes': list, 'stats': list, 'path': str}, ...}``
        
        Examples
        --------
        Dict format (original):
        
        >>> specs = {
        ...     'hist_x': {'expr': 'x', 'bins': 50},
        ...     'profile_yx': {'expr': 'y:x', 'type': 'profile', 'bins': 100},
        ... }
        >>> results = plotter.draw_batch(specs, save_dir='plots/')
        
        List format (Phase 13.14.DF — defaults hierarchy + subplot grid):
        
        >>> specs = [{
        ...     'name': 'residuals_qa',
        ...     'suptitle': 'ITS-TPC Residuals QA',
        ...     'ncols': 2,
        ...     'figsize': (16, 12),
        ...     'savefig': 'residuals_qa.png',
        ...     'defaults': {
        ...         'type': 'profile', 'bins': 152, 'min_entries': 250,
        ...         'selection': 'group_count>100',
        ...     },
        ...     'plots': [
        ...         {'expr': 'dystd:row', 'group_by': 'mP4_bin'},
        ...         {'expr': 'Side.dy:xM', 'group_by': 'mP4', 'group_by_quantiles': 10},
        ...         {'expr': 'Side.dy:row'},
        ...     ]
        ... }]
        >>> results = plotter.draw_batch(specs, dpi=150)
        """
        import os
        import matplotlib.pyplot as plt
        
        # Phase 13.14.DF: Detect list format → group mode
        if isinstance(specs, list):
            return self._draw_batch_groups(
                specs, save_dir=save_dir, defaults=defaults,
                on_error=on_error, verbose=verbose, save_format=save_format,
                dpi=dpi, close_figures=close_figures, **kwargs
            )
        
        # Load from file if string path provided
        if isinstance(specs, str):
            specs = self._load_specs_file(specs)
        
        # Create save directory if needed
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        results = {}
        errors = {}
        n = len(specs)
        
        for i, (name, spec) in enumerate(specs.items()):
            if verbose:
                print(f"[{i+1}/{n}] {name}", end="", flush=True)
            
            try:
                # Merge: kwargs < defaults < spec
                merged = {**kwargs, **(defaults or {}), **spec}
                
                # Extract required 'expr'
                if 'expr' not in merged:
                    raise ValueError(f"Missing 'expr' in spec for '{name}'")
                expr = merged.pop('expr')
                
                # Determine plot type
                plot_type = merged.pop('type', None)
                if plot_type is None:
                    plot_type = 'hist' if ':' not in expr else 'scatter'
                
                # Phase 13.55.DF (D-1, D-3, D-4): route through draw() so
                # batch surface inherits all draw() dispatch features —
                # profile2d/scatter3d wrappers (Phase 13.51 S-5), type
                # aliases like 'histo' (Phase 13.46 C-2), and overlay
                # sugar 'A+B' (Phase 13.52). The prior hardcoded
                # valid_types whitelist was 4 phases behind. Reference:
                # PHASE_13_55_DF_DrawBatchAudit_Proposal_v1_2.md §3.
                # _GROUP_KEYS is already stripped above this site in the
                # list-form; dict-form has no group metadata to strip.
                fig, ax, stats = self.draw(expr, type=plot_type, **merged)
                
                # Build result entry
                result_entry = {'stats': stats, 'fig': fig, 'ax': ax, 'path': None}
                
                # Save if directory specified
                if save_dir:
                    path = os.path.join(save_dir, f"{name}.{save_format}")
                    fig.savefig(path, dpi=dpi, bbox_inches='tight')
                    result_entry['path'] = path
                    
                    if close_figures:
                        plt.close(fig)
                        result_entry['fig'] = None
                        result_entry['ax'] = None
                    
                    if verbose:
                        print(f" → {path}")
                elif verbose:
                    print()
                
                results[name] = result_entry
                
            except Exception as e:
                errors[name] = str(e)
                if verbose:
                    print(f" ✗ {e}")
                if on_error == 'raise':
                    raise
        
        # Summary
        results['_errors'] = errors
        results['_summary'] = {
            'total': n,
            'success': n - len(errors),
            'failed': len(errors)
        }
        
        if verbose:
            print(f"Completed: {results['_summary']['success']}/{n} ({len(errors)} errors)")
        
        return results
    
    # =========================================================================
    # Phase 13.14.DF: Group-based Batch Processing
    # =========================================================================
    
    # Group-level keys that are not draw parameters — stripped before dispatch
    _GROUP_KEYS = frozenset({
        'name', 'defaults', 'ncols', 'layout', 'figsize',
        'suptitle', 'savefig', 'sharex', 'sharey', 'plots',
    })
    
    def _draw_batch_groups(
        self,
        groups: List[Dict[str, Any]],
        save_dir: Optional[str] = None,
        defaults: Optional[Dict[str, Any]] = None,
        on_error: str = 'raise',  # Phase 13.55.DF D-2: changed from 'skip' (BREAKING); silent-skip available via explicit on_error='skip'
        verbose: Union[bool, int] = True,
        save_format: str = 'png',
        dpi: int = 150,
        close_figures: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Draw batch from list-of-groups format.
        
        Each group produces one figure with subplots. Group-level defaults
        cascade to individual plots via option hierarchy:
        ``kwargs < batch defaults < group defaults < plot spec``
        
        Phase 13.14.DF v1.0.
        
        Parameters
        ----------
        groups : list of dict
            Each dict has 'name' (required), 'plots' (required),
            and optional 'defaults', 'ncols', 'layout', 'figsize',
            'suptitle', 'savefig', 'sharex', 'sharey'.
        save_dir : str, optional
            Directory for saving (used when 'savefig' not in group).
        defaults : dict, optional
            Batch-level defaults (below group defaults in hierarchy).
        on_error : str, default 'raise' (Phase 13.55.DF D-2 BREAKING; was 'skip' prior to v1.13)
            'skip' or 'raise'.
        verbose : bool or int, default True
            Verbosity level: False/0=silent, True/1=progress, 2=debug.
        save_format : str, default 'png'
            Format when using save_dir.
        dpi : int, default 150
            Save resolution.
        close_figures : bool, default True
            Close figures after saving.
        **kwargs
            Lowest-priority defaults passed to all draw methods.
        
        Returns
        -------
        dict
            ``{'group_name': {'fig': Figure, 'axes': list, 'stats': list, 'path': str}, ...}``
        """
        import os
        import math
        import matplotlib.pyplot as plt
        
        results = {}
        errors = {}
        total_groups = len(groups)
        
        for g_idx, group in enumerate(groups):
            name = group.get('name', f'group_{g_idx}')
            group_defaults = group.get('defaults', {})
            plots = group.get('plots', [])
            suptitle = group.get('suptitle', None)
            savefig = group.get('savefig', None)
            sharex = group.get('sharex', False)
            sharey = group.get('sharey', False)
            
            if verbose:
                print(f"[{g_idx+1}/{total_groups}] {name} ({len(plots)} plots)",
                      end="", flush=True)
            
            try:
                if not plots:
                    raise ValueError(f"Group '{name}' has no plots")
                
                # Count subplots (same=True doesn't consume a new subplot)
                n_subplots = sum(1 for p in plots if not p.get('same', False))
                if n_subplots == 0:
                    raise ValueError(f"Group '{name}': all plots have same=True")
                
                # Layout resolution: layout > ncols > auto (AD-29)
                if 'layout' in group:
                    nrows, ncols = group['layout']
                elif 'ncols' in group:
                    ncols = group['ncols']
                    nrows = math.ceil(n_subplots / ncols)
                else:
                    ncols = min(3, n_subplots)
                    nrows = math.ceil(n_subplots / ncols) if ncols > 0 else 1
                
                # Figure size: explicit > auto-scaled
                if 'figsize' in group:
                    figsize = group['figsize']
                else:
                    base = get_style_value("figure.figsize", (8, 6))
                    figsize = (base[0] * ncols / 1.5, base[1] * nrows / 1.5)
                
                # Create figure — squeeze=False ensures axes is always 2D array (P1-2)
                # constrained_layout handles suptitle + subplot title spacing automatically
                fig, axes = plt.subplots(
                    nrows, ncols, figsize=figsize,
                    squeeze=False, sharex=sharex, sharey=sharey,
                    constrained_layout=True
                )
                
                # Hide empty subplots (P1-3)
                for j in range(n_subplots, nrows * ncols):
                    axes.flat[j].set_visible(False)
                
                subplot_idx = -1
                group_stats = []
                
                for p_idx, plot_spec in enumerate(plots):
                    # Merge: kwargs < batch defaults < group defaults < plot spec
                    merged = {**kwargs, **(defaults or {}), **group_defaults, **plot_spec}
                    
                    expr = merged.pop('expr')
                    is_same = merged.pop('same', False)
                    
                    # Verbose>=2: show merged params per plot (debug mode)
                    if verbose and int(verbose) >= 2:
                        print(f"\n  plot[{p_idx}] expr='{expr}' merged:")
                        for k, v in sorted(merged.items()):
                            if k != 'ax':
                                print(f"    {k}: {v!r}")
                    
                    # Guard: same=True on first plot (P1-1)
                    if is_same and subplot_idx < 0:
                        raise ValueError(
                            f"same=True on first plot in group '{name}' "
                            "has no previous subplot"
                        )
                    
                    if not is_same:
                        subplot_idx += 1
                    merged['ax'] = axes.flat[subplot_idx]
                    
                    # Remove group-level keys that aren't draw parameters
                    for key in self._GROUP_KEYS:
                        merged.pop(key, None)
                    
                    # Dispatch
                    plot_type = merged.pop('type', None)
                    if plot_type is None:
                        plot_type = 'hist' if ':' not in expr else 'scatter'
                    
                    # Phase 13.55.DF (D-1, D-3, D-4): route through draw()
                    # — same rationale as the dict-form fix above. The
                    # _GROUP_KEYS strip at the top of this block already
                    # removed name/ncols/layout/figsize/etc. before
                    # merged reaches draw(). _suppress_layout=True is
                    # added below and flows through draw() to the typed
                    # method via **kwargs (verified by 7-reviewer panel
                    # source-read; Sonnet65_PHASE_13_55_DF_ProposalPanel
                    # Summary_20260610.md). Reference:
                    # PHASE_13_55_DF_DrawBatchAudit_Proposal_v1_2.md §3.
                    # Suppress per-subplot tight_layout — constrained_layout
                    # handles the full figure layout automatically.
                    merged['_suppress_layout'] = True
                    _, _, stats = self.draw(expr, type=plot_type, **merged)
                    group_stats.append(stats)
                
                # Suptitle — constrained_layout automatically reserves space
                if suptitle:
                    fig.suptitle(
                        suptitle,
                        fontsize=get_style_value("axes.titlesize", 14) + 2
                    )
                
                # No tight_layout() call — constrained_layout=True (set at
                # figure creation) handles all spacing including suptitle,
                # subplot titles, axis labels, and legends automatically.
                
                # Save
                save_path = None
                if savefig:
                    save_path = savefig
                elif save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, f"{name}.{save_format}")
                
                if save_path:
                    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
                    if verbose:
                        print(f" → {save_path}")
                elif verbose:
                    print()
                
                results[name] = {
                    'fig': fig,
                    'axes': list(axes.flat[:n_subplots]),
                    'stats': group_stats,
                    'path': save_path,
                }
                
                if close_figures and save_path:
                    plt.close(fig)
                    results[name]['fig'] = None
                
            except Exception as e:
                errors[name] = str(e)
                if verbose:
                    print(f" ✗ {e}")
                if on_error == 'raise':
                    raise
        
        results['_errors'] = errors
        results['_summary'] = {
            'total': total_groups,
            'success': total_groups - len(errors),
            'failed': len(errors)
        }
        if verbose:
            print(f"Completed: {results['_summary']['success']}/{total_groups} "
                  f"({len(errors)} errors)")
        
        return results
    
    def _load_specs_file(self, path: str) -> Dict[str, Dict[str, Any]]:
        """Load specs from YAML or JSON file."""
        import json
        
        if path.endswith('.json'):
            with open(path, 'r') as f:
                data = json.load(f)
        elif path.endswith(('.yaml', '.yml')):
            try:
                import yaml
                with open(path, 'r') as f:
                    data = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML required for YAML files: pip install pyyaml")
        else:
            raise ValueError(f"Unsupported file format: {path}. Use .json, .yaml, or .yml")
        
        # Handle 'plots' key if present (YAML style)
        if 'plots' in data:
            return data['plots']
        return data


# =============================================================================
# Phase 13.16.DF FIX1 (R6): Class-load validation of forwarded-name tuples.
# 
# Runs at module import. Verifies every entry in each _*_FORWARDED_NAMES tuple
# is a real parameter of the corresponding signature. If a future phase renames
# a parameter and forgets to update the tuple, the import fails loudly here
# instead of producing silent kwarg drops at user-trigger time.
# =============================================================================

def _validate_forwarded_names():
    """Validate at module-import that all _*_FORWARDED_NAMES and
    _*_COLUMN_REFERENCES entries match their target method signatures."""
    pairs = [
        (DFDraw._PROFILE_FORWARDED_NAMES, DFDraw.profile, 'profile'),
        (DFDraw._HIST_FORWARDED_NAMES,    DFDraw.hist,    'hist'),
        (DFDraw._SCATTER_FORWARDED_NAMES, DFDraw.scatter, 'scatter'),
        (DFDraw._DRAW_FORWARDED_NAMES,    DFDraw.draw,    'draw'),
        # Phase 13.32.DF Sub-fix 3: hist2d's new FORWARDED_NAMES tuple
        (DFDraw._HIST2D_FORWARDED_NAMES,  DFDraw.hist2d,  'hist2d'),
        # Phase 13.30.DF v1.0 — Class-2 column-reference tuples.
        # Same validation: every entry must be a real parameter of the target.
        # (Restored in Phase 13.31 after initial Phase 13.31 patch clobbered.)
        (DFDraw._PROFILE_COLUMN_REFERENCES, DFDraw.profile, 'profile (col-refs)'),
        (DFDraw._HIST_COLUMN_REFERENCES,    DFDraw.hist,    'hist (col-refs)'),
        (DFDraw._SCATTER_COLUMN_REFERENCES, DFDraw.scatter, 'scatter (col-refs)'),
        (DFDraw._DRAW_COLUMN_REFERENCES,    DFDraw.draw,    'draw (col-refs)'),
    ]
    errors = []
    for tup, method, name in pairs:
        try:
            sig_params = set(inspect.signature(method).parameters)
        except (TypeError, ValueError):
            continue  # introspection failed; skip silently
        missing = set(tup) - sig_params
        if missing:
            errors.append(
                f"_{name.upper().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')} "
                f"contains non-signature parameters: {sorted(missing)}"
            )
    if errors:
        raise RuntimeError(
            "Phase 13.16.DF FIX1 R6 / Phase 13.30.DF Class-2 validation failed "
            "at module import:\n"
            + "\n".join("  - " + e for e in errors)
            + "\n\nUpdate the relevant tuple in DFDraw."
        )


_validate_forwarded_names()
