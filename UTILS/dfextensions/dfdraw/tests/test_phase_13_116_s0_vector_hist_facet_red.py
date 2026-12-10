"""PHASE_13_116_DF S0 - histograms of several expressions: wrong labels, black
outlines, a false refusal, and the missing two-variable facet grid.

Plain-language background
-------------------------
A histogram of several expressions, ``draw('[a,b,c]', type='hist')``, draws
the three histograms on top of each other.  On the start code of this phase
(tag PHASE_13_114_DF_END = commit 656a4dac):

* its title drops one expression, its x label names only the last expression
  and its y label shows the expressions instead of "Count" (D116-01);
* step histograms (``histtype='step'``) are all black, and so are their legend
  entries, so the curves cannot be told apart (D116-04);
* ``normalize='ratio'`` with ``figsize=`` is refused with a message about
  ``same=``/``ax=``, which the call does not use, and leaves an empty Figure
  behind (D116-05);
* ``hist_norm='probability'`` without ``group_by`` is silently ignored
  (found in S0, proposed as D116-08);
* the facet headings of a vector profile on a two-variable grid show the
  intervals without the variable names (D116-02);
* the histograms of several expressions cannot be drawn in every cell of a
  two-variable facet grid: the call is refused (D116-03, the new capability
  of stage S2).

This module pins these defects before any product code changes.  The
proposal is ``PHASE_13_116_DF_VectorHistogramFacetAndLabels_Proposal_v0_1``
(approved with comments by the consolidated review of 2026-11-25).

* ``test_RED_*``: fail on the start code; marked ``xfail(strict=True)``
  with the stage that removes the marker (S1: labels, colours, ratio
  message; S2: the new facet grid).  S1 (2026-11-25) removed the 14 S1
  markers and S2 (2026-12-07) the 3 S2 markers; the names are kept so the S0
  evidence log can be matched.  The oracles do not depend on the open
  Architect decisions: they test only what any decision must satisfy (no
  expression dropped from a title, no single expression posing as the common
  x quantity, the same y label as a single histogram, distinct colours, the
  variable names somewhere in the headings, the exact bin counts).
* ``test_CTL_*``: behaviour that must not change; passes now and after.
* ``test_S1_*``: added with S1 for the rules of the Architect decisions of
  2026-11-25 (addendum v0.2): the caller's labels win, an AliasDataFrame
  axis title shared by every expression is the X title, the selection
  appears once, explicit ``facet_labels='outer'`` keeps value-only headings,
  ``hist_norm=`` without ``group_by`` normalizes the curve as one group, and
  ``figsize=`` reaches every histogram ``normalize=`` route.

Shorthand: D116-n = requirement n of the proposal; S1/S2 = its stages.

Seat: Fable5.1_5:draw-coder (PHASE_13_116 coder), 2026-11-25.
"""
import copy
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from dfextensions.dfdraw.drawer import DFDraw
from dfextensions.dfdraw.style import set_style


def RED(item, stage):
    return pytest.mark.xfail(strict=True, reason=f'PHASE_13_116 {item}: RED until {stage}')


@pytest.fixture(autouse=True)
def _clean():
    """Start from the dfdraw default style; restore style and rcParams after."""
    import dfextensions.dfdraw.style as style_module
    saved = copy.deepcopy(style_module._current_style)
    plt.close('all')
    with matplotlib.rc_context():
        set_style(None)
        yield
        plt.close('all')
    style_module._current_style = saved


# --------------------------------------------------------------------------
# data: three estimators of one ratio (the dEdxAI QA shape), two facet
# variables, a selection column, a few non-finite values
# --------------------------------------------------------------------------
B = ['rC', 'rA0', 'rA1']
VEC = '[' + ','.join(B) + ']'
EDGES = np.linspace(0.6, 1.4, 11)       # 10 bins on (0.6, 1.4)


def _make_frame(n=12000, seed=7):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'rC': 1.0 + 0.10 * rng.normal(size=n),
        'rA0': 1.0 + 0.12 * rng.normal(size=n),
        'rA1': 1.02 + 0.11 * rng.normal(size=n),
        'mdedx': rng.uniform(0.0, 1.0, n),
        'occ': rng.uniform(0.0, 4.0, n),
        'eta': rng.uniform(-1.0, 1.0, n),
        'keep': rng.uniform(size=n) > 0.1,
    })
    # integer cell indices of a 3 x 4 grid: the expected cell membership is
    # exact and needs no interval convention
    df['irow'] = np.minimum((df['mdedx'] * 3).astype(int), 2)
    df['icol'] = np.minimum(df['occ'].astype(int), 3)
    df['wgt'] = 0.5 + df['mdedx']        # S2: a weight column, no random draw
    df.loc[rng.choice(n, 40, replace=False), 'rA0'] = np.nan
    df.loc[rng.choice(n, 20, replace=False), 'rA1'] = np.inf
    return df


_FRAME = None


def _frame():
    global _FRAME
    if _FRAME is None:
        _FRAME = _make_frame()
    return _FRAME


def _draw(expr, **kw):
    """Draw; return (new Figures, return value, warnings)."""
    before = set(plt.get_fignums())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = DFDraw(_frame()).draw(expr, **kw)
    figs = [plt.figure(k) for k in plt.get_fignums() if k not in before]
    return figs, result, [str(w.message) for w in caught]


def _panels(fig):
    return [ax for ax in fig.axes
            if ax.get_visible() and ax.has_data() and ax.get_label() != '<colorbar>']


def _scalar_labels(**kw):
    """(x label, y label) of a single histogram with the same options."""
    figs, _, _ = _draw('rC', type='hist', bins=10, **kw)
    ax = _panels(figs[0])[0]
    return ax.get_xlabel(), ax.get_ylabel()


def _hex(c):
    return mcolors.to_hex(c, keep_alpha=False)


def _legend_handles(fig, ax):
    legend = fig.legends[0] if fig.legends else ax.get_legend()
    return legend.legend_handles if hasattr(legend, 'legend_handles') else legend.legendHandles


# --------------------------------------------------------------------------
# D116-01: labels of a histogram of several expressions
# --------------------------------------------------------------------------
@pytest.mark.parametrize('histtype', ['step', 'bar'])
def test_RED_D01_unfaceted_title_does_not_drop_an_expression(histtype):
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype=histtype,
                       auto_title=True)
    title = _panels(figs[0])[0].get_title()
    named = [b for b in B if b in title.replace('\n', ' ')]
    assert named in ([], B), (title, named)


def test_RED_D01_unfaceted_x_label_is_not_one_expression():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step')
    assert _panels(figs[0])[0].get_xlabel() not in B


@pytest.mark.parametrize('norm', [None, 'probability', 'density'])
def test_RED_D01_unfaceted_y_label_is_the_single_histogram_label(norm):
    kw = {} if norm is None else {'norm': norm}
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step', **kw)
    _, expected = _scalar_labels(**kw)
    assert _panels(figs[0])[0].get_ylabel() == expected


def test_RED_D01_one_facet_labels_are_truthful():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       facet_by='occ', facet_by_bins=4, auto_title=True)
    fig = figs[0]
    suptitle = fig._suptitle.get_text() if fig._suptitle is not None else ''
    assert not suptitle.rstrip().endswith('vs'), suptitle
    x_title = fig._supxlabel.get_text() if fig._supxlabel is not None else ''
    y_title = fig._supylabel.get_text() if fig._supylabel is not None else ''
    assert x_title not in B, x_title
    assert y_title == _scalar_labels()[1], y_title


def test_CTL_D01_legend_names_every_expression_in_order():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step')
    ax = _panels(figs[0])[0]
    legend = figs[0].legends[0] if figs[0].legends else ax.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == B


def test_CTL_D01_single_histogram_labels_unchanged():
    assert _scalar_labels() == ('rC', 'Count')
    assert _scalar_labels(norm='probability') == ('rC', 'Probability')
    assert _scalar_labels(norm='density') == ('rC', 'Density')


# --------------------------------------------------------------------------
# D116-04: one colour per expression for step outlines, error bars, legend
# --------------------------------------------------------------------------
STEP_ROUTES = {
    'unfaceted': {},
    'unfaceted-errors': {'hist_errors': True},
    'one-facet': {'facet_by': 'occ', 'facet_by_bins': 2},
}


def _step_colours(ax):
    return [_hex(p.get_edgecolor()) for p in ax.patches]


@pytest.mark.parametrize('route', list(STEP_ROUTES))
def test_RED_D04_step_outlines_have_one_distinct_colour_per_expression(route):
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       **STEP_ROUTES[route])
    for ax in _panels(figs[0]):
        colours = _step_colours(ax)
        assert len(colours) == 3 and len(set(colours)) == 3, colours


def test_RED_D04_legend_and_error_bars_match_the_outlines():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       hist_errors=True)
    ax = _panels(figs[0])[0]
    outlines = _step_colours(ax)
    handles = [_hex(h.get_color() if hasattr(h, 'get_xdata') else h.get_edgecolor())
               for h in _legend_handles(figs[0], ax)]
    bars = [_hex(c.get_color()[0]) for c in ax.collections]
    assert handles == outlines, (handles, outlines)
    assert bars == outlines, (bars, outlines)


def test_CTL_D04_explicit_edgecolor_is_kept():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       edgecolor='red')
    assert set(_step_colours(_panels(figs[0])[0])) == {_hex('red')}


def test_CTL_D04_bar_fill_colours_distinct():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='bar')
    ax = _panels(figs[0])[0]
    fills = [_hex(c.patches[0].get_facecolor()) for c in ax.containers]
    assert len(set(fills)) == 3, fills


# --------------------------------------------------------------------------
# D116-05: normalize='ratio' with figsize=
# --------------------------------------------------------------------------
def test_RED_D05_ratio_accepts_figsize_and_leaves_no_empty_figure():
    figs, _, _ = _draw('[rC,rA0]', type='hist', bins=10, range=(0.6, 1.4),
                       normalize='ratio', vector_compose='outer', figsize=(8, 6))
    assert len(figs) == 1
    assert tuple(np.round(figs[0].get_size_inches(), 6)) == (8.0, 6.0)
    assert len(_panels(figs[0])) == 2


def test_CTL_D05_ratio_without_figsize_draws_two_panels():
    figs, _, _ = _draw('[rC,rA0]', type='hist', bins=10, range=(0.6, 1.4),
                       normalize='ratio', vector_compose='outer')
    assert len(figs) == 1 and len(_panels(figs[0])) == 2


def test_CTL_D05_ratio_with_ax_still_refused():
    _, ax = plt.subplots()
    with pytest.raises(NotImplementedError):
        DFDraw(_frame()).draw('[rC,rA0]', type='hist', bins=10, range=(0.6, 1.4),
                              normalize='ratio', vector_compose='outer', ax=ax)


# --------------------------------------------------------------------------
# D116-08 (found in S0): hist_norm= without group_by is silently ignored
# --------------------------------------------------------------------------
TINY = pd.DataFrame({'x': [0.25, 0.75, 5.0, -3.0]})


def _tiny_heights(**kw):
    plt.close('all')
    DFDraw(TINY).draw('x', type='hist', bins=2, range=(0, 1), histtype='bar', **kw)
    return [p.get_height() for p in plt.gcf().axes[0].patches]


def test_RED_D08_hist_norm_without_group_by_is_not_silently_ignored():
    """Either it normalizes (like norm='probability') or it refuses/warns."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            heights = _tiny_heights(hist_norm='probability')
        except (ValueError, NotImplementedError):
            return
    told = [w for w in caught if 'hist_norm' in str(w.message)]
    assert told or heights == [0.25, 0.25], heights


def test_CTL_D08_probability_divides_by_every_selected_finite_row():
    """The existing convention (AD116-D: kept): two of four values are in the
    range (0, 1), each bar is 1/4, the visible sum is 0.5."""
    assert _tiny_heights(norm='probability') == [0.25, 0.25]


def test_CTL_D08_density_has_unit_area_inside_the_range():
    assert _tiny_heights(norm='density') == [1.0, 1.0]


# --------------------------------------------------------------------------
# D116-02: facet variable names in the headings of a two-variable grid
# --------------------------------------------------------------------------
def _heading_texts(fig):
    skip = {id(getattr(fig, a, None)) for a in ('_suptitle', '_supxlabel', '_supylabel')}
    texts = [t.get_text() for t in fig.texts if id(t) not in skip and t.get_text()]
    texts += [ax.get_title() for ax in _panels(fig) if ax.get_title()]
    return texts


def test_RED_D02_vector_profile_grid_names_both_facet_variables():
    figs, _, _ = _draw('[rC,rA0]:mdedx', type='profile', bins=5, facet_by=['occ', 'eta'],
                       facet_by_bins=[2, 2])
    joined = ' | '.join(_heading_texts(figs[0]))
    assert 'occ' in joined and 'eta' in joined, joined


def test_CTL_D02_scalar_profile_grid_names_both_facet_variables():
    figs, _, _ = _draw('rC:mdedx', type='profile', bins=5, facet_by=['occ', 'eta'],
                       facet_by_bins=[2, 2])
    joined = ' | '.join(_heading_texts(figs[0]))
    assert 'occ' in joined and 'eta' in joined, joined


# --------------------------------------------------------------------------
# D116-03 (stage S2): several histograms in every cell of a 2-variable grid
# --------------------------------------------------------------------------
def _expected_cell_counts():
    """The 12 x 3 = 36 count arrays, from the data alone (NumPy only):
    selection ``keep``, cell (irow, icol), finite values, the 10 bins."""
    df = _frame()
    out = []
    for i in range(3):
        for j in range(4):
            in_cell = (df['keep'] & (df['irow'] == i) & (df['icol'] == j)).to_numpy()
            cell = []
            for b in B:
                v = df[b].to_numpy()[in_cell]
                v = v[np.isfinite(v)]
                cell.append(np.histogram(v, bins=EDGES)[0].astype(float))
            out.append(cell)
    return out


TARGET = dict(type='hist', selection='keep', facet_by=['irow', 'icol'],
              bins=10, range=(0.6, 1.4), histtype='bar', legend='shared')


def test_RED_D03_vector_histogram_in_every_cell_of_a_two_variable_grid():
    figs, _, _ = _draw(VEC, **TARGET)
    panels = _panels(figs[0])
    assert len(panels) == 12
    drawn = [[np.array([p.get_height() for p in c.patches]) for c in ax.containers]
             for ax in panels]
    expected = _expected_cell_counts()
    # every drawn cell equals exactly one expected cell, branch by branch
    unmatched = list(range(12))
    for cell in drawn:
        assert len(cell) == 3
        hit = [k for k in unmatched
               if all(np.array_equal(cell[b], expected[k][b]) for b in range(3))]
        assert len(hit) == 1, 'a drawn cell matches no expected cell'
        unmatched.remove(hit[0])
    assert unmatched == []


def test_RED_D03_one_colour_per_expression_in_every_cell():
    figs, _, _ = _draw(VEC, **TARGET)
    per_cell = [[_hex(c.patches[0].get_facecolor()) for c in ax.containers]
                for ax in _panels(figs[0])]
    assert len(set(map(tuple, per_cell))) == 1 and len(set(per_cell[0])) == 3, per_cell


def test_RED_D03_the_proposal_example_draws():
    figs, _, _ = _draw(VEC, type='hist', selection='keep', facet_by=['mdedx', 'occ'],
                       facet_by_bins=[3, 4], bins=40, range=(0.6, 1.4), histtype='step',
                       hist_errors=True, norm='probability', legend='shared',
                       auto_title=True)
    assert len(_panels(figs[0])) == 12


def test_CTL_D03_facet_by_vector_is_one_panel_per_expression():
    """PHASE_13_91: facet_by='vector' is a different operation and stays."""
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='bar',
                       facet_by='vector')
    panels = _panels(figs[0])
    assert [ax.get_title() for ax in panels] == [f'vector={b}' for b in B]
    for ax, b in zip(panels, B):
        v = _frame()[b].to_numpy()
        expected = np.histogram(v[np.isfinite(v)], bins=EDGES)[0].astype(float)
        np.testing.assert_array_equal([p.get_height() for p in ax.containers[0].patches],
                                      expected)


def test_CTL_D03_one_ordinary_facet_keeps_three_branches_per_panel():
    """PHASE_13_103: one ordinary facet column overlays the branches."""
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='bar',
                       facet_by='icol')
    panels = _panels(figs[0])
    assert len(panels) == 4 and all(len(ax.containers) == 3 for ax in panels)


def test_CTL_D03_scatter_vector_grid_still_refused_before_any_figure():
    before = len(plt.get_fignums())
    with pytest.raises(NotImplementedError):
        DFDraw(_frame()).draw('[rC,rA0]', type='scatter', facet_by=['mdedx', 'occ'])
    assert len(plt.get_fignums()) == before


# --------------------------------------------------------------------------
# S1 (2026-11-25): rules of the Architect decisions (addendum v0.2, 1-6)
# --------------------------------------------------------------------------
class _SharedAxisTitle:
    """Stands for AliasDataFrame: one axis title for all three estimators."""
    def get_axis_title(self, name):
        return 'dE/dx / expected' if name in B else None


class _MixedAxisTitles:
    def get_axis_title(self, name):
        return {'rC': 'combined', 'rA0': 'A0'}.get(name)


def test_S1_D01_caller_labels_and_title_win():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       xlabel='my x', ylabel='my y', title='my title')
    ax = _panels(figs[0])[0]
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ('my x', 'my y', 'my title')


def test_S1_D01_shared_axis_title_is_the_x_title():
    drawer = DFDraw(_frame())
    drawer._data_source = _SharedAxisTitle()
    drawer.draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step')
    ax = _panels(plt.gcf())[0]
    assert ax.get_xlabel() == 'dE/dx / expected' and ax.get_ylabel() == 'Count'


def test_S1_D01_different_axis_titles_give_the_expression_list():
    drawer = DFDraw(_frame())
    drawer._data_source = _MixedAxisTitles()
    drawer.draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step')
    assert _panels(plt.gcf())[0].get_xlabel() == '[rC, rA0, rA1]'


def test_S1_D01_title_names_every_expression_and_the_selection_once():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       selection='keep')
    ax = _panels(figs[0])[0]
    assert ax.get_title() == '[rC,rA0,rA1]'
    subtitles = [t.get_text() for t in ax.texts if getattr(t, '_is_auto_subtitle', False)]
    assert subtitles == ['keep'], subtitles


def test_S1_D01_one_facet_figure_title_is_the_expression_list():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       facet_by='occ', facet_by_bins=2, auto_title=True, selection='keep')
    fig = figs[0]
    assert fig._suptitle.get_text() == '[rC,rA0,rA1]\nkeep'
    assert fig._supxlabel.get_text() == '[rC, rA0, rA1]'
    assert fig._supylabel.get_text() == 'Count'


def test_CTL_S1_D01_vector_profile_labels_unchanged():
    figs, _, _ = _draw('[rC,rA0,rA1]:mdedx', type='profile', bins=5)
    ax = _panels(figs[0])[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('mdedx', '[rC, rA0, rA1]')


@pytest.mark.parametrize('kw', [{'facet_labels': 'outer'}], ids=['explicit-outer'])
def test_S1_D02_explicit_outer_headings_keep_the_value_only(kw):
    figs, _, _ = _draw('[rC,rA0]:mdedx', type='profile', bins=5, facet_by=['occ', 'eta'],
                       facet_by_bins=[2, 2], **kw)
    joined = ' | '.join(_heading_texts(figs[0]))
    assert 'occ=' not in joined and 'eta=' not in joined, joined


def test_S1_D02_named_headings_keep_the_exact_intervals():
    figs, _, stats = _draw('[rC,rA0]:mdedx', type='profile', bins=5, facet_by=['occ', 'eta'],
                           facet_by_bins=[2, 2])
    headings = _heading_texts(figs[0])
    assert sum(h.startswith('occ=') for h in headings) == 2
    assert sum(h.startswith('eta=') for h in headings) == 2


def test_S1_D04_grouped_step_histogram_unchanged():
    figs, _, _ = _draw('rC', type='hist', bins=10, range=(0.6, 1.4), histtype='step',
                       group_by='irow')
    colours = _step_colours(_panels(figs[0])[0])
    assert len(colours) == 3 and len(set(colours)) == 3, colours


def test_S1_D04_single_step_histogram_takes_the_curve_colour():
    """Typed hist(): color= is the curve colour.  (draw(color=) is a colour
    mapping slot and does not reach a histogram - a separate known gap.)"""
    DFDraw(_frame()).hist('rC', bins=10, range=(0.6, 1.4), histtype='step', color='green')
    assert _step_colours(_panels(plt.gcf())[0]) == [_hex('green')]


@pytest.mark.parametrize('route', ['vector', 'selection-vector'])
def test_S1_D05_figsize_reaches_every_histogram_normalize_route(route):
    if route == 'vector':
        figs, _, _ = _draw('[rC,rA0]', type='hist', bins=10, range=(0.6, 1.4),
                           normalize='ratio', vector_compose='outer', figsize=(9, 5))
    else:
        figs, _, _ = _draw('rC', type='hist', bins=10, range=(0.6, 1.4), normalize='ratio',
                           vector_compose='outer', selection_vector=['keep', '~keep'],
                           figsize=(9, 5))
    assert len(figs) == 1 and tuple(figs[0].get_size_inches()) == (9.0, 5.0)


def test_CTL_S1_D05_profile_normalize_with_figsize_unchanged():
    figs, _, _ = _draw('[rC,rA0]:mdedx', type='profile', bins=5, normalize='ratio',
                       vector_compose='outer', figsize=(9, 5))
    assert len(figs) == 1 and tuple(figs[0].get_size_inches()) == (9.0, 5.0)


def test_S1_D08_hist_norm_without_group_by_is_the_one_group_formula():
    """The curve is its one group: probability = 1/n of all its rows (as
    norm='probability'); density = 1/(n x bin width) (the per-group formula,
    not norm='density', which has unit area inside the range)."""
    assert _tiny_heights(hist_norm='probability') == [0.25, 0.25]
    assert _tiny_heights(hist_norm='density') == [0.5, 0.5]
    plt.close('all')
    DFDraw(TINY).draw('x', type='hist', bins=2, range=(0, 1), hist_norm='probability')
    assert plt.gcf().axes[0].get_ylabel() == 'Probability'


def test_S1_D08_hist_norm_per_branch_of_a_vector():
    figs, _, _ = _draw(VEC, type='hist', bins=10, range=(0.6, 1.4), histtype='bar',
                       hist_norm='probability')
    ax = _panels(figs[0])[0]
    df = _frame()
    for container, b in zip(ax.containers, B):
        v = df[b].to_numpy()
        v = v[np.isfinite(v)]
        expected = np.histogram(v, bins=EDGES)[0] / len(v)
        np.testing.assert_allclose([p.get_height() for p in container.patches], expected,
                                   rtol=1e-12)


@pytest.mark.parametrize('kw,error', [
    ({'hist_norm': 'probability', 'norm': 'density'}, ValueError),
    ({'hist_norm': 'probability', 'weights': 'mdedx'}, NotImplementedError),
    ({'hist_norm': 'area'}, ValueError),
], ids=['with-norm', 'with-weights', 'unknown'])
def test_S1_D08_unclear_hist_norm_requests_are_refused(kw, error):
    with pytest.raises(error):
        DFDraw(_frame()).draw('rC', type='hist', bins=10, **kw)


def test_CTL_S1_D08_grouped_hist_norm_unchanged():
    plt.close('all')
    DFDraw(TINY.assign(g='a')).draw('x', type='hist', bins=2, range=(0, 1), histtype='bar',
                                    hist_norm='probability', group_by='g')
    assert [p.get_height() for p in plt.gcf().axes[0].patches] == [0.25, 0.25]


# Architect option (a), 2026-11-25: the same title rule for vector profiles
def test_S1_D01_profile_title_names_every_expression():
    figs, _, _ = _draw('[rC,rA0,rA1]:mdedx', type='profile', bins=5, selection='keep')
    ax = _panels(figs[0])[0]
    assert ax.get_title() == '[rC,rA0,rA1] vs mdedx'
    subtitles = [t.get_text() for t in ax.texts if getattr(t, '_is_auto_subtitle', False)]
    assert subtitles == ['keep'], subtitles


def test_S1_D01_profile_caller_title_stands_alone():
    figs, _, _ = _draw('[rC,rA0]:mdedx', type='profile', bins=5, title='my title')
    assert _panels(figs[0])[0].get_title() == 'my title'


def test_S1_D01_profile_paired_x_title_lists_both_axes():
    figs, _, _ = _draw('[rC,rA0]:[mdedx,eta]', type='profile', bins=5)
    assert _panels(figs[0])[0].get_title() == '[rC,rA0] vs [mdedx,eta]'


def test_CTL_S1_D01_no_title_without_auto_title():
    figs, _, _ = _draw('[rC,rA0]:mdedx', type='profile', bins=5, auto_title=False)
    assert _panels(figs[0])[0].get_title() == ''


# S1 v0.2 (2026-11-25, found in the ADF gallery pages 16, 29 and 35): branches
# that differ by selection_vector/weights_vector keep their per-branch
# selection subtitles, the only text that tells them apart (KD-12).
@pytest.mark.parametrize('kind', ['hist', 'profile'])
def test_CTL_S1_selection_vector_keeps_its_branch_subtitles(kind):
    expr = 'rC' if kind == 'hist' else 'rC:mdedx'
    figs, _, _ = _draw(expr, type=kind, bins=5, vector_compose='outer', selection='keep',
                       selection_vector=['irow==0', 'irow>0'])
    ax = _panels(figs[0])[0]
    subtitles = [t.get_text() for t in ax.texts if getattr(t, '_is_auto_subtitle', False)]
    assert len(subtitles) == 1 and '; ' in subtitles[0] and 'irow' in subtitles[0], subtitles



# --------------------------------------------------------------------------
# S2 (2026-12-07): several histograms in every cell of a grid of two facet
# columns (D116-03, Architect decisions 7 and 8 of the v0.2 addendum)
# --------------------------------------------------------------------------
GRID = dict(type='hist', selection='keep', facet_by=['irow', 'icol'], histtype='bar')


def _cell_masks():
    """(row, column) -> rows of that cell after the selection, from the data."""
    df = _frame()
    return {(i, j): (df['keep'] & (df['irow'] == i) & (df['icol'] == j)).to_numpy()
            for i in range(3) for j in range(4)}


def _grid_panels(fig):
    """The 12 panels in row-major order, keyed by (row, column)."""
    axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>' and ax.get_visible()]
    return {(k // 4, k % 4): ax for k, ax in enumerate(axes[:12])}


def _bar_edges(container):
    left = np.array([p.get_x() for p in container.patches])
    return np.append(left, left[-1] + container.patches[-1].get_width())


def test_S2_D03_one_set_of_bin_edges_for_the_whole_figure():
    """bins=10 and no range: one range for all expressions in all cells,
    from all their selected finite values (decision 8)."""
    figs, _, _ = _draw(VEC, bins=10, **GRID)
    edges = [_bar_edges(c) for ax in _grid_panels(figs[0]).values() for c in ax.containers]
    assert len(edges) == 36
    for e in edges[1:]:
        np.testing.assert_allclose(e, edges[0], rtol=0, atol=1e-12)
    df = _frame()
    pooled = np.concatenate([df.loc[df['keep'], b].to_numpy() for b in B])
    pooled = pooled[np.isfinite(pooled)]
    expected = DFDraw(df)._resolve_profile_normalize_shared_range(
        df[df['keep']], B, None)
    assert edges[0][0] == pytest.approx(expected[0]) and edges[0][-1] == pytest.approx(expected[1])
    assert expected[0] <= pooled.max() and expected[1] >= pooled.min()


def test_S2_D03_probability_per_cell_and_expression():
    """norm='probability' (decision 7): count / all selected finite rows of
    that cell and expression, including the rows outside range=."""
    figs, _, _ = _draw(VEC, bins=10, range=(0.9, 1.1), norm='probability', **GRID)
    df = _frame()
    edges = np.linspace(0.9, 1.1, 11)
    for key, ax in _grid_panels(figs[0]).items():
        mask = _cell_masks()[key]
        for container, b in zip(ax.containers, B):
            v = df[b].to_numpy()[mask]
            v = v[np.isfinite(v)]
            expected = np.histogram(v, bins=edges)[0] / len(v)
            np.testing.assert_allclose([p.get_height() for p in container.patches],
                                       expected, rtol=1e-12, atol=0)


def test_S2_D03_error_bars_are_the_existing_poisson_errors():
    figs, _, _ = _draw(VEC, bins=10, range=(0.6, 1.4), hist_errors=True, **GRID)
    df = _frame()
    ax = _grid_panels(figs[0])[(1, 2)]
    bars = [c for c in ax.containers if type(c).__name__ == 'ErrorbarContainer']
    assert len(bars) == 3
    for bar, b in zip(bars, B):
        v = df[b].to_numpy()[_cell_masks()[(1, 2)]]
        counts = np.histogram(v[np.isfinite(v)], bins=EDGES)[0]
        segments = bar.lines[2][0].get_segments()
        half = np.array([abs(seg[1][1] - seg[0][1]) / 2 for seg in segments])
        np.testing.assert_allclose(half, np.sqrt(counts[counts > 0]), rtol=1e-12)


def test_S2_D03_weights_are_the_weighted_counts():
    figs, _, _ = _draw(VEC, bins=10, range=(0.6, 1.4), weights='wgt', **GRID)
    df = _frame()
    for key, ax in _grid_panels(figs[0]).items():
        mask = _cell_masks()[key]
        for container, b in zip(ax.containers, B):
            v = df[b].to_numpy()[mask]
            w = df['wgt'].to_numpy()[mask]
            ok = np.isfinite(v)
            expected = np.histogram(v[ok], bins=EDGES, weights=w[ok])[0]
            np.testing.assert_allclose([p.get_height() for p in container.patches],
                                       expected, rtol=1e-12)


def test_S2_D03_returned_statistics_per_expression_and_exact_cell():
    _, result, _ = _draw(VEC, bins=10, range=(0.6, 1.4), **GRID)
    stats = result[2]
    assert [s['expression'] for s in stats] == B
    assert [s['expression_index'] for s in stats] == [0, 1, 2]
    df = _frame()
    for s in stats:
        assert s['facet_by'] == ['irow', 'icol'] and s['facet_mode'] == 'grid'
        assert set(s['per_group']) == set(_cell_masks())
        for key, mask in _cell_masks().items():
            v = df[s['expression']].to_numpy()[mask]
            assert s['per_group'][key]['n'] == int(np.isfinite(v).sum())


def test_S2_D03_figure_texts_and_one_legend():
    figs, _, _ = _draw(VEC, bins=10, range=(0.6, 1.4), auto_title=True, **GRID)
    fig = figs[0]
    title = fig._suptitle.get_text()
    assert title.startswith('[rC,rA0,rA1]') and ' vs ' not in title.split('\n')[0], title
    assert fig._supxlabel.get_text() == '[rC, rA0, rA1]'
    assert fig._supylabel.get_text() == 'Count'
    assert [[t.get_text() for t in lg.get_texts()] for lg in fig.legends] == [B]
    assert all(ax.get_legend() is None for ax in fig.axes)


@pytest.mark.parametrize('mode,figure_legends,cell_legends',
                         [('all', 0, 12), ('first', 0, 1), (False, 0, 0)],
                         ids=['all', 'first', 'none'])
def test_S2_D03_legend_modes(mode, figure_legends, cell_legends):
    figs, _, _ = _draw(VEC, bins=10, range=(0.6, 1.4), legend=mode, **GRID)
    assert len(figs[0].legends) == figure_legends
    assert sum(ax.get_legend() is not None for ax in figs[0].axes) == cell_legends


def test_S2_D03_empty_cell_and_missing_branch():
    df = pd.DataFrame({'a': [1.0, 1.1, 0.9, 1.2], 'b': [np.nan, np.nan, 1.0, 1.1],
                       'r': [0, 0, 1, 1], 'c': [0, 0, 0, 1]})
    plt.close('all')
    fig, _, stats = DFDraw(df).draw('[a,b]', type='hist', bins=4, range=(0.8, 1.3),
                                    histtype='bar', facet_by=['r', 'c'])
    assert stats[0]['per_group'][(0, 1)] == {'n': 0, 'empty': True}
    assert stats[1]['per_group'][(0, 0)]['n'] == 0
    assert stats[0]['per_group'][(0, 0)]['n'] == 2


REFUSED = {
    'selection_vector': dict(selection_vector=['irow==0', 'irow>0']),
    'weights_vector': dict(weights_vector=['wgt', '1+0*wgt']),
    'group_by': dict(group_by='irow'),
    'normalize': dict(normalize='ratio'),
    'cumulative': dict(cumulative=True),
    'stacked': dict(stacked=True),
    'fit': dict(fit='gaus'),
    'facet-quantiles': dict(facet_by=['irow', 'quantiles']),
    'three-columns': dict(facet_by=['irow', 'icol', 'keep']),
    'same': dict(same=True),
}


@pytest.mark.parametrize('case', list(REFUSED))
def test_S2_D03_unsupported_options_refused_before_any_figure(case):
    kw = dict(GRID, bins=10, range=(0.6, 1.4))
    kw.update(REFUSED[case])
    before = len(plt.get_fignums())
    with pytest.raises((NotImplementedError, ValueError)):
        DFDraw(_frame()).draw(VEC, **kw)
    assert len(plt.get_fignums()) == before


def test_S2_D03_quantile_markers_per_curve_in_every_cell():
    """quantiles= (PHASE_13_107 markers) is kept: one marker per curve, at
    that cell's and expression's median, in the expression's colour."""
    figs, result, _ = _draw(VEC, bins=10, range=(0.6, 1.4), quantiles=[0.5], **GRID)
    df = _frame()
    colours = [c.patches[0].get_facecolor() for c in
               _grid_panels(figs[0])[(0, 0)].containers]
    for key, ax in _grid_panels(figs[0]).items():
        mask = _cell_masks()[key]
        assert len(ax.lines) == 3
        for line, b, colour in zip(ax.lines, B, colours):
            v = df[b].to_numpy()[mask]
            assert line.get_xdata()[0] == pytest.approx(np.median(v[np.isfinite(v)]), abs=1e-12)
            assert line.get_color()[:3] == pytest.approx(colour[:3])
    assert 'hist_quantiles' in result[2][0]['per_group'][(0, 0)]


def test_S2_D03_ax_refused():
    _, ax = plt.subplots()
    with pytest.raises(NotImplementedError):
        DFDraw(_frame()).draw(VEC, ax=ax, bins=10, **GRID)


def test_S2_legend_handles_are_one_shape_with_error_bars():
    """S1 open point 1: with hist_errors=True the first expression's legend
    entry was an error-bar line, the others patches.  Now all are patches."""
    import matplotlib.patches as mpatches
    plt.close('all')
    fig, ax, _ = DFDraw(_frame()).draw(VEC, type='hist', selection='keep', bins=10,
                                       range=(0.6, 1.4), histtype='step', hist_errors=True)
    legend = plt.gcf().axes[0].get_legend()
    handles = legend.legend_handles if hasattr(legend, 'legend_handles') else legend.legendHandles
    assert [t.get_text() for t in legend.get_texts()] == B
    assert all(isinstance(h, mpatches.Patch) for h in handles), [type(h).__name__ for h in handles]


def test_S2_D01_histogram_x_title_lists_expressions_with_a_common_prefix():
    """Decision 3: the X title is the expression list.  The P1-8
    '<prefix>*' form gave 'log(*' for log(...) expressions."""
    plt.close('all')
    DFDraw(_frame()).draw('[log(rC),log(rA0)]', type='hist', selection='keep', bins=10,
                          range=(-0.4, 0.4), histtype='step')
    assert plt.gcf().axes[0].get_xlabel() == '[log(rC), log(rA0)]'


def test_CTL_S2_D01_profile_y_title_keeps_the_prefix_rule():
    plt.close('all')
    DFDraw(_frame()).draw('[log(rC),log(rA0)]:mdedx', type='profile', selection='keep', bins=5)
    assert plt.gcf().axes[0].get_ylabel() == 'log(r*'
