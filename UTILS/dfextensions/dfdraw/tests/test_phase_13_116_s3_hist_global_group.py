"""PHASE_13_116_DF S3 - one set of group intervals for a faceted histogram.

Plain-language background
-------------------------
A grouped, faceted histogram such as

    draw('x', type='hist', group_by='abs(qpt)', group_by_bins=5,
         facet_by='sector', facet_by_bins=12)

computed the five group intervals separately in every sector, so one colour
meant different intervals in different panels.  ``legend='shared'`` was
refused for that reason, and the natural correction,
``group_by_scope='global'``, was refused for histograms ("only supported on
grouped faceted profiles").  Bug report:
``BUG_DFDRAW_20261210_FacetedHistogram_GlobalGroupBinning_GPT38_v0_1``
(requirements GHB-01..GHB-06).  The Architect placed the fix in
PHASE_13_116 as stage S3 (2026-12-10).

The rule implemented (the profile rule of PHASE_13_95/13_112, now also for
histograms):

* ``group_by_scope='global'``, or ``legend='shared'`` with the group bins
  given as a count, computes the intervals once for the Figure, from the
  selected rows with a finite group value.  The histogram ``range=`` plays
  no part.
* Every cell then uses exactly those intervals: the same edges, labels and
  colour per interval, also in a cell where an interval is empty.
* Without a shared legend and with the default scope, every cell keeps its
  own intervals, as before.

Oracles are computed here with pandas and numpy from the raw rows, never by
another dfdraw call.  The tests named ``test_RED_*`` fail on the S1+S2 commit
(283fbfa2); ``test_CTL_*`` pass before and after.
"""
import copy

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from dfextensions.dfdraw.drawer import DFDraw
from dfextensions.dfdraw.style import set_style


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
# data: x drawn in 4 sectors; the group variable aq has a smaller range in
# sector bin 0, so per-sector intervals differ from global ones and sector 0
# lacks the upper intervals.  The selection removes the largest aq values, so
# an oracle that ignored the selection would get other edges.
# --------------------------------------------------------------------------
def _frame(n=20000, seed=11):
    rng = np.random.default_rng(seed)
    sector = rng.uniform(0, 4, n)
    aq = rng.uniform(0, 2, n) * np.where(sector < 1, 0.45, 1.0)
    df = pd.DataFrame({
        'x': rng.normal(0, 1, n) + 0.3 * aq,
        'aq': aq,
        'sector': sector,
        'eta': rng.uniform(-1, 1, n),
        'w': 0.5 + rng.uniform(0, 1, n),
    })
    df.loc[df.index[:30], 'aq'] = np.nan          # rows without a group value
    # The selection drops them (as abs(qpt)<2 does in the Architect's call)
    # and the largest aq values.
    df['keep'] = (rng.uniform(size=n) > 0.05) & (df['aq'] < 1.9)
    return df


DF = _frame()
SEL = DF[DF['keep']]
XEDGES = np.linspace(-4, 4, 9)
BASE = dict(type='hist', selection='keep', bins=8, range=(-4, 4),
            group_by='aq', histtype='bar')
PALETTE = [mcolors.to_hex(plt.get_cmap('tab10')(k)) for k in range(10)]


def _global_edges(n=4, quantiles=False):
    values = SEL['aq'].dropna()
    if quantiles:
        return pd.qcut(values, n, duplicates='drop', retbins=True)[1]
    return pd.cut(values, n, retbins=True)[1]


def _global_codes(edges, quantiles=False):
    """Group index of every selected row (-1: no group value)."""
    values = SEL['aq']
    if quantiles:
        return pd.qcut(values, len(edges) - 1, labels=False,
                       duplicates='drop').fillna(-1).astype(int).to_numpy()
    return pd.cut(values, edges, labels=False,
                  include_lowest=True).fillna(-1).astype(int).to_numpy()


def _cells(fig):
    return [ax for ax in fig.axes if ax.get_visible()]


def _draw(**kw):
    plt.close('all')
    DFDraw(DF).draw('x', **{**BASE, **kw})
    return plt.gcf()


def _sector_codes(nbins=4):
    return pd.cut(SEL['sector'], nbins, labels=False).to_numpy()


def _check_counts(fig, edges, quantiles=False, weights=None, norm=None):
    """Every bar container: colour rank k = global group k; heights = numpy."""
    codes = _global_codes(edges, quantiles)
    sectors = _sector_codes()
    x = SEL['x'].to_numpy()
    w = None if weights is None else SEL[weights].to_numpy()
    for s, ax in enumerate(_cells(fig)):
        assert ax.containers, f'cell {s} has no histogram'
        for container in ax.containers:
            colour = mcolors.to_hex(container.patches[0].get_facecolor())
            k = PALETTE.index(colour)
            rows = (sectors == s) & (codes == k)
            expected = np.histogram(x[rows], XEDGES,
                                    weights=None if w is None else w[rows])[0]
            if norm == 'probability':
                expected = expected / max(rows.sum(), 1)
            heights = [p.get_height() for p in container.patches]
            np.testing.assert_allclose(heights, expected, rtol=1e-12, atol=0,
                                       err_msg=f'cell {s}, group {k}')


# --------------------------------------------------------------------------
# GHB-01/GHB-04: explicit global scope
# --------------------------------------------------------------------------
def test_RED_G01_global_scope_gives_every_cell_the_same_intervals():
    fig = _draw(group_by_bins=4, group_by_scope='global',
                facet_by='sector', facet_by_bins=4)
    expected = _global_edges()
    for ax in _cells(fig):
        (edges,) = ax._dfdraw_group_bin_edges
        np.testing.assert_allclose(edges, expected, rtol=0, atol=1e-12)


def test_RED_G03_counts_per_cell_and_group_equal_numpy():
    fig = _draw(group_by_bins=4, group_by_scope='global',
                facet_by='sector', facet_by_bins=4)
    _check_counts(fig, _global_edges())


def test_RED_G05_an_interval_keeps_its_colour_where_a_cell_lacks_others():
    """Sector 0 holds only the two lower intervals: its legend names those
    two, in the colours they have in every other sector."""
    fig = _draw(group_by_bins=4, group_by_scope='global', legend='all',
                facet_by='sector', facet_by_bins=4)
    labels = [[t.get_text() for t in ax.get_legend().get_texts()] for ax in _cells(fig)]
    colours = [[mcolors.to_hex(h.get_facecolor()) for h in ax.get_legend().legend_handles]
               for ax in _cells(fig)]
    assert len(labels[0]) == 2 and colours[0] == PALETTE[:2], (labels[0], colours[0])
    assert all(lab[:2] == labels[0] for lab in labels[1:]), labels
    assert all(c == PALETTE[:4] for c in colours[1:]), colours


# --------------------------------------------------------------------------
# GHB-02: legend='shared' with a count takes the global intervals
# --------------------------------------------------------------------------
def test_RED_G02_shared_legend_takes_the_global_intervals_automatically():
    fig = _draw(group_by_bins=4, facet_by='sector', facet_by_bins=4,
                legend='shared')
    assert len(fig.legends) == 1
    legend = fig.legends[0]
    assert len(legend.get_texts()) == 4
    assert 'global' in legend.get_title().get_text()
    assert [mcolors.to_hex(h.get_facecolor()) for h in legend.legend_handles] == PALETTE[:4]
    for ax in _cells(fig):
        (edges,) = ax._dfdraw_group_bin_edges
        np.testing.assert_allclose(edges, _global_edges(), rtol=0, atol=1e-12)
    _check_counts(fig, _global_edges())


def test_RED_G04_global_quantiles_keep_the_smallest_value():
    fig = _draw(group_by_quantiles=4, facet_by='sector', facet_by_bins=4,
                legend='shared')
    expected = _global_edges(quantiles=True)
    for ax in _cells(fig):
        (edges,) = ax._dfdraw_group_bin_edges
        np.testing.assert_allclose(edges[1:], expected[1:], rtol=0, atol=1e-12)
        # S3 v0.2: the first edge is lowered by pandas' cut rule, 0.1 % of
        # the value span, so the smallest value keeps its interval.
        values = SEL['aq'].dropna()
        assert edges[0] == pytest.approx(
            values.min() - 0.001 * (values.max() - values.min()), abs=1e-12)
    _check_counts(fig, expected, quantiles=True)


@pytest.mark.parametrize('kind', ['integer', 'float'])
@pytest.mark.parametrize('how', [dict(legend='shared'), dict(group_by_scope='global')],
                         ids=['shared-legend', 'global-scope'])
def test_S3v2_G15_quantiles_with_a_group_minimum_of_exactly_zero(kind, how):
    """Review finding S3-1/P2-1: a group whose smallest value is exactly 0
    (a count, a flag, abs() with exact zeros) crashed in pandas."""
    df = DF.copy()
    df['g0'] = (np.floor(4 * df['aq']) if kind == 'integer'
                else np.where(df['aq'] < 0.1, 0.0, df['aq']))
    sel = df[df['keep']]
    plt.close('all')
    DFDraw(df).draw('x', **{**BASE, 'group_by': 'g0', 'group_by_quantiles': 4,
                            'facet_by': 'sector', 'facet_by_bins': 4, **how})
    fig = plt.gcf()
    values = sel['g0'].dropna()
    codes = pd.qcut(values, 4, labels=False, duplicates='drop').reindex(sel.index)
    codes = codes.fillna(-1).astype(int).to_numpy()
    sectors = pd.cut(sel['sector'], 4, labels=False).to_numpy()
    x = sel['x'].to_numpy()
    total = 0
    for s_, ax in enumerate(_cells(fig)):
        for container in ax.containers:
            k = PALETTE.index(mcolors.to_hex(container.patches[0].get_facecolor()))
            rows = (sectors == s_) & (codes == k)
            expected = np.histogram(x[rows], XEDGES)[0]
            np.testing.assert_allclose([p.get_height() for p in container.patches],
                                       expected, rtol=0, atol=0)
            total += expected.sum()
    in_range = ((x >= -4) & (x <= 4) & (codes >= 0)).sum()
    assert total == in_range          # every row, the minimum included
    assert values.min() == 0



def test_RED_G06_two_facet_columns():
    plt.close('all')
    DFDraw(DF).draw('x', **{**BASE, 'group_by_bins': 4, 'legend': 'shared',
                            'facet_by': ['sector', 'eta'], 'facet_by_bins': [2, 2]})
    fig = plt.gcf()
    assert len(fig.legends) == 1 and len(fig.legends[0].get_texts()) == 4
    for ax in _cells(fig):
        (edges,) = ax._dfdraw_group_bin_edges
        np.testing.assert_allclose(edges, _global_edges(), rtol=0, atol=1e-12)


def test_RED_G07_typed_hist_and_draw_agree():
    plt.close('all')
    DFDraw(DF).hist('x', selection='keep', bins=8, range=(-4, 4), group_by='aq',
                    group_by_bins=4, group_by_scope='global',
                    facet_by='sector', facet_by_bins=4, histtype='bar')
    _check_counts(plt.gcf(), _global_edges())


# --------------------------------------------------------------------------
# GHB-05: the histogram arithmetic is unchanged; only the grouping changes
# --------------------------------------------------------------------------
def test_RED_G08_weights_and_hist_norm_per_group():
    fig = _draw(group_by_bins=4, group_by_scope='global',
                facet_by='sector', facet_by_bins=4, weights='w')
    _check_counts(fig, _global_edges(), weights='w')
    fig = _draw(group_by_bins=4, group_by_scope='global',
                facet_by='sector', facet_by_bins=4, hist_norm='probability')
    _check_counts(fig, _global_edges(), norm='probability')


def test_RED_G09_the_histogram_range_does_not_move_the_intervals():
    narrow = _draw(group_by_bins=4, group_by_scope='global', range=(-0.2, 0.2),
                   facet_by='sector', facet_by_bins=4)
    for ax in _cells(narrow):
        (edges,) = ax._dfdraw_group_bin_edges
        np.testing.assert_allclose(edges, _global_edges(), rtol=0, atol=1e-12)


def test_RED_G10_unfaceted_global_scope_equals_auto():
    """One panel has one domain: explicit global equals the default."""
    a = _draw(group_by_bins=4)
    heights_auto = [[p.get_height() for p in c.patches] for c in a.axes[0].containers]
    b = _draw(group_by_bins=4, group_by_scope='global')
    heights_global = [[p.get_height() for p in c.patches] for c in b.axes[0].containers]
    assert heights_auto == heights_global and len(heights_auto) == 4


# --------------------------------------------------------------------------
# GHB-03/GHB-06: what stays as it was
# --------------------------------------------------------------------------
def test_CTL_G11_default_scope_without_shared_legend_stays_per_cell():
    fig = _draw(group_by_bins=4, facet_by='sector', facet_by_bins=4)
    edges = [ax._dfdraw_group_bin_edges[0] for ax in _cells(fig)]
    assert not np.allclose(edges[0], edges[1])      # sector 0 has its own intervals
    own = pd.cut(SEL.loc[_sector_codes() == 0, 'aq'].dropna(), 4, retbins=True)[1]
    np.testing.assert_allclose(edges[0], own, rtol=0, atol=1e-12)


def test_CTL_G12_explicit_edges_unchanged():
    fig = _draw(group_by_bins=[0, 0.5, 1.0, 1.5, 2.0], facet_by='sector',
                facet_by_bins=4, legend='shared')
    assert len(fig.legends) == 1
    for ax in _cells(fig):
        np.testing.assert_allclose(ax._dfdraw_group_bin_edges[0], [0, 0.5, 1.0, 1.5, 2.0])


def test_CTL_G13_facet_scope_with_shared_legend_still_refused():
    before = len(plt.get_fignums())
    with pytest.raises((ValueError, NotImplementedError)):
        DFDraw(DF).draw('x', **{**BASE, 'group_by_bins': 4, 'group_by_scope': 'facet',
                                'facet_by': 'sector', 'facet_by_bins': 4,
                                'legend': 'shared'})
    assert len(plt.get_fignums()) == before


REFUSED = {
    'top_k': (NotImplementedError, dict(group_by_bins=4, group_by_scope='global', top_k=2,
                                        facet_by='sector', facet_by_bins=4)),
    'no-group_by': (NotImplementedError, dict(group_by=None, group_by_scope='global',
                                              facet_by='sector', facet_by_bins=4)),
    'three-facet-columns': (NotImplementedError, dict(
        group_by_bins=4, group_by_scope='global', facet_by=['sector', 'eta', 'w'],
        facet_by_bins=[2, 2, 2])),
    'facet-by-vector': (NotImplementedError, dict(group_by_bins=4, group_by_scope='global',
                                                  facet_by='vector')),
    'unknown-scope': ((ValueError, NotImplementedError), dict(group_by_bins=4, group_by_scope='sector',
                                       facet_by='sector', facet_by_bins=4)),
    'facet-by-group_by': (NotImplementedError, dict(group_by_bins=4, group_by_scope='global',
                                                    facet_by='group_by')),
    'facet-by-quantiles': (NotImplementedError, dict(group_by_bins=4, group_by_scope='global',
                                                     facet_by='quantiles')),
}


@pytest.mark.parametrize('how', [dict(legend='shared'), dict(group_by_scope='global')],
                         ids=['shared-legend', 'global-scope'])
@pytest.mark.parametrize('case', ['not-a-column', 'no-finite-value'])
def test_S3v2_G16_global_group_problems_refused_before_any_figure(case, how):
    """Review findings S3-2/P3-3: refused before the Figure, not in cell 0."""
    df = DF.copy()
    df['gnan'] = np.nan
    group = 'aq*2' if case == 'not-a-column' else 'gnan'
    before = len(plt.get_fignums())
    with pytest.raises(ValueError):
        DFDraw(df).draw('x', **{**BASE, 'group_by': group, 'group_by_bins': 4,
                                'facet_by': 'sector', 'facet_by_bins': 4, **how})
    assert len(plt.get_fignums()) == before


def test_S3v2_G17_histo_alias_accepts_the_scope():
    """Review finding P3-1: type='histo' is the alias of 'hist'."""
    plt.close('all')
    DFDraw(DF).draw('x', **{**BASE, 'type': 'histo', 'group_by_bins': 4,
                            'group_by_scope': 'global', 'facet_by': 'sector',
                            'facet_by_bins': 4})
    for ax in _cells(plt.gcf()):
        np.testing.assert_allclose(ax._dfdraw_group_bin_edges[0], _global_edges(),
                                   rtol=0, atol=1e-12)


@pytest.mark.parametrize('case', list(REFUSED))
def test_CTL_G14_unsupported_scope_requests_refused_before_any_figure(case):
    error, kw = REFUSED[case]
    before = len(plt.get_fignums())
    with pytest.raises(error):
        DFDraw(DF).draw('x', **{**BASE, **kw})
    assert len(plt.get_fignums()) == before
