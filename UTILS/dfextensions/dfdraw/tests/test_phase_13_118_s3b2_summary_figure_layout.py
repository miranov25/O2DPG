"""PHASE_13_118_DF S3b-2 - layout of the summary_fit figure.

Plain-language background
-------------------------
``summary_fit='figure'`` draws a second Figure: one panel per fit parameter
against the facet cell, one curve per group.  The Architect's request of
2026-12-11 (PHASE_13_118_DF_S3b_FitSummary_GridLayout_Architect_Request_v0_1)
and his real-data Figures 9-11 asked for:

* the parameter panels side by side: 2 -> 1x2, 3 -> 1x3, 4 -> 2x2,
  5-6 -> 2x3, more -> 3 columns (``summary_fit={'ncols': ...}`` overrides;
  ``ncols=1`` gives the old stacked layout);
* one legend for all panels, above them, with the main Figure's legend title,
  listing every group of the main Figure (a group without any fit is marked
  "(no fit)"); no legend inside the panels;
* the X axis titled once with the facet variable; a binned numeric facet
  drawn at the exact centres of its bins (matplotlib's numeric ticks), other
  facets labelled with their plain value (no repeated ``column=``).

Nothing numeric changes: the returned rows and the table are as before.
``test_RED_*`` fail on S3b-1 (the position fix); ``test_CTL_*`` pass on both.
"""
import copy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from dfextensions.dfdraw.drawer import DFDraw
from dfextensions.dfdraw.style import set_style
from dfextensions.dfdraw.plots._summary_fit import render_summary_fit


@pytest.fixture(autouse=True)
def _clean():
    import dfextensions.dfdraw.style as style_module
    saved = copy.deepcopy(style_module._current_style)
    plt.close('all')
    with matplotlib.rc_context():
        set_style(None)
        yield
        plt.close('all')
    style_module._current_style = saved


def _frame():
    """6 groups in qpt (0, 13.3], 12 dsector cells in (0, 1); group 5 has
    rows only for dsector >= 0.25, group 6 has too few rows for any fit."""
    rng = np.random.default_rng(1182)
    n = 200000
    df = pd.DataFrame({'mult': rng.uniform(0, 60, n),
                       'qpt': rng.uniform(0, 13.3, n),
                       'dsector': rng.uniform(0, 1, n)})
    df = df[~((df.qpt > 8.9) & (df.dsector < 0.25))]
    df = df[~(df.qpt > 11.1) | (rng.uniform(size=len(df)) < 0.01)].copy()
    df['ncl'] = (5 + 0.15 * df.mult * (1 + 0.05 * df.qpt)
                 + 3 * np.sin(6 * df.dsector) + rng.normal(0, 2, len(df)))
    return df


DF = _frame()
CALL = dict(type='profile', bins=25, min_entries=50, group_by='qpt',
            group_by_bins=6, facet_by='dsector', facet_by_bins=12, ncols=4,
            legend='shared', fit='pol1', summary_fit='figure')


def _draw(**extra):
    fig, _, st = DFDraw(DF).draw('ncl:mult', **{**CALL, **extra})
    return fig, st, st['summary_fit']['figure']


def _panels(sfig):
    return [a for a in sfig.axes if a.get_visible()]


def _fit(n):
    names = [f'q{i}' for i in range(n)]
    return {'fit_name': 'f', 'param_names': names,
            'params': np.arange(n, dtype=float),
            'param_errors': np.full(n, 0.1), 'fit_status': 'ok',
            'chi2': 1.0, 'ndf': 1, 'n_data': 5}


@pytest.mark.parametrize('n, shape', [(1, (1, 1)), (2, (1, 2)), (3, (1, 3)),
                                      (4, (2, 2)), (5, (2, 3)), (6, (2, 3)),
                                      (7, (3, 3))])
def test_RED_G01_grid_shape_by_number_of_parameters(n, shape):
    stats_fit = {(f'c{i}',): {'a': [[_fit(n)]], 'b': [[_fit(n)]]} for i in range(3)}
    figs, _, _ = render_summary_fit(stats_fit, kinds=['figure'],
                                    group_by_col='g', facet_by_cols=['f'])
    panels = _panels(figs['figure'])
    assert len(panels) == n
    geom = panels[0].get_subplotspec().get_gridspec().get_geometry()
    assert geom == shape
    assert [a.get_title() for a in panels] == [f'q{i}' for i in range(n)]


def test_RED_G02_two_parameters_side_by_side():
    _, _, sfig = _draw()
    slope, intercept = _panels(sfig)
    a, b = slope.get_position(), intercept.get_position()
    assert abs(a.y0 - b.y0) < 1e-9 and a.x1 <= b.x0


def test_RED_G03_one_legend_above_all_panels_with_the_main_title():
    fig, _, sfig = _draw()
    assert all(a.get_legend() is None for a in _panels(sfig))
    assert len(sfig.legends) == 1
    legend = sfig.legends[0]
    main_title = fig.legends[0].get_title().get_text()
    assert legend.get_title().get_text() == main_title
    sfig.canvas.draw()
    r = sfig.canvas.get_renderer()
    box = legend.get_window_extent(r)
    for ax in _panels(sfig):
        assert box.y0 >= ax.get_tightbbox(r).y1 - 1      # above, no overlap
    title = sfig._suptitle.get_window_extent(r)
    assert box.y1 <= title.y0 + 1                          # below the title
    assert box.x0 >= -1 and box.x1 <= sfig.bbox.width + 1  # inside the Figure


def test_RED_G04_legend_lists_every_main_group_and_marks_one_without_fit():
    fig, _, sfig = _draw()
    main = [t.get_text() for t in fig.legends[0].get_texts()]
    shown = [t.get_text() for t in sfig.legends[0].get_texts()]
    assert len(shown) == len(main) == 6
    assert [s.replace(' (no fit)', '') for s in shown] == main
    assert shown[-1].endswith('(no fit)')
    assert not any(s.endswith('(no fit)') for s in shown[:-1])


def test_RED_G05_numeric_facet_at_exact_bin_centres_titled_once():
    _, _, sfig = _draw()
    edges = pd.cut(DF['dsector'], bins=12).cat.categories
    centres = np.array([0.5 * (iv.left + iv.right) for iv in edges])
    for ax in _panels(sfig):
        assert ax.get_xlabel() == 'dsector'
        assert not any('=' in t.get_text() for t in ax.get_xticklabels())
        for c in ax.containers:
            xs = np.asarray(c.lines[0].get_xdata(), float)
            np.testing.assert_allclose(xs, centres, rtol=0, atol=1e-12)


def test_RED_G06_categorical_facet_plain_labels():
    df = DF.assign(side=np.where(DF.dsector < 0.5, 'A', 'C'))
    st = DFDraw(df).draw('ncl:mult', **{**CALL, 'facet_by': 'side',
                                        'facet_by_bins': None})[2]
    ax = _panels(st['summary_fit']['figure'])[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ['A', 'C']
    assert ax.get_xlabel() == 'side'


def test_RED_G07_ncols_option():
    _, _, sfig = _draw(summary_fit={'kind': 'figure', 'ncols': 1})
    geom = _panels(sfig)[0].get_subplotspec().get_gridspec().get_geometry()
    assert geom == (2, 1)
    with pytest.raises(ValueError, match='ncols'):
        DFDraw(DF).draw('ncl:mult', **{**CALL, 'summary_fit': {'kind': 'figure',
                                                                'ncols': 0}})


def test_CTL_G08_returned_rows_unchanged():
    _, st, _ = _draw()
    rows = st['summary_fit']['data']
    assert {r['fit_status'] for r in rows} <= {'ok', 'failed'}
    assert set(rows[0]) >= {'group', 'facet', 'fit_name', 'slope', 'intercept'}
    assert not any(str(r['group']).startswith('11.1') for r in rows)


def test_CTL_G09_overlay_mode_single_axes():
    _, _, sfig = _draw(summary_fit={'kind': 'figure', 'mode': 'overlay'})
    assert len(_panels(sfig)) == 1
