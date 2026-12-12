"""PHASE_13_118_DF S3b-1 - the summary_fit figure puts every point at its own
cell, in the main Figure's colour and name.

Plain-language background
-------------------------
``summary_fit='figure'`` draws a second Figure: one panel per fit parameter
(slope, intercept, ...) against the facet cell, one curve per group.  Both
reviews of the S3b request (Opus48_3 finding A-1, Fable5_1dfdraw finding 1,
2026-12-11) found that a group without a fit in some cells was drawn at the
wrong cells: each group's points were placed by their count (0, 1, 2, ...),
the tick labels were those of the last group drawn, and the colours were
taken by first appearance, so they could differ from the main Figure.  The
numbers in ``stats['summary_fit']['data']`` and the table form were right.

After the fix:

* every point sits at the position of its own cell, in the main Figure's
  cell order; a missing or failed fit leaves a gap, and the line breaks there;
* all cells are labelled, once (since S3b-2: a binned numeric facet is drawn
  at the exact bin centres, with the variable as the axis title);
* each group has the main Figure's colour and legend name.

``test_RED_*`` fail on the committed S1r code ``83e2cfb7``; ``test_CTL_*``
pass before and after.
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
from dfextensions.dfdraw.plots._numeric_labels import interval_key_text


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


def _frame(drop):
    """3 groups g in (0, 3], 12 sector cells; rows of group (1, 2] are
    removed where ``drop(sec)`` is true."""
    rng = np.random.default_rng(118)
    n = 30000
    df = pd.DataFrame({'x': rng.uniform(0, 1, n), 'g': rng.uniform(0, 3, n),
                       'sec': rng.uniform(0, 12, n)})
    df = df[~((df.g > 1) & (df.g <= 2) & drop(df.sec))].copy()
    df['y'] = 1 + df.x * (1 + df.g) + 0.1 * df.sec + rng.normal(0, 0.2, len(df))
    return df


CALL = dict(type='profile', bins=10, group_by='g', group_by_bins=3,
            facet_by='sec', facet_by_bins=12, ncols=4, legend='shared',
            fit='pol1', summary_fit='figure')


def _series(sfig, param):
    """{legend name: (x positions, y values)} of one parameter panel."""
    ax = next(a for a in sfig.axes if a.get_title() == param)
    out = {}
    for c in ax.containers:
        line = c.lines[0]
        out[c.get_label()] = (np.asarray(line.get_xdata(), float),
                              np.asarray(line.get_ydata(), float),
                              line.get_color())
    return ax, out


def _check_positions(df):
    fig, _, st = DFDraw(df).draw('y:x', **CALL)
    rows = st['summary_fit']['data']
    cells = [f"sec={k}" for k in st['per_group']]
    ax, series = _series(st['summary_fit']['figure'], 'slope')
    # S3b-2: the X positions are the exact centres of the 12 'sec' bins
    # (pd.cut of the data, as the facet owner makes them), titled once.
    edges = pd.cut(df['sec'], bins=12).cat.categories
    centres = np.array([0.5 * (iv.left + iv.right) for iv in edges])
    assert ax.get_xlabel() == 'sec'
    main_legend = {t.get_text(): h.get_color()
                   for lg in fig.legends
                   for t, h in zip(lg.get_texts(), lg.legend_handles)}
    checked = 0
    for name, (xs, ys, color) in series.items():
        assert name in main_legend, (name, list(main_legend))
        np.testing.assert_allclose(matplotlib.colors.to_rgba(color),
                                   matplotlib.colors.to_rgba(main_legend[name]))
        # the legend shows '(a, b]', the rows keep the key 'a-b' (13.112 F-7)
        mine = [r for r in rows if str(r['group']) == interval_key_text(name)]
        assert mine, name
        expected = np.full(len(cells), np.nan)
        for r in mine:
            expected[cells.index(r['facet'])] = r['slope']
        np.testing.assert_allclose(xs, centres, rtol=0, atol=1e-12)
        np.testing.assert_allclose(ys, expected, equal_nan=True)
        checked += 1
    assert checked == 3
    return series


def test_RED_P01_group_missing_in_the_first_cells():
    series = _check_positions(_frame(lambda sec: sec < 4))
    ys = series['(1.0, 2.0]'][1]
    assert np.isnan(ys[:4]).all() and np.isfinite(ys[4:]).all()


def test_RED_P02_group_missing_in_middle_cells():
    series = _check_positions(_frame(lambda sec: (sec >= 4) & (sec < 7)))
    ys = series['(1.0, 2.0]'][1]
    assert np.isnan(ys[4:7]).all() and np.isfinite(np.r_[ys[:4], ys[7:]]).all()


def test_RED_P03_failed_fit_leaves_a_gap_at_its_own_cell():
    def fit(status, slope):
        ok = status == 'ok'
        return {'fit_name': 'pol1', 'param_names': ['slope', 'intercept'],
                'params': np.array([slope, 1.0]) if ok else np.array([]),
                'param_errors': np.array([0.1, 0.1]) if ok else np.array([]),
                'fit_status': status, 'chi2': 1.0, 'ndf': 1, 'n_data': 3}
    stats_fit = {(f'{i}.0-{i + 1}.0',): {'a': [[fit('ok', 10 + i)]],
                                          'b': [[fit('failed' if i == 2 else 'ok', 20 + i)]]}
                 for i in range(5)}
    figs, data, _ = render_summary_fit(stats_fit, kinds=['figure'],
                                       group_by_col='g', facet_by_cols=['f'])
    _, series = _series(figs['figure'], 'slope')
    np.testing.assert_allclose(series['b'][1], [20, 21, np.nan, 23, 24])
    np.testing.assert_allclose(series['a'][1], [10, 11, 12, 13, 14])


def test_RED_P04_group_order_from_the_cells_when_the_main_figure_is_unknown():
    """Without the main Figure's identities (direct renderer call), groups are
    merged in the order they appear inside the cells, not by first
    appearance: 'b' missing in the first cell still comes between 'a' and 'c'."""
    def fit(slope):
        return {'fit_name': 'pol1', 'param_names': ['slope', 'intercept'],
                'params': np.array([slope, 1.0]), 'param_errors': np.array([0.1, 0.1]),
                'fit_status': 'ok', 'chi2': 1.0, 'ndf': 1, 'n_data': 3}
    stats_fit = {('c0',): {'a': [[fit(1)]], 'c': [[fit(3)]]},
                 ('c1',): {'a': [[fit(1)]], 'b': [[fit(2)]], 'c': [[fit(3)]]}}
    figs, _, _ = render_summary_fit(stats_fit, kinds=['figure'],
                                    group_by_col='g', facet_by_cols=['f'])
    ax = figs['figure'].axes[0]
    assert [c.get_label() for c in ax.containers] == ['a', 'b', 'c']
    tab10 = plt.get_cmap('tab10')
    colors = [matplotlib.colors.to_rgba(c.lines[0].get_color()) for c in ax.containers]
    np.testing.assert_allclose(colors, [tab10(0), tab10(1), tab10(2)])


def test_CTL_P05_complete_groups_draw_as_before():
    """Every group in every cell: the same points at 0..n-1, as before."""
    fig, _, st = DFDraw(_frame(lambda sec: sec < -1)).draw('y:x', **CALL)
    rows = st['summary_fit']['data']
    _, series = _series(st['summary_fit']['figure'], 'intercept')
    assert len(series) == 3
    for xs, ys, _ in series.values():
        assert len(xs) == 12 and np.isfinite(ys).all()
    assert {r['fit_status'] for r in rows} == {'ok'}


def test_CTL_P06_returned_rows_unchanged():
    """The returned data rows keep their keys and values (only the drawing
    changes)."""
    st = DFDraw(_frame(lambda sec: sec < 4)).draw('y:x', **CALL)[2]
    rows = st['summary_fit']['data']
    assert len(rows) == 12 * 3 - 4
    assert set(rows[0]) == {'group', 'facet', 'fit_name', 'slope', 'slope_err',
                            'intercept', 'intercept_err', 'chi2', 'ndf', 'redchi',
                            'fit_status', 'n_data'}


def test_CTL_P07_table_form_unchanged():
    st = DFDraw(_frame(lambda sec: sec < 4)).draw(
        'y:x', **{**CALL, 'summary_fit': 'table'})[2]
    assert 'table' in st['summary_fit'] and len(st['summary_fit']['data']) == 32
