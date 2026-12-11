"""PHASE_13_118_DF S0a/S1 - the profile fit in a faceted hist2d+profile overlay.

Plain-language background
-------------------------
``draw('y:x', type='hist2d+profile', facet_by='sector', fit='pol1')`` draws,
in every facet cell, a 2-D density map with the profile on top.  Without
facets the overlay accepts ``fit=``, and so does a faceted plain profile;
the faceted overlay refused it ("faceted overlay (PHASE_13_106) does not
support fit=").  Bug report:
``BUG_DFDRAW_20261210_FacetedOverlayFitAndComposition_GPT38_v0_1``; proposal
``PHASE_13_118_DF_FacetedOverlay_CategoryCompletion`` v0.2, approved with
conditions; Architect decisions of 2026-12-10:

* A2: the fit belongs to the profile layer only; the density layer never
  owns ``fit=``.
* A4: the fit uses the existing profile fitter on the drawn profile points
  of each cell, and must equal a standalone profile on the same rows.

S1 also routes ``fit_textbox_kwargs`` to the profile layer.  Before, the
unfaceted overlay dropped it silently, and the faceted overlay refused it.

``test_RED_*`` fail on the PHASE_13_116 end commit ``a4bda887``;
``test_CTL_*`` pass before and after.  F15-F19 were added in v0.2 for the
S1 PRECOMMIT review findings, F20-F23 in S1r for the re-review findings
(see their comment blocks).  Against S1 code v0.2 (commit b7dd00c0)
F20, F21[iterator], F22 and four of the five F23 cases fail; F21[tuple],
F21[array] and F23[kwargs-not-pairs] are controls that pass there too.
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


def _frame(n=8000, seed=3):
    """y = 0.5 + slope(ds) * x + noise, with ds in (0, 1).  The cell
    ds in (0.5, 0.625] gets only 3 rows (a sparse cell)."""
    rng = np.random.default_rng(seed)
    ds = rng.uniform(0, 1, n)
    ds = np.where((ds > 0.5) & (ds <= 0.625), rng.uniform(0.63, 1, n), ds)
    ds[:3] = [0.55, 0.56, 0.57]
    df = pd.DataFrame({'x': rng.uniform(0, 1, n), 'ds': ds})
    df['y'] = 0.5 + 2 * df['x'] * (1 + df['ds']) + rng.normal(0, 0.2, n)
    df['keep'] = rng.uniform(size=n) > 0.05
    df.loc[df.index[:3], 'keep'] = True
    return df


DF = _frame()
CALL_A = dict(type='hist2d+profile', selection='keep', facet_by='ds',
              facet_by_bins=8, ncols=4, legend='shared', fit='pol1',
              auto_title=True)


def _first_fit(fit_list):
    return fit_list[0][0] if fit_list and fit_list[0] else None


def _cell_axes(fig):
    """Data panels in order (colorbars excluded)."""
    return [ax for ax in fig.axes if ax.get_label() != '<colorbar>'
            and ax.get_visible() and ax.collections]


# --------------------------------------------------------------------------
# S1: the fit in every cell
# --------------------------------------------------------------------------
def test_RED_F01_call_A_draws_a_fit_in_every_populated_cell():
    fig, axes, stats = DFDraw(DF).draw('y:x', **CALL_A)
    assert len(stats['per_group']) == 8
    fitted = [k for k, cell in stats['per_group'].items()
              if _first_fit(cell['layers'][1].get('fit'))
              and _first_fit(cell['layers'][1]['fit'])['fit_status'] == 'ok']
    assert len(fitted) >= 7, fitted
    for cell in stats['per_group'].values():
        assert 'fit' not in cell['layers'][0], 'the density layer must not own the fit'


def test_RED_F02_each_cell_fit_equals_the_standalone_profile_on_the_same_rows():
    """Decision A4: same fitter, same rows, same profile binning."""
    _, _, overlay = DFDraw(DF).draw('y:x', **CALL_A)
    plt.close('all')
    standalone = DFDraw(DF).draw('y:x', type='profile', selection='keep',
                                 facet_by='ds', facet_by_bins=8, ncols=4,
                                 fit='pol1')[2]
    assert list(overlay['per_group']) == list(standalone['per_group'])
    for key, cell in overlay['per_group'].items():
        a = _first_fit(cell['layers'][1].get('fit'))
        b = _first_fit(standalone['per_group'][key].get('fit'))
        assert (a is None) == (b is None), key
        if a is None:
            continue
        assert a['fit_status'] == b['fit_status'] and a['n_data'] == b['n_data'], key
        np.testing.assert_array_equal(a['params'], b['params'])
        np.testing.assert_array_equal(a['param_errors'], b['param_errors'])


def test_RED_F03_the_fit_is_the_weighted_line_through_the_drawn_profile_points():
    """Independent oracle: numpy's weighted least squares on the points the
    profile draws (bin centre, mean, error), with absolute errors."""
    fig, _, stats = DFDraw(DF).draw('y:x', **CALL_A)
    checked = 0
    for ax, cell in zip(_cell_axes(fig), stats['per_group'].values()):
        fit = _first_fit(cell['layers'][1].get('fit'))
        if fit is None or fit['fit_status'] != 'ok':
            continue
        bars = [c for c in ax.containers if type(c).__name__ == 'ErrorbarContainer']
        x = bars[0].lines[0].get_xdata()
        y = bars[0].lines[0].get_ydata()
        seg = bars[0].lines[2][0].get_segments()
        err = np.array([abs(s[1][1] - s[0][1]) / 2 for s in seg])
        ok = np.isfinite(y) & (err > 0)
        coef, cov = np.polyfit(x[ok], y[ok], 1, w=1 / err[ok], cov='unscaled')
        assert fit['n_data'] == ok.sum()
        np.testing.assert_allclose(fit['params'], coef, rtol=1e-6)
        np.testing.assert_allclose(fit['param_errors'], np.sqrt(np.diag(cov)), rtol=1e-6)
        checked += 1
    assert checked >= 7


def test_RED_F04_density_layer_is_unchanged_by_the_fit():
    without = DFDraw(DF).draw('y:x', **{**CALL_A, 'fit': None})[0]
    counts_without = [ax.collections[0].get_array().copy() for ax in _cell_axes(without)]
    plt.close('all')
    with_fit = DFDraw(DF).draw('y:x', **CALL_A)[0]
    counts_with = [ax.collections[0].get_array() for ax in _cell_axes(with_fit)]
    assert len(counts_with) == len(counts_without) == 8
    for a, b in zip(counts_with, counts_without):
        np.testing.assert_array_equal(a, b)


def test_RED_F05_sparse_cell_behaves_as_the_standalone_profile():
    _, _, overlay = DFDraw(DF).draw('y:x', **CALL_A)
    plt.close('all')
    standalone = DFDraw(DF).draw('y:x', type='profile', selection='keep',
                                 facet_by='ds', facet_by_bins=8, fit='pol1')[2]
    sparse = [k for k, c in overlay['per_group'].items() if c['n'] <= 3]
    assert len(sparse) == 1
    a = _first_fit(overlay['per_group'][sparse[0]]['layers'][1].get('fit'))
    b = _first_fit(standalone['per_group'][sparse[0]].get('fit'))
    assert (a is None) == (b is None)
    if a is not None:
        assert a['fit_status'] == b['fit_status']


def test_RED_F06_fit_textbox_kwargs_reach_every_cell():
    fig = DFDraw(DF).draw('y:x', **CALL_A, fit_textbox_kwargs={'fontsize': 6})[0]
    sizes = [t.get_fontsize() for ax in _cell_axes(fig) for t in ax.texts
             if t.get_text().startswith('pol1')]
    assert len(sizes) >= 7 and set(sizes) == {6}


def test_RED_F07_unfaceted_overlay_no_longer_drops_fit_textbox_kwargs():
    fig = DFDraw(DF).draw('y:x', type='hist2d+profile', fit='pol1',
                          fit_textbox_kwargs={'fontsize': 6})[0]
    sizes = [t.get_fontsize() for t in fig.axes[0].texts if t.get_text().startswith('pol1')]
    assert sizes == [6]


@pytest.mark.parametrize('spec', ['bogus', 7], ids=['unknown-name', 'wrong-type'])
def test_RED_F08_bad_fit_refused_before_any_figure(spec):
    before = len(plt.get_fignums())
    with pytest.raises(ValueError, match=r'dfdraw\.fits'):
        DFDraw(DF).draw('y:x', **{**CALL_A, 'fit': spec})
    assert len(plt.get_fignums()) == before


def test_RED_F09_the_aliasdataframe_door_gives_the_same_fits():
    """The Architect's call goes through AliasDataFrame.draw; an expression
    as the profile's y must give the same per-cell fits as DFDraw."""
    adf_module = pytest.importorskip('dfextensions.AliasDataFrame')
    adf = adf_module.AliasDataFrame(DF.copy())
    stats = adf.draw('(y-0.5):x', **CALL_A)[2]
    plt.close('all')
    ref = DFDraw(DF.assign(y05=DF['y'] - 0.5)).draw('y05:x', **CALL_A)[2]
    assert list(stats['per_group']) == list(ref['per_group'])
    for key, cell in stats['per_group'].items():
        a = _first_fit(cell['layers'][1].get('fit'))
        b = _first_fit(ref['per_group'][key]['layers'][1].get('fit'))
        if a is not None and a['fit_status'] == 'ok':
            np.testing.assert_allclose(a['params'], b['params'], rtol=1e-12)


def test_RED_F13_each_cell_records_the_profile_binning_of_its_fit():
    """Review condition C-4 (Fable5_1dfdraw, 2026-12-10): the fit runs on the
    profile points, and the profile X binning cannot be set on this route
    (bins= goes to the density layer).  Each cell records the binning its
    fit used, and the fitted points are centres of those bins."""
    fig, _, stats = DFDraw(DF).draw('y:x', **CALL_A)
    checked = 0
    for ax, cell in zip(_cell_axes(fig), stats['per_group'].values()):
        prof = cell['layers'][1]
        assert prof['profile_bins'] == 50
        lo, hi = prof['autorange_used']
        edges = np.asarray(prof['profile_bin_edges'])
        np.testing.assert_allclose(edges, np.linspace(lo, hi, 51), rtol=0, atol=0)
        assert 'profile_bins' not in cell['layers'][0]
        bars = [c for c in ax.containers if type(c).__name__ == 'ErrorbarContainer']
        if not bars:
            continue
        centres = 0.5 * (edges[:-1] + edges[1:])
        drawn_x = bars[0].lines[0].get_xdata()
        assert np.all(np.isin(np.round(drawn_x, 12), np.round(centres, 12)))
        checked += 1
    assert checked >= 7


# --------------------------------------------------------------------------
# v0.2: review findings of the S1 PRECOMMIT review (consolidated summary
# GPT38, 2026-12-11).  C01: a malformed fit dict passed the v0.1 pre-check
# and failed inside the first cell, after the Figure existed.  C02: the same
# for fit_textbox_kwargs.  N-2/N-3 (Opus48_3): more overlay pairs and more
# fit forms.
# --------------------------------------------------------------------------
@pytest.mark.parametrize('spec', [
    {'fun': 7},
    {'fun': None},
    {'fun': 'pol1', 'initial': 3},
    {'fun': 'pol1', 'range': 5},
    {'fun': 'pol1', 'range': (0.1, 0.5, 0.9)},
    {'fun': 'pol1', 'kwargs': 8},
    ['pol1', {'fun': 'pol2', 'initial': 'abc'}],
], ids=['fun-int', 'fun-none', 'initial-int', 'range-int', 'range-three',
        'kwargs-int', 'list-with-bad-initial'])
def test_RED_F15_malformed_fit_dict_refused_before_any_figure(spec):
    before = len(plt.get_fignums())
    with pytest.raises(ValueError, match=r'\[dfdraw\.fits\]'):
        DFDraw(DF).draw('y:x', **{**CALL_A, 'fit': spec})
    assert len(plt.get_fignums()) == before


@pytest.mark.parametrize('tbk', [{'bogus': 1}, 8, {'fontsize': 0},
                                 {'format': 'bogus'},
                                 {'show_fields': ['nonsense']}],
                         ids=['unknown-sub-key', 'not-a-dict', 'fontsize-zero',
                              'format-bogus', 'show-fields-bogus'])
def test_RED_F16_bad_fit_textbox_kwargs_refused_before_any_figure(tbk):
    before = len(plt.get_fignums())
    with pytest.raises(ValueError, match=r'\[fit_textbox_kwargs\]'):
        DFDraw(DF).draw('y:x', **CALL_A, fit_textbox_kwargs=tbk)
    assert len(plt.get_fignums()) == before


def test_CTL_F17_fitter_messages_unchanged_on_the_standalone_profile():
    """The shared check gives the fitter's own messages on other routes too."""
    with pytest.raises(ValueError, match=r'Unknown fit name .bogus.'):
        DFDraw(DF).draw('y:x', type='profile', fit='bogus')
    plt.close('all')
    with pytest.raises(ValueError, match=r"'fun' must be str or callable"):
        DFDraw(DF).draw('y:x', type='profile', fit={'fun': 7})
    plt.close('all')
    with pytest.raises(ValueError, match=r'unknown sub-key .bogus.'):
        DFDraw(DF).draw('y:x', type='profile', fit='pol1',
                        fit_textbox_kwargs={'bogus': 1})


def _line(x, slope, intercept):
    return slope * x + intercept


@pytest.mark.parametrize('spec', [
    ['pol1', 'pol2'],
    {'fun': 'pol1', 'range': (0.2, 0.8)},
    {'fun': 'pol1', 'initial': [1.0, 0.0]},
    'POL1',
    {'fun': _line, 'initial': [1.0, 0.0]},
], ids=['list', 'dict-range', 'dict-initial', 'upper-case', 'callable'])
def test_RED_F18_valid_fit_forms_equal_the_standalone_profile(spec):
    """N-3: decision A4 for more fit forms than the plain string."""
    _, _, overlay = DFDraw(DF).draw('y:x', **{**CALL_A, 'fit': spec})
    plt.close('all')
    standalone = DFDraw(DF).draw('y:x', type='profile', selection='keep',
                                 facet_by='ds', facet_by_bins=8, ncols=4,
                                 fit=spec)[2]
    checked = 0
    for key, cell in overlay['per_group'].items():
        fa = cell['layers'][1].get('fit') or [[]]
        fb = standalone['per_group'][key].get('fit') or [[]]
        assert len(fa[0]) == len(fb[0]), key
        for a, b in zip(fa[0], fb[0]):
            assert a['fit_status'] == b['fit_status'], key
            np.testing.assert_array_equal(a['params'], b['params'])
            np.testing.assert_array_equal(a['param_errors'], b['param_errors'])
            checked += a['fit_status'] == 'ok'
    assert checked >= 7


@pytest.mark.parametrize('pair', ['hist2d+profile', 'hexbin+profile',
                                  'hist2d+scatter', 'hexbin+scatter'])
def test_RED_F19_unfaceted_overlay_pairs_apply_fit_textbox_kwargs(pair):
    """N-2: the v0.1 draw() change reaches every unfaceted overlay pair
    whose second layer fits; before, all of them dropped the keyword."""
    fig = DFDraw(DF).draw('y:x', type=pair, fit='pol1',
                          fit_textbox_kwargs={'fontsize': 6})[0]
    sizes = [t.get_fontsize() for t in fig.axes[0].texts
             if t.get_text().startswith('pol1')]
    assert sizes == [6], (pair, sizes)


# --------------------------------------------------------------------------
# S1r: re-review findings on S1 code v0.2 (consolidated re-review summary
# GPT38, 2026-12-11).  RR-01: the v0.2 check read a one-pass iterator given
# as 'initial', so the fit itself got nothing and reported 'failed'.
# RR-02: 'kwargs' as a list of (name, value) pairs worked before v0.2 and
# must keep working.  RR-2/RR-4 (Opus48_3): a few malformed values still
# failed inside the first panel or with a bare TypeError.
# --------------------------------------------------------------------------
_LINE = pd.DataFrame({'x': np.linspace(0, 1, 400)})
_LINE['y'] = 0.8 + 1.6 * _LINE['x']


def test_RED_F20_initial_as_iterator_fits_like_a_list():
    """The exact call of re-review finding RR-01 (standalone profile)."""
    it = DFDraw(_LINE).draw('y:x', type='profile', bins=12,
                            fit={'fun': 'pol1', 'initial': iter([1.5, 0.9])})[2]
    plt.close('all')
    ls = DFDraw(_LINE).draw('y:x', type='profile', bins=12,
                            fit={'fun': 'pol1', 'initial': [1.5, 0.9]})[2]
    a, b = _first_fit(it['fit']), _first_fit(ls['fit'])
    assert a['fit_status'] == b['fit_status'] == 'ok'
    np.testing.assert_array_equal(a['params'], b['params'])
    # the profile points are bin means of the line: close to (1.6, 0.8)
    np.testing.assert_allclose(a['params'], [1.6, 0.8], rtol=2e-3)


@pytest.mark.parametrize('form', ['iterator', 'tuple', 'array'])
def test_RED_F21_initial_forms_on_the_faceted_overlay(form):
    """Every cell gets the same start values, whatever their form; the
    caller's dict is not changed."""
    make = {'iterator': lambda: iter([2.0, 0.5]), 'tuple': lambda: (2.0, 0.5),
            'array': lambda: np.array([2.0, 0.5])}[form]
    spec = {'fun': 'pol1', 'initial': make()}
    kept = spec['initial']
    got = DFDraw(DF).draw('y:x', **{**CALL_A, 'fit': spec})[2]
    plt.close('all')
    assert spec['initial'] is kept
    ref = DFDraw(DF).draw('y:x', **{**CALL_A, 'fit': {'fun': 'pol1', 'initial': [2.0, 0.5]}})[2]
    checked = 0
    for key, cell in got['per_group'].items():
        a = _first_fit(cell['layers'][1].get('fit'))
        b = _first_fit(ref['per_group'][key]['layers'][1].get('fit'))
        assert (a is None) == (b is None)
        if a is not None and b['fit_status'] == 'ok':
            assert a['fit_status'] == 'ok', key
            np.testing.assert_array_equal(a['params'], b['params'])
            checked += 1
    assert checked >= 7


def test_RED_F22_kwargs_as_pairs_still_accepted():
    """RR-02: what dict() accepts, as before v0.2."""
    pairs = DFDraw(_LINE).draw('y:x', type='profile', bins=12,
                               fit={'fun': 'pol1', 'kwargs': [('maxfev', 5000)]})[2]
    plt.close('all')
    as_dict = DFDraw(_LINE).draw('y:x', type='profile', bins=12,
                                 fit={'fun': 'pol1', 'kwargs': {'maxfev': 5000}})[2]
    a, b = _first_fit(pairs['fit']), _first_fit(as_dict['fit'])
    assert a['fit_status'] == b['fit_status'] == 'ok'
    np.testing.assert_array_equal(a['params'], b['params'])


@pytest.mark.parametrize('extra, pattern', [
    (dict(fit={'fun': 'pol1', 'range': {0.2, 0.8}}), r'\[dfdraw\.fits\]'),
    (dict(fit={'fun': 'pol1', 'range': ('0.2', '0.8')}), r'\[dfdraw\.fits\]'),
    (dict(fit={'fun': 'pol1', 'kwargs': [1, 2]}), r'\[dfdraw\.fits\]'),
    (dict(fit_textbox_kwargs={'value_format': 'zz'}), r'\[fit_textbox_kwargs\]'),
    (dict(fit_textbox_kwargs={'show_fields': 5}), r'\[fit_textbox_kwargs\]'),
], ids=['range-set', 'range-strings', 'kwargs-not-pairs', 'value-format-zz',
        'show-fields-int'])
def test_RED_F23_more_malformed_values_refused_before_any_figure(extra, pattern):
    before = len(plt.get_fignums())
    with pytest.raises(ValueError, match=pattern):
        DFDraw(DF).draw('y:x', **{**CALL_A, **extra})
    assert len(plt.get_fignums()) == before


# --------------------------------------------------------------------------
# controls: what stays as it is
# --------------------------------------------------------------------------
def test_CTL_F10_hist2d_alone_still_refuses_fit():
    before = len(plt.get_fignums())
    with pytest.raises((ValueError, NotImplementedError)):
        DFDraw(DF).draw('y:x', type='hist2d', fit='pol1')
    assert len(plt.get_fignums()) == before


def test_CTL_F11_unfaceted_overlay_fit_unchanged():
    stats = DFDraw(DF).draw('y:x', type='hist2d+profile', fit='pol1')[2]
    assert 'fit' not in stats['layers'][0]
    assert _first_fit(stats['layers'][1]['fit'])['fit_status'] == 'ok'


def test_CTL_F14_profile_without_fit_keeps_its_statistics_keys():
    """The binning record is added only when a fit is asked for."""
    stats = DFDraw(DF).draw('y:x', type='profile', selection='keep')[2]
    assert 'profile_bins' not in stats and 'profile_bin_edges' not in stats
    over = DFDraw(DF).draw('y:x', **{**CALL_A, 'fit': None})[2]
    for cell in over['per_group'].values():
        assert 'profile_bins' not in cell['layers'][1]


@pytest.mark.parametrize('extra', [
    dict(summary_fit='table'),
    dict(facet_by=['ds', 'x'], facet_by_bins=[2, 2]),
    dict(weights='x'),
    dict(type='hexbin+profile'),
], ids=['summary_fit', 'two-facet-columns', 'weights', 'other-pair'])
def test_CTL_F12_later_stages_still_refused_before_any_figure(extra):
    before = len(plt.get_fignums())
    with pytest.raises((ValueError, NotImplementedError)):
        DFDraw(DF).draw('y:x', **{**CALL_A, **extra})
    assert len(plt.get_fignums()) == before
