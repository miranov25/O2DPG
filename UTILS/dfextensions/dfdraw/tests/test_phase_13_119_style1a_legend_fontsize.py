"""PHASE_13_119_DF STYLE-1a - legend entry font size as a style setting.

Plain-language background
-------------------------
Seven legends that dfdraw draws itself have their entry font size fixed in
the code: 9 pt for the shared legend of faceted plots (sites A1-A5) and
8 pt for the summary-fit Figure (sites B1, B2).  STYLE-1a makes them two
style settings with the same defaults; the size is exact (Common Presentation
Policy v0.3, decision CP-D08 = A): STYLE-1a adds no new fitting, moving,
re-columning or room reservation for a legend.  The layout mechanisms that
already existed keep working as before and still react to the size they are
given (for example the shared-legend placement lowers the panels by the
measured legend height, and the facet composer reduces its columns when the
legend is wider than the Figure), so geometry can change with the size;
the legacy mechanisms are preserved, not the geometry:

* ``legend.facet_figure_fontsize`` (default 9)  - sites A1-A5;
* ``summary_fit.figure.legend_fontsize`` (default 8) - sites B1, B2.

Sites (dfdraw at e6b62dba):  A1 drawer.py:160 _scope_figure_legend;
A2 :1164 facet legend composer; A3 :9004 two-facet group/vector legend;
A4 :9031 two-facet statistics legend; A5 :9046 two-facet colour legend;
B1 _summary_fit.py:926 overlay legend (parameter names);
B2 _summary_fit.py:966 subplots legend (group identities).

Module version 0.5 (proposal v0.6, 2026-12-16).  Supported values: a finite
real number of points >= 1 (Matplotlib draws anything smaller at 1 pt, so a
smaller value would be stored but not drawn; it is refused by name).  On the
unchanged source (e6b62dba) 89 CTL pass, 119 RED fail and 7 KNOWN xfail
(215 tests).  On the unchanged source:
``test_CTL_*`` pass (they hold today and must keep holding);
``test_RED_*`` fail for the intended reason - the drawn size stays 9/8
or a bad value is not refused;
the ``xfail(strict=True)`` tests record known defects that STYLE-1a does
not fix (an unexpected pass needs a review, never a silent removal).

The fixture ``keys_registered`` adds the two keys to ``style.DEFAULT_STYLE``
for one test when they are missing (unchanged source) and restores
everything afterwards, so the real renderer is reached with the new value
and fails on the drawn artist, not on an unknown-key error.

The oracle is always the drawn legend found by its owner and labels
(``presentation_checks.find_legend``), read after ``fig.canvas.draw()``.

Tests whose expected numbers depend on the font (K4, K5, S23) run with the
font pinned to DejaVu Sans, which ships with every Matplotlib; their numbers
were measured on e6b62dba with Matplotlib 3.8.2, 3.10.8 and 3.11.2.
"""
import copy
import decimal
import fractions
import io
import re
import json
import math
import os
import subprocess
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

import dfextensions.dfdraw.style as style_module
from dfextensions.dfdraw.drawer import DFDraw
from dfextensions.dfdraw.style import get_style, get_style_value, load_style, save_style, set_style
from dfextensions.dfdraw.tests.presentation_checks import (
    drawn_legends, find_legend, legend_entry_sizes, legend_labels, outside_figure, overlapping_texts)

KEY_A = 'legend.facet_figure_fontsize'
KEY_B = 'summary_fit.figure.legend_fontsize'
DEFAULT = {KEY_A: 9, KEY_B: 8}
PRESETS = ('factory', 'publication', 'presentation', 'minimal')


# ---------------------------------------------------------------- fixtures --
@pytest.fixture(autouse=True)
def _clean_state():
    """Every test starts from the factory style and restores style, defaults, rc and Figures."""
    saved_current = copy.deepcopy(style_module._current_style)
    saved_default = copy.deepcopy(style_module.DEFAULT_STYLE)
    plt.close('all')
    with matplotlib.rc_context():
        set_style(None)
        try:
            yield
        finally:
            plt.close('all')
            style_module.DEFAULT_STYLE.clear()
            style_module.DEFAULT_STYLE.update(saved_default)
            style_module._current_style = saved_current


@pytest.fixture
def pinned_font():
    """Font-dependent numbers (K4, K5, S23) are measured with DejaVu Sans, which ships with
    Matplotlib; without the pin a system font (for example Inter) changes legend widths
    and heights by several pixels (review v0.5 C05)."""
    with matplotlib.rc_context({'font.family': 'DejaVu Sans'}):
        yield


@pytest.fixture
def keys_registered():
    """Make the two keys known for this test (only needed on the unchanged source)."""
    added = [k for k in DEFAULT if k not in style_module.DEFAULT_STYLE]
    for k in added:
        style_module.DEFAULT_STYLE[k] = DEFAULT[k]
    set_style(None)
    yield added
    # _clean_state restores DEFAULT_STYLE and the active style


# -------------------------------------------------------------------- data --
def _frame(seed=119, n=6000):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({'x': rng.uniform(0, 1, n), 'f': rng.uniform(0, 1, n), 'h': rng.uniform(0, 1, n),
                       'g': rng.integers(0, 3, n), 'c': rng.integers(0, 3, n).astype(float)})
    df['y'] = 2 * df.x + rng.normal(0, .3, n)
    df['z'] = df.y + 1
    df['gl'] = 'TPC_region_' + df.g.astype(str) + '_long_group_label'
    df['g2'] = df.g % 2
    df['k'] = rng.uniform(0, 1, n)
    df['cc'] = (df.x * 8).astype(int).astype(float)          # 8 colour values
    for i in range(1, 7):                                       # 6 vector branches
        df[f'v{i}'] = df.y + i
    return df


DF = _frame()
P = dict(type='profile', bins=8)
F1 = dict(facet_by='f', facet_by_bins=2)
F2 = dict(facet_by=['f', 'h'], facet_by_bins=[2, 2])
F32 = dict(facet_by=['f', 'h'], facet_by_bins=[3, 2])
DEDX = dict(P, group_by='g', group_by_bins=3, group_by_scope='global', stat_list=['mean', 'std'], legend='shared')

# site -> (role, expression, keywords, Figure index, owner kind, expected labels, route note)
SITES = {
    'A1': ('A', 'y:x', dict(P, stat_list=['mean', 'std'], **F1), 0, 'figure', ['mean', 'std'],
           '1 facet column, profile, stat_list'),
    'A2': ('A', 'y:x', dict(P, group_by='g', legend='shared', **F1), 0, 'figure', ['0', '1', '2'],
           '1 facet column, grouped profile'),
    'A3': ('A', '[y,z]:x', dict(P, **F2), 0, 'figure', ['y', 'z'], '2x2 facets, vector profile'),
    'A4': ('A', 'y:x', dict(P, stat_list=['mean', 'std'], **F32), 0, 'figure', ['mean', 'std'],
           '3x2 facets, statistics only'),
    'A5': ('A', 'y:x', dict(type='scatter', color='c', color_display='legend', **F2), 0, 'figure',
           ['c=0', 'c=1', 'c=2'], '2x2 facets, numeric colour legend'),
    'B1': ('B', 'y:x', dict(P, group_by='g', fit='pol1', summary_fit={'kind': 'figure', 'mode': 'overlay'}, **F1),
           1, 'axes', ['slope', 'intercept'], 'summary-fit Figure, overlay mode'),
    'B2': ('B', 'y:x', dict(P, group_by='g', fit='pol1', summary_fit={'kind': 'figure'}, **F1),
           1, 'figure', ['0', '1', '2'], 'summary-fit Figure, subplots mode'),
}


def _draw(expr, kw, df=DF):
    plt.close('all')
    result = DFDraw(df).draw(expr, **kw)
    return result, [plt.figure(n) for n in plt.get_fignums()]


def _site_legend(site):
    role, expr, kw, fig_index, owner, labels, _ = SITES[site]
    _, figs = _draw(expr, kw)
    fig = figs[fig_index]
    fig.canvas.draw()
    return fig, find_legend(fig, labels, owner=owner)


def _apply_state(state):
    set_style(None if state == 'factory' else state)


# ------------------------------------------- defaults are unchanged (CTL) --
@pytest.mark.parametrize('state', PRESETS)
@pytest.mark.parametrize('site', sorted(SITES))
def test_CTL_S01_default_entry_size_at_every_site(site, state):
    """Today and after STYLE-1a: 9 pt at A1-A5, 8 pt at B1-B2, in the factory style and all four presets."""
    _apply_state(state)
    _, legend = _site_legend(site)
    role = SITES[site][0]
    assert legend_entry_sizes(legend) == {float(DEFAULT[KEY_A if role == 'A' else KEY_B])}


def test_CTL_S02_fresh_process_defaults():
    """A fresh Python process (no set_style call at all) draws 9 pt at A2 and 8 pt at B2."""
    code = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "from dfextensions.dfdraw.tests import test_phase_13_119_style1a_legend_fontsize as T\n"
        "from dfextensions.dfdraw.tests.presentation_checks import find_legend, legend_entry_sizes\n"
        "out = {}\n"
        "for site in ('A2', 'B2'):\n"
        "    role, expr, kw, i, owner, labels, _ = T.SITES[site]\n"
        "    _, figs = T._draw(expr, kw); figs[i].canvas.draw()\n"
        "    out[site] = sorted(legend_entry_sizes(find_legend(figs[i], labels, owner=owner)))\n"
        "print(out)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), MPLBACKEND='Agg')
    run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == str({'A2': [9.0], 'B2': [8.0]})


# ---------------------------------------- the new settings are used (RED) --
@pytest.mark.parametrize('site', sorted(SITES))
def test_RED_S03_setting_is_used_at_every_site(site, keys_registered):
    """With Role A = 13 and Role B = 11 every site draws that size; its labels are unchanged."""
    set_style({KEY_A: 13, KEY_B: 11})
    fig, legend = _site_legend(site)
    role = SITES[site][0]
    assert legend_labels(legend) == SITES[site][5]
    assert legend_entry_sizes(legend) == {13.0 if role == 'A' else 11.0}, f'{site}: {SITES[site][6]}'


@pytest.mark.parametrize('role', ['A', 'B'])
def test_RED_S04_each_role_alone(role, keys_registered):
    """Changing one setting changes only its own sites; the other role keeps its default."""
    set_style({KEY_A: 13} if role == 'A' else {KEY_B: 11})
    for site, spec in SITES.items():
        _, legend = _site_legend(site)
        if spec[0] == role:
            want = 13.0 if role == 'A' else 11.0
        else:
            want = float(DEFAULT[KEY_A if spec[0] == 'A' else KEY_B])
        assert legend_entry_sizes(legend) == {want}, site


# ------------------------------------------ legends stay inside the Figure --
WIDTH_CASES = {
    # case -> (expression, keywords, expected labels or None = check the only Figure legend)
    'C9_dEdx_form': ('y:x', dict(DEDX, **F2), None),
    'C9L_dEdx_long_labels': ('y:x', dict(DEDX, group_by='gl', group_by_bins=None, **F2), None),
    'C3_A1_stat': SITES['A1'][1:3] + (None,),
    'C6_A4_3x2': SITES['A4'][1:3] + (None,),
    'C8_A5_colour': SITES['A5'][1:3] + (None,),
    'P22_gallery_page22_shape': ('[y,z]:x', dict(P, group_by='g2', group_by_scope='global', quantiles=[0.15, 0.5, 0.9],
                                                 quantile_mode='discrete', legend='shared', facet_labels='outer',
                                                 auto_title=False, min_entries=1, **F32), None),
    # cases that need fewer columns (narrow Figure, many entries) or more room above the panels (tall legend)
    'A1_narrow_figure': ('y:x', dict(P, stat_list=['mean', 'std'], figsize=(2.6, 3.0), **F1), None),
    'A4_narrow_figure': ('y:x', dict(P, stat_list=['mean', 'std'], figsize=(2.6, 4.0), **F32), None),
    'A5_eight_colours': ('y:x', dict(type='scatter', color='cc', color_display='legend', **F2), None),
    'A3_six_branches': ('[v1,v2,v3,v4,v5,v6]:x', dict(P, **F2), None),
    'A1_ten_entries': ('y:x', dict(P, group_by='cc', group_by_scope='global', stat_list=['mean', 'std'], **F1), None),
}


def _the_figure_legend(fig):
    legends = [lg for owner, lg in drawn_legends(fig) if owner == 'figure']
    assert len(legends) == 1, [legend_labels(lg) for lg in legends]
    return legends[0]


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='known defect, kept by CP-D08 = A (no legend fitting in STYLE-1a): the dE/dx-form '
                          'legend with long group names is wider than the Figure at the default 9 pt')
def test_KNOWN_K4_long_label_legend_inside_the_figure(pinned_font):
    expr, kw, _ = WIDTH_CASES['C9L_dEdx_long_labels']
    _, figs = _draw(expr, kw)
    assert outside_figure(figs[0], _the_figure_legend(figs[0])) == ''


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='known defect, kept by CP-D08 = A (no legend fitting in STYLE-1a): the 1-facet '
                          'legend with 8 groups and 2 statistics covers both panel titles at the default 9 pt '
                          'in a 10 x 3 inch Figure (DejaVu Sans: by 13 px)')
def test_KNOWN_K5_ten_entry_legend_covers_no_panel_title(pinned_font):
    """v0.6: pinned font and a 10 x 3 inch Figure.  In the default 10.7 x 4 inch Figure the
    overlap is 0.4 px with DejaVu Sans and 9 px with Inter, so the v0.5 form depended on the font."""
    expr, kw, _ = WIDTH_CASES['A1_ten_entries']
    _, figs = _draw(expr, dict(kw, figsize=(10, 3)))
    assert overlapping_texts(figs[0]) == []


@pytest.mark.parametrize('size', [13, 16])
@pytest.mark.parametrize('case', sorted(WIDTH_CASES))
def test_RED_S06_larger_size_is_drawn_exactly(case, size, keys_registered):
    """At 13 and 16 pt the Figure legend is drawn at exactly that size with all its entries.
    The size is exact (CP-D08 = A): whether the legend still fits is not part of STYLE-1a;
    the pictures show the cases where it does not (exact-size limitation)."""
    expr, kw, _ = WIDTH_CASES[case]
    _, figs = _draw(expr, kw)
    entries = len(_the_figure_legend(figs[0]).get_texts())
    set_style({KEY_A: size})
    _, figs = _draw(expr, kw)
    legend = _the_figure_legend(figs[0])
    assert legend_entry_sizes(legend) == {float(size)}
    assert len(legend.get_texts()) == entries


# legends that are not drawn by the composer and have no measured reservation:
# the column count is the old min(entries, 8) at every size (no column fitting)
OLD_COLUMN_RULE_CASES = ['A1_narrow_figure', 'A1_ten_entries', 'A3_six_branches', 'A4_narrow_figure',
                         'A5_eight_colours', 'C3_A1_stat', 'C6_A4_3x2', 'C8_A5_colour']


@pytest.mark.parametrize('size', [None, 13, 16])
@pytest.mark.parametrize('case', OLD_COLUMN_RULE_CASES)
def test_CTL_S06b_column_count_is_the_old_rule(case, size, keys_registered):
    """No column fitting (CP-D08 = A): at A1, A3, A4 and A5 the legend keeps min(entries, 8)
    columns at 9, 13 and 16 pt, also in a narrow Figure."""
    if size is not None:
        set_style({KEY_A: size})
    expr, kw, _ = WIDTH_CASES[case]
    _, figs = _draw(expr, kw)
    legend = _the_figure_legend(figs[0])
    assert legend._ncols == min(len(legend.get_texts()), 8)


@pytest.mark.parametrize('size', [13, 16])
@pytest.mark.parametrize('case', ['A1_ten_entries', 'A5_eight_colours'])
def test_CTL_S06c_no_room_is_reserved_for_a_larger_legend(case, size, keys_registered):
    """No new reservation (CP-D08 = A): on the 1-facet route (A1) and the two-facet colour route
    without legend= (A5) the panels are where they are at the default size, at 13 and 16 pt."""
    expr, kw, _ = WIDTH_CASES[case]
    _, figs = _draw(expr, kw)
    before = [tuple(np.round(ax.get_position().bounds, 6)) for ax in figs[0].axes if ax.get_visible()]
    set_style({KEY_A: size})
    _, figs = _draw(expr, kw)
    assert [tuple(np.round(ax.get_position().bounds, 6)) for ax in figs[0].axes if ax.get_visible()] == before


@pytest.mark.parametrize('labels', ['short', 'long'])
def test_RED_S07_summary_legend_larger_size_exact(labels, keys_registered):
    """B2 at 16 pt: drawn at exactly 16 with all group names, with the old column count
    min(groups, 6), also with long group names (no column fitting, CP-D08 = A)."""
    set_style({KEY_B: 16})
    expr, kw = SITES['B2'][1:3]
    if labels == 'long':
        kw = dict(kw, group_by='gl')
    _, figs = _draw(expr, kw)
    legend = _the_figure_legend(figs[1])
    assert legend_entry_sizes(legend) == {16.0}
    assert len(legend.get_texts()) == 3 and legend._ncols == min(3, 6)


# --------------------------------------------- other legends do not change --
def test_CTL_S08_other_legends_and_texts_unchanged(keys_registered):
    """Role A = 13 and Role B = 11 leave alone: the generic shared legend (follows legend.fontsize),
    a panel legend, the legend title at A3, tick labels and the fit-box text."""
    def snapshot():
        out = {}
        _, figs = _draw('y:x', dict(type='scatter', group_by='g', legend='shared', **F1))
        out['generic'] = legend_entry_sizes(_the_figure_legend(figs[0]))
        _, figs = _draw('y:x', dict(P, group_by='g'))
        out['panel'] = legend_entry_sizes(figs[0].axes[0].get_legend())
        _, figs = _draw('y:x', dict(DEDX, **F2))
        figs[0].canvas.draw()
        out['A3 title'] = _the_figure_legend(figs[0]).get_title().get_fontsize()
        out['ticks'] = sorted({t.get_fontsize() for ax in figs[0].axes for t in ax.get_xticklabels()})
        _, figs = _draw('y:x', dict(P, group_by='g', fit='pol1', **F1))
        figs[0].canvas.draw()
        out['fit text'] = sorted({t.get_fontsize() for ax in figs[0].axes for t in ax.texts})
        return out
    before = snapshot()
    set_style({KEY_A: 13, KEY_B: 11})
    after = snapshot()
    assert before['generic'] == {float(get_style_value('legend.fontsize'))}
    assert after == before


# -------------------------------------------- explicit per-call size at A2 --
@pytest.mark.parametrize('explicit', [11, 9, 'small'])
def test_CTL_S09_explicit_size_wins_at_A2(explicit, keys_registered):
    """legend={'fontsize': v} keeps today's meaning at A2, whatever Role A is."""
    kw = dict(P, group_by='g', legend={'mode': 'shared', 'fontsize': explicit}, **F1)
    _, figs = _draw('y:x', kw)
    want = legend_entry_sizes(find_legend(figs[0], ['0', '1', '2'], owner='figure'))
    set_style({KEY_A: 13})
    _, figs = _draw('y:x', kw)
    assert legend_entry_sizes(find_legend(figs[0], ['0', '1', '2'], owner='figure')) == want
    if explicit != 'small':
        assert want == {float(explicit)}


@pytest.mark.parametrize('explicit', [0, None])
def test_RED_S10_falsy_explicit_size_falls_back_to_the_setting(explicit, keys_registered):
    """A2 keeps its 'or': fontsize 0 or None means 'use the setting' (today: 9; after: Role A)."""
    set_style({KEY_A: 13})
    _, figs = _draw('y:x', dict(P, group_by='g', legend={'mode': 'shared', 'fontsize': explicit}, **F1))
    assert legend_entry_sizes(find_legend(figs[0], ['0', '1', '2'], owner='figure')) == {13.0}


IGNORED_EXPLICIT = {
    'A3': ('y:x', dict(DEDX, legend={'mode': 'shared', 'fontsize': 11}, **F2)),
    'A4': ('y:x', dict(P, stat_list=['mean', 'std'], legend={'mode': 'shared', 'fontsize': 11}, **F32)),
    'A5': ('y:x', dict(type='scatter', color='c', color_display='legend', legend={'mode': 'shared', 'fontsize': 11}, **F2)),
}


@pytest.mark.parametrize('site', sorted(IGNORED_EXPLICIT))
def test_RED_S11_ignored_explicit_size_still_uses_the_setting(site, keys_registered):
    """At A3-A5 the explicit size is ignored today (decision D-S1a-3: keep it ignored);
    the setting is the control there: Role A = 13 gives 13."""
    set_style({KEY_A: 13})
    expr, kw = IGNORED_EXPLICIT[site]
    _, figs = _draw(expr, kw)
    assert legend_entry_sizes(_the_figure_legend(figs[0])) == {13.0}


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='known defect, kept by decision D-S1a-3: the explicit legend fontsize is '
                                       'ignored at the two-facet sites A3-A5 (STYLE-1b candidate)')
@pytest.mark.parametrize('site', sorted(IGNORED_EXPLICIT))
def test_KNOWN_K1_explicit_size_honoured_at_two_facet_sites(site):
    expr, kw = IGNORED_EXPLICIT[site]
    _, figs = _draw(expr, kw)
    assert legend_entry_sizes(_the_figure_legend(figs[0])) == {11.0}


# ------------------------------------------------------------- validation --
HUGE = 10 ** 5000          # more digits than Python's int-to-text limit (4300): repr() raises
BAD = {
    'zero': 0, 'negative': -1, 'nan': float('nan'), 'inf': float('inf'), 'minus-inf': float('-inf'),
    'bool': True, 'numpy-bool': np.True_, 'string': '9', 'None': None,
    'too-large-for-float': 10 ** 400, 'underflow-to-zero': fractions.Fraction(1, 10 ** 400),
    # v0.6 (review v0.5 C01): below the supported minimum of 1 pt
    'below-1pt-half': 0.5, 'below-1pt-0.999': 0.999, 'below-1pt-fraction': fractions.Fraction(1, 2),
    # v0.6 (review v0.5 C02): number types that are not real numbers, and values whose repr() fails
    'decimal': decimal.Decimal('9'), 'decimal-negative': decimal.Decimal('-1'),
    'complex': complex(9, 0), 'complex-negative': complex(-1, 0),
    'huge-int': HUGE, 'huge-negative-int': -HUGE,
    'huge-fraction': fractions.Fraction(HUGE, 1), 'huge-negative-fraction': fractions.Fraction(-HUGE, 3),
}
BAD_VALUES = list(BAD.values())


@pytest.mark.parametrize('key', [KEY_A, KEY_B])
@pytest.mark.parametrize('bad', BAD_VALUES, ids=list(BAD))
def test_RED_S12_bad_value_refused_and_nothing_changes(key, bad, keys_registered):
    """A value that is not a finite real number of points >= 1 is refused before anything
    changes; the message names the key.  Also refused: a bool, a value too large for a float,
    a value below 1 pt (Matplotlib would draw it at 1 pt), a Decimal or complex number, and a
    number whose text form Python refuses to build (Common Presentation Policy CP-R03)."""
    before = copy.deepcopy(get_style())
    rc_before = matplotlib.rcParams['legend.fontsize']
    with pytest.raises(ValueError, match=key.replace('.', r'\.')):
        set_style({key: bad})
    assert get_style() == before
    assert matplotlib.rcParams['legend.fontsize'] == rc_before


@pytest.mark.parametrize('order', ['valid-first', 'bad-first'])
def test_RED_S13_mixed_valid_and_bad_changes_nothing(order, keys_registered):
    """A call that mixes a valid key (also an rc-mapped one) with a bad new key changes nothing."""
    pairs = [('legend.fontsize', 15), (KEY_A, 0)]
    patch = dict(pairs if order == 'valid-first' else pairs[::-1])
    before = copy.deepcopy(get_style())
    rc_before = matplotlib.rcParams['legend.fontsize']
    with pytest.raises(ValueError):
        set_style(patch)
    assert get_style() == before
    assert matplotlib.rcParams['legend.fontsize'] == rc_before


@pytest.mark.parametrize('good', [1, 9, 9.5, np.float64(13.0), np.int64(12)],
                         ids=['1', '9', '9.5', 'np.float64', 'np.int64'])
def test_CTL_S14_valid_values_accepted(good, keys_registered):
    """Accepted values keep their numeric value."""
    set_style({KEY_A: good, KEY_B: good})
    assert get_style_value(KEY_A) == good and get_style_value(KEY_B) == good


SAFE_MESSAGE_CASES = ['huge-int', 'huge-negative-int', 'huge-fraction', 'huge-negative-fraction', 'decimal',
                      'complex', 'below-1pt-half', 'string']


@pytest.mark.parametrize('key', [KEY_A, KEY_B])
@pytest.mark.parametrize('case', SAFE_MESSAGE_CASES)
def test_RED_S27_refusal_message_is_safe_and_short(key, case, keys_registered):
    """Review v0.5 C02: the refusal is a ValueError that names the key, the value's type and
    the reason, never prints the value itself (repr of a 5001-digit integer raises in Python
    >= 3.10.7), and stays short."""
    value = BAD[case]
    with pytest.raises(ValueError) as refused:
        set_style({key: value})
    message = str(refused.value)
    assert f"'{key}'" in message
    assert type(value).__name__ in message
    assert len(message) <= 200, message


@pytest.mark.parametrize('role', ['A', 'B'])
def test_RED_S28_one_point_is_the_smallest_size_and_is_drawn(role, keys_registered):
    """Review v0.5 C01: 1 pt is the smallest supported size; it is accepted and the legend is
    drawn at exactly 1.0 pt (role A at the composer site A2, role B at B2); 0.999 is refused."""
    key, site = (KEY_A, 'A2') if role == 'A' else (KEY_B, 'B2')
    with pytest.raises(ValueError, match=re.escape(key)):
        set_style({key: 0.999})
    set_style({key: 1})
    assert get_style_value(key) == 1
    _, legend = _site_legend(site)
    assert legend_entry_sizes(legend) == {1.0}


# ------------------------------------------------------------ persistence --
def _normalised(style):
    """Compare styles as JSON sees them (a tuple is saved as a list)."""
    return json.loads(json.dumps(style))


def test_CTL_S15_persistence_patch_reset_and_round_trip(tmp_path, keys_registered):
    set_style({KEY_A: 12, KEY_B: 7})
    path = tmp_path / 'custom.json'
    save_style(path)
    saved = json.loads(path.read_text())
    assert saved[KEY_A] == 12 and saved[KEY_B] == 7
    assert _normalised(get_style()) == saved
    set_style(None)
    assert get_style_value(KEY_A) == 9 and get_style_value(KEY_B) == 8
    load_style(path)
    assert get_style_value(KEY_A) == 12 and get_style_value(KEY_B) == 7
    set_style(get_style())
    assert get_style_value(KEY_A) == 12
    # an older style file without the keys is a patch: it keeps the active values
    old = {k: v for k, v in saved.items() if k not in DEFAULT}
    old_path = tmp_path / 'old.json'
    old_path.write_text(json.dumps(old))
    load_style(old_path)
    assert get_style_value(KEY_A) == 12 and get_style_value(KEY_B) == 7
    partial = tmp_path / 'partial.json'
    partial.write_text(json.dumps({'font.size': 11}))
    load_style(partial)
    assert get_style_value(KEY_A) == 12


# --------------------------------------------------------------- science --
def _same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, pd.DataFrame):
        return isinstance(b, pd.DataFrame) and a.equals(b)
    if isinstance(a, (np.ndarray, pd.Series)):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=np.asarray(a).dtype.kind in 'fc')
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if hasattr(a, 'figure') or isinstance(a, matplotlib.figure.Figure):
        return True                      # artists are compared by the render baseline, not here
    if callable(a) and callable(b):
        return True                      # a fit function is rebuilt per call; its parameters are compared
    return a == b


@pytest.mark.parametrize('case', ['dEdx_form', 'summary_fit'])
def test_CTL_S16_statistics_and_fit_results_unchanged(case, keys_registered):
    """The returned statistics and summary-fit results are identical at the defaults and at 13 / 11."""
    expr, kw = (('y:x', dict(DEDX, **F2)) if case == 'dEdx_form' else SITES['B2'][1:3])
    first, _ = _draw(expr, kw)
    set_style({KEY_A: 13, KEY_B: 11})
    second, _ = _draw(expr, kw)
    assert _same(first[2], second[2])


# ------------------------------------------------------------ the ADF door --
@pytest.mark.parametrize('lazy', [False, True])
def test_RED_S17_adf_draw_batch_follows_the_setting(lazy, keys_registered):
    """AliasDataFrame.draw_batch with the dE/dx call reaches A3 in both lazy modes: 9 by default, 13 when set."""
    adf_module = pytest.importorskip('dfextensions.AliasDataFrame')
    spec = {'dedx': dict(expr='y:x', **dict(DEDX, **F2))}
    for value in (None, 13):
        if value is not None:
            set_style({KEY_A: value})
        plt.close('all')
        adf_module.AliasDataFrame(DF.drop(columns=['gl'])).draw_batch(spec, lazy=lazy, verbose=False)
        fig = plt.figure(plt.get_fignums()[-1])
        assert legend_entry_sizes(_the_figure_legend(fig)) == {9.0 if value is None else 13.0}


# ------------------------------------------------- named negatives (today) --
@pytest.mark.parametrize('case', ['stat_list_with_three_facet_columns', 'same_true_with_facets',
                                  'faceted_overlay_with_group_by'])
def test_CTL_S18_refused_today_and_still_refused(case):
    calls = {
        'stat_list_with_three_facet_columns': ('y:x', dict(DEDX, facet_by=['f', 'h', 'k'], facet_by_bins=[2, 2, 2]), NotImplementedError),
        'same_true_with_facets': ('y:x', dict(P, group_by='g', same=True, **F1), ValueError),
        'faceted_overlay_with_group_by': ('y:x', dict(type='hist2d+profile', bins=8, group_by='g', **F1), NotImplementedError),
    }
    expr, kw, error = calls[case]
    with pytest.raises(error):
        DFDraw(DF).draw(expr, **kw)


THREE_FACETS = ('y:x', dict(P, group_by='g', facet_by=['f', 'h', 'k'], facet_by_bins=[2, 2, 2], legend='shared'))


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="known defect (not STYLE-1a): draw(save=...) with three facet columns "
                                       "raises AttributeError: 'list' object has no attribute 'savefig'")
def test_KNOWN_K2_native_save_with_three_facet_columns(tmp_path):
    expr, kw = THREE_FACETS
    DFDraw(DF).draw(expr, save=str(tmp_path / 'pages.png'), **kw)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='known defect (not STYLE-1a): with three facet columns the page title '
                                       '(third facet value) is covered by the shared legend')
def test_KNOWN_K3_page_title_not_covered_by_the_legend_with_three_facet_columns():
    expr, kw = THREE_FACETS
    _, figs = _draw(expr, kw)
    assert figs and all(overlapping_texts(fig) == [] for fig in figs)


# =============================================================================
# Review G4 findings G4-C01 to C06.  The CTL tests S22, S23, S25 (and S06b, S06c)
# pass on e6b62dba and fail on the G4 and v0.2 candidates, which added legend
# fitting; under CP-D08 = A they guard that no fitting comes back.  The RED tests
# S20, S21 and S26 fail on e6b62dba and pass on this candidate.
# =============================================================================

def _check_plain_number_and_saved(key, value, tmp_path):
    patch = {key: value}
    set_style(patch)
    stored = get_style_value(key)
    want_type = int if isinstance(value, (int, np.integer)) else float
    assert type(stored) is want_type and stored == value
    assert patch[key] is value                       # caller's dict untouched
    path = tmp_path / 'style.json'
    save_style(path)                                 # G4: TypeError for NumPy integers / Fraction
    set_style(None)
    load_style(path)
    assert get_style_value(key) == float(value)


@pytest.mark.parametrize('key', [KEY_A, KEY_B])
@pytest.mark.parametrize('value', [np.int64(13), np.float32(13.5), np.float64(13.25), fractions.Fraction(27, 2)],
                         ids=['numpy-int64', 'numpy-float32', 'numpy-float64', 'fraction'])
def test_RED_S20_accepted_value_is_a_plain_python_number_and_can_be_saved(key, value, tmp_path, keys_registered):
    """G4-C01 and CP-R03: an accepted NumPy number or Fraction is stored as a plain Python
    number - an integer as int, any other real as float - so save_style can write it;
    save -> reset -> load gives it back; the caller's dict is not changed."""
    _check_plain_number_and_saved(key, value, tmp_path)


@pytest.mark.parametrize('key', [KEY_A, KEY_B])
@pytest.mark.parametrize('value', [12, 9.5], ids=['int', 'float'])
def test_CTL_S20a_plain_python_number_is_kept_and_can_be_saved(key, value, tmp_path, keys_registered):
    """A plain Python int or float is stored as it is and can be saved (true on e6b62dba too;
    v0.5 labelled these four RED by mistake - review v0.5 C05)."""
    _check_plain_number_and_saved(key, value, tmp_path)


def test_RED_S21_keys_are_in_the_product_registry():
    """G4-C06: the two keys exist in dfdraw's own DEFAULT_STYLE (no test fixture), with the
    defaults 9 and 8, in the factory style and every preset, and can be set and saved."""
    assert style_module.DEFAULT_STYLE.get(KEY_A) == 9 and style_module.DEFAULT_STYLE.get(KEY_B) == 8
    assert type(style_module.DEFAULT_STYLE[KEY_A]) is int and type(style_module.DEFAULT_STYLE[KEY_B]) is int
    for state in PRESETS:
        _apply_state(state)
        assert get_style_value(KEY_A) == 9 and get_style_value(KEY_B) == 8
    set_style({KEY_A: 13, KEY_B: 11})
    assert get_style()[KEY_A] == 13 and get_style()[KEY_B] == 11
    set_style(None)
    assert get_style()[KEY_A] == 9


def _panel_tops(fig):
    return [ax.get_position().y1 for ax in fig.axes if ax.get_visible()]


@pytest.mark.parametrize('size', [None, 13, 16])
@pytest.mark.parametrize('case', ['A1_ten_entries', 'A5_eight_colours'])
def test_CTL_S22_explicit_figure_margins_are_kept(case, size, keys_registered):
    """G4-C02: with explicit figure_margins the panels keep the caller's top, also when the
    legend does not fit (then the existing PHASE_13_93 warning reports the lack of room).
    G4 moved the panels down (top 0.92 -> 0.73)."""
    if size is not None:
        set_style({KEY_A: size})
    expr, kw, _ = WIDTH_CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, figs = _draw(expr, dict(kw, figure_margins=(0.1, 0.95, 0.92, 0.1)))
    tops = _panel_tops(figs[0])
    assert max(tops) == pytest.approx(0.92, abs=1e-6)
    assert figs[0].subplotpars.top == pytest.approx(0.92, abs=1e-6)


@pytest.mark.parametrize('case,check', [
    ('dEdx_narrow_figure', 'five columns and the old panel top'),
    ('A5_short_figure', 'the old panel top'),
])
def test_CTL_S23_a_legend_that_already_fits_changes_nothing(case, check, pinned_font):
    """G4-C03: at the default size a legend that already lies inside the Figure keeps its columns
    and the panels keep their place.  Values on e6b62dba with DejaVu Sans: dEdx narrow 5 columns,
    panel top 0.8676 (Matplotlib 3.8.2 and 3.10.8) or 0.8674 (3.11.2); A5 short Figure panel top
    0.7233 (3.8.2, 3.10.8) or 0.7256 (3.11.2).  The tolerance 0.005 covers these versions and
    still catches G4 (4 columns, 0.8240; A5 0.6494)."""
    calls = {
        'dEdx_narrow_figure': ('y:x', dict(DEDX, figsize=(5.72, 6), **F2)),
        'A5_short_figure': ('y:x', dict(type='scatter', color='cc', color_display='legend', figsize=(8, 2), **F2)),
    }
    expr, kw = calls[case]
    _, figs = _draw(expr, kw)
    legend = _the_figure_legend(figs[0])
    assert outside_figure(figs[0], legend) == ''
    if case == 'dEdx_narrow_figure':
        assert legend._ncols == 5
        assert max(_panel_tops(figs[0])) == pytest.approx(0.8676, abs=5e-3), matplotlib.__version__
    else:
        assert max(_panel_tops(figs[0])) == pytest.approx(0.7233, abs=5e-3), matplotlib.__version__


_FULL_RENDERS_ON_E6B62DBA = {
    'A1_fits': (('y:x', dict(P, stat_list=['mean', 'std'], **F1)), 1),
    'A5_colours': (('y:x', dict(type='scatter', color='cc', color_display='legend', **F2)), 1),
    'A3_vector': (('[y,z]:x', dict(P, **F2)), 1),
    'dEdx_shared': (('y:x', dict(DEDX, **F2)), 2),
    'A2_composer': (('y:x', dict(P, group_by='g', legend='shared', **F1)), 3),
}


@pytest.mark.parametrize('case', sorted(_FULL_RENDERS_ON_E6B62DBA))
def test_CTL_S25_no_extra_full_render_when_the_legend_fits(case, monkeypatch):
    """G4-C05: a legend that fits costs no extra full render of the Figure; draw() renders
    as often as on e6b62dba (G4: one extra render on A1, A5 and A3 - twice the time for a
    large scatter)."""
    count = {'n': 0}
    original = FigureCanvasAgg.draw

    def counting(self, *a, **k):
        count['n'] += 1
        return original(self, *a, **k)
    monkeypatch.setattr(FigureCanvasAgg, 'draw', counting)
    (expr, kw), expected = _FULL_RENDERS_ON_E6B62DBA[case]
    _draw(expr, kw)
    assert count['n'] == expected


def _legend_text_sizes_in_svg(svg, labels):
    """Font sizes written in the SVG for each legend label (SVG text kept as text)."""
    sizes = set()
    for label in labels:
        # Matplotlib >= 3.9 writes 'font-size: 13px; ...', older versions 'font: 13px ...'
        found = re.findall(r'<text[^>]*style="font(?:-size)?: ([0-9.]+)px[^"]*"[^>]*>%s</text>'
                           % re.escape(label), svg)
        assert found, f'label {label!r} not written as text'
        sizes.update(float(v) for v in found)
    return sizes


def _saved_figure(role, fmt, size, tmp_path):
    """Draw role A (dE/dx-form shared legend, written by dfdraw's own save=) or role B (the
    summary-fit Figure, written by Figure.savefig as draw_figures(save_dir=...) does) and return
    the file content and the drawn legend."""
    if size is not None:
        set_style({KEY_A: size} if role == 'A' else {KEY_B: size})
    path = tmp_path / f'{role}_{size}.{fmt}'
    rc = {'svg.fonttype': 'none', 'pdf.compression': 0, 'pdf.fonttype': 42}
    with matplotlib.rc_context(rc):
        if role == 'A':
            _, figs = _draw('y:x', dict(DEDX, save=str(path), **F2))
            fig = figs[0]
            legend = _the_figure_legend(fig)
        else:
            _, figs = _draw(*SITES['B2'][1:3])
            fig = figs[1]
            legend = find_legend(fig, SITES['B2'][5], owner='figure')
            fig.savefig(path, dpi=get_style_value('figure.dpi', 100), bbox_inches='tight')
        content = path.read_bytes()
        again = io.BytesIO()
        fig.savefig(again, format=fmt, dpi=get_style_value('figure.dpi', 100), bbox_inches='tight')
    return content, again.getvalue(), legend


@pytest.mark.parametrize('fmt', ['png', 'svg', 'pdf'])
@pytest.mark.parametrize('role', ['A', 'B'])
def test_RED_S26_saved_file_carries_the_setting(role, fmt, tmp_path, keys_registered):
    """Review v0.5 C05: the written file itself carries the setting (13 pt), for both roles.
    SVG: every legend label is written with font-size 13 (9 or 8 at the default).
    PDF: the text operators select a 13 pt font (none at the default).
    PNG: the file is byte-identical to the returned Figure saved again with the same
    arguments, and that Figure's legend is drawn at 13 pt; the default PNG differs."""
    default, _, default_legend = _saved_figure(role, fmt, None, tmp_path)
    content, again, legend = _saved_figure(role, fmt, 13, tmp_path)
    assert legend_entry_sizes(legend) == {13.0}
    labels = legend_labels(legend)
    if fmt == 'svg':
        assert _legend_text_sizes_in_svg(content.decode(), labels) == {13.0}
        assert _legend_text_sizes_in_svg(default.decode(), labels) == {9.0 if role == 'A' else 8.0}
    elif fmt == 'pdf':
        assert len(re.findall(rb'/F\d+ 13 Tf', content)) >= len(labels)
        assert re.findall(rb'/F\d+ 13 Tf', default) == []
    else:
        assert content == again
        assert content != default
