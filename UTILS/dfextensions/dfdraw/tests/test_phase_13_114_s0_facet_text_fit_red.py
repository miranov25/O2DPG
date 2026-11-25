"""PHASE_13_114_DF S0 - long facet titles and axis labels: failing (RED) tests and controls.

Plain-language background
-------------------------
With long expressions a faceted plot draws texts that are longer than their
space: panel titles run into each other, per-panel y labels run off the
Figure.  PHASE_13_114 (proposal v0.3, accepted 2026-11-23 with the binding
comments B114-01..07 of the consolidated review) fits every text dfdraw writes
itself: wrap first, then shrink, shortening only as an opt-in last step, all
set by the style keys ``text_fit.*``.  No character, number or data geometry
changes.  This module pins the defects on the start code (tag
PHASE_13_114_DF_BEGIN; dfdraw source equal to 39232a87 = PHASE_13_113_DF_END)
before any product code is changed.

* ``test_RED_*``: failed on the start code (S0, 2026-11-23: 42 RED tests,
  marked ``xfail(strict=True)``).  S1 (2026-11-23) removed every marker; the
  names are kept so the S0 evidence log can be matched.
* ``test_CTL_*``: behaviour that must not change; they passed on the start
  code and pass after S1.
* ``test_S1_*``: added with S1 for rules S1 introduced (break before a sign,
  shortening refused when texts would read the same, the routes that cannot
  fit and must warn, the open decision F-12).
* ``test_S1b_*``: added with S1b (2026-11-24) for the findings of the
  consolidated S1 review (GPT38, 2026-11-24): C01 the warning must name every
  text that does not fit, also two Figure texts with the same kind of problem;
  C02 no automatic text lies on a tick label or a legend; C04 a title object
  that is reused with a new text forgets the old full text.  C05: the route
  ``selection-vector-overlay`` is drawn 24 inches wide (was 16).  On this
  route the panel width does not grow with the Figure width (start code too:
  365 px at 16 inches, 48 px at 17, 385 px at 22 on Matplotlib 3.8.2), so 16
  inches was a lucky size; at 24 inches the panels are 519-582 px wide on
  Matplotlib 3.8.2, 3.10.8 and 3.11.2.  The panel-width defect itself is
  left to the layout phase.

S1 changes to the S0 tests (each explained in the S1 CRR):

* the route list is split: ``FIT_ROUTES`` must fit; ``WARN_ROUTES`` cannot fit
  at their size (names without any break point longer than the panel at
  7 pt, or a shared title placed below a 4-inch-high Figure by the margins)
  and must give the one PHASE_13_114 warning instead;
* the shortening test uses names whose distinguishing part is at the end
  (shortening keeps the start and the end) and a Figure where wrapping and
  shrinking are not enough;
* the overflow warning starts with ``PHASE_13_114:``; the B1 warning
  starts with ``PHASE_13_114 (B1)``.

Shorthand used in the test names:

* T-n    test n of proposal v0.3 section 5.
* B1     ``shared_ylabel=True`` labels every vector panel with the first
         expression (a wrong label).
* B114-n binding comment n of the consolidated v0.3 review (GPT38, 2026-11-23).
* AD-n   Architect decision n of proposal v0.3 section 1.

The new warning of S1 starts with ``PHASE_13_114``; the tests look for that
prefix.  The full original text of a fitted text is kept on the text object
as ``_dfdraw_full_text``.

Seat: Fable5.1_5:draw-coder (PHASE_13_114 coder), 2026-11-23.
"""
import copy
import math
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import dfextensions.dfdraw.drawer as drawer_module
from dfextensions.dfdraw.drawer import DFDraw
from dfextensions.dfdraw.style import get_style_value, set_style


def RED(item, stage='S1'):
    return pytest.mark.xfail(strict=True, reason=f'PHASE_13_114 {item}: RED until {stage}')


@pytest.fixture(autouse=True)
def _clean():
    """Every test starts from the dfdraw default style (so its result does not
    depend on the tests that ran before it in the same process) and ends with
    the dfdraw style and Matplotlib settings it found, so this module cannot
    change the tests that run after it."""
    import dfextensions.dfdraw.style as style_module
    saved = copy.deepcopy(style_module._current_style)
    plt.close('all')
    with matplotlib.rc_context():
        set_style(None)
        yield
        plt.close('all')
    style_module._current_style = saved


# --------------------------------------------------------------------------
# data: the bug report's columns (synthetic values), and helpers
# --------------------------------------------------------------------------
NAME = 'qTotExpR{}_TaylorV3FitFull_v2'
E = [f'{NAME.format(i)}/{NAME.format(i)}_ADF-1' for i in range(4)]
LONG_VECTOR = '[' + ','.join(E) + ']:mdEdx1_V3'
LONG_SCALAR = E[0] + ':mdEdx1_V3'
CAT = 'very_long_category_name_for_the_detector_region_'
CAT2 = 'detector_region_TaylorV3FitFull_'
ROWS = 'longvariable_for_rows_TaylorV3FitFull_v2'
COLS = 'longvariable_for_cols_TaylorV3FitFull_v2'
ROWS_MODERATE = 'rows_TaylorV3'
COLS_MODERATE = 'cols_TaylorV3'
SELECTION = ' & '.join(f'({NAME.format(i)}>0.5)' for i in range(4)) + ' & (mdEdx1_V3>0.05)'



def _rc_points(key):
    """The starting size of an automatic panel text: the Matplotlib setting
    the active dfdraw style wrote (panel title: axes.titlesize; panel x and y
    labels: axes.labelsize).  Read at call time, because set_style changes it."""
    from matplotlib.font_manager import FontProperties
    return FontProperties(size=plt.rcParams[key]).get_size_in_points()


def TITLE_PT():
    return _rc_points('axes.titlesize')


def LABEL_PT():
    return _rc_points('axes.labelsize')


def _make_frame(n=20000, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({'mdEdx1_V3': rng.uniform(0.0, 1.4, n)})
    for i in range(4):
        a = 1.0 + 0.1 * rng.normal(size=n)
        df[NAME.format(i) + '_ADF'] = a
        df[NAME.format(i)] = a * (1.0 + 1e-3 * rng.normal(size=n))
    df['cat'] = np.array([CAT + s for s in ('inner_A', 'inner_C', 'outer_A')])[rng.integers(0, 3, n)]
    df['cat2'] = np.array([CAT2 + s for s in ('inner_A', 'inner_C', 'outer_A')])[rng.integers(0, 3, n)]
    df[ROWS] = rng.uniform(0.0, 1.0, n)
    df[COLS] = rng.uniform(0.0, 1.0, n)
    df[ROWS_MODERATE] = df[ROWS]
    df[COLS_MODERATE] = df[COLS]
    df['d3'] = rng.integers(0, 2, n)
    df['x'] = rng.uniform(0.0, 1.0, n)
    df['y1'] = rng.normal(size=n)
    df['y2'] = rng.normal(size=n)
    return df


_FRAME = None


def _frame():
    global _FRAME
    if _FRAME is None:
        _FRAME = _make_frame()
    return _FRAME


def _draw(expr, **kw):
    """Draw and return (Figures made by the call, PHASE warnings)."""
    before = set(plt.get_fignums())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        DFDraw(_frame()).draw(expr, **kw)
    figs = [plt.figure(k) for k in plt.get_fignums() if k not in before]
    return figs, [str(w.message) for w in caught if 'PHASE_13_' in str(w.message)]


def _new_warnings(messages):
    """The S1 overflow warnings (not the separate B1 warning)."""
    return [m for m in messages if m.startswith('PHASE_13_114:')]


def _panels(fig):
    return [ax for ax in fig.axes
            if ax.get_visible() and ax.has_data() and ax.get_label() != '<colorbar>']


def _plain(text):
    """The text without the line breaks a fit inserted (spaces are kept)."""
    return text.get_text().replace('\n', '')


def _problems(fig):
    """Every automatic panel text that is longer than its panel, any text off
    the Figure, and any two texts that overlap (legends and tick labels are
    not checked).  Tolerance 1 pixel."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    items = []
    for k, ax in enumerate(_panels(fig)):
        frame = ax.get_window_extent(r)
        for role, text, limit, along in (('title', ax.title, frame.width, 'x'),
                                         ('ylabel', ax.yaxis.label, frame.height, 'y'),
                                         ('xlabel', ax.xaxis.label, frame.width, 'x')):
            if text.get_text():
                box = text.get_window_extent(r)
                size = box.width if along == 'x' else box.height
                items.append((f'{role} of panel {k}', box, size > limit + 1.0))
    for j, text in enumerate(fig.texts):
        if text.get_visible() and text.get_text():
            items.append((f'Figure text {j}', text.get_window_extent(r), False))
    found = []
    for name, box, too_long in items:
        if too_long:
            found.append(f'{name} is longer than its panel')
        if box.x0 < -1 or box.x1 > width + 1 or box.y0 < -1 or box.y1 > height + 1:
            found.append(f'{name} is off the Figure')
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if (min(a.x1, b.x1) - max(a.x0, b.x0) > 1.0
                    and min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0):
                found.append(f'{items[i][0]} overlaps {items[j][0]}')
    # a per-panel y label must not reach into another panel (sideways growth)
    for k, ax in enumerate(_panels(fig)):
        label = ax.yaxis.label
        if not label.get_text():
            continue
        box = label.get_window_extent(r)
        for m, other in enumerate(_panels(fig)):
            if other is not ax and box.overlaps(other.get_window_extent(r)):
                found.append(f'ylabel of panel {k} reaches panel {m}')
    return found


# --------------------------------------------------------------------------
# T1/T2/T3 and B114-02: every faceted route fits its automatic texts
# --------------------------------------------------------------------------
FIT_ROUTES = {
    'vector-profile-default': (LONG_VECTOR, dict(type='profile', facet_by='vector', bins=20,
                                                 auto_title=True)),
    'vector-profile-shared_xlabel-off': (LONG_VECTOR, dict(type='profile', facet_by='vector',
                                                           bins=20, shared_xlabel=False)),
    'vector-profile-shared_ylabel': (LONG_VECTOR, dict(type='profile', facet_by='vector',
                                                       bins=20, shared_ylabel=True)),
    'vector-profile-outer-headings': (LONG_VECTOR, dict(type='profile', facet_by='vector',
                                                        bins=20, facet_labels='outer')),
    'vector-hist': ('[' + ','.join(E) + ']', dict(type='hist', facet_by='vector', bins=30)),
    'column-profile': (LONG_SCALAR, dict(type='profile', facet_by='cat', bins=20)),
    'column-scatter': (LONG_SCALAR, dict(type='scatter', facet_by='cat', sample=3000)),
    # hist2d panels are narrowed by their colour bars and take no figsize:
    # category values that need about 9 pt instead of 14 pt
    'column-hist2d': (LONG_SCALAR, dict(type='hist2d', facet_by='cat2', bins=20)),
    '2d-profile-moderate-names': (LONG_SCALAR, dict(type='profile', bins=20,
                                                    facet_by=[ROWS_MODERATE, COLS_MODERATE],
                                                    facet_by_bins=[2, 2])),
    '2d-profile-long-names-12x8': (LONG_SCALAR, dict(type='profile', bins=20,
                                                     facet_by=[ROWS, COLS], facet_by_bins=[2, 2],
                                                     figsize=(12, 8))),
    '2d-outer-headings': (LONG_SCALAR, dict(type='profile', bins=20, facet_by=[ROWS, COLS],
                                            facet_by_bins=[2, 2], facet_labels='outer')),
    '3d-profile-moderate-names': (LONG_SCALAR, dict(
        type='profile', bins=20, facet_by=[ROWS_MODERATE, COLS_MODERATE, 'd3'],
        facet_by_bins=[2, 2, None])),
    # S1b C05: 24 inches wide (16 was a lucky size, see the module docstring)
    'selection-vector-overlay-24x5': (LONG_SCALAR, dict(
        type='profile', bins=20, facet_by='cat', vector_compose='outer', figsize=(24, 5),
        selection_vector=[f'{NAME.format(0)}>1', f'{NAME.format(0)}<=1'])),
    'normalize-facet': (LONG_SCALAR, dict(
        type='profile', bins=20, normalize='delta', facet_by='cat',
        selection_vector=[f'{NAME.format(0)}>1', f'{NAME.format(0)}<=1'])),
    'normalize-facet-auto-title-long-selection': (LONG_SCALAR, dict(
        type='profile', bins=20, normalize='delta', facet_by='cat', auto_title=True,
        selection=SELECTION,
        selection_vector=[f'{NAME.format(0)}>1', f'{NAME.format(0)}<=1'])),
}

# Cannot fit at this size: the names have no break point and are longer than
# the panel at 7 pt (8 x 6 inch 2-D Figure; 3-D Figures take no figsize); the
# margins put the shared x title below a 4-inch-high Figure; the bug report's
# call with a long selection: the whole selection makes the Figure title three
# lines high, and the y labels no longer fit the lower panels even at 7 pt.
WARN_ROUTES = {
    'auto-title-long-selection': (LONG_VECTOR, dict(type='profile', facet_by='vector', bins=20,
                                                    auto_title=True, selection=SELECTION)),
    'auto-title-long-selection-shared_xlabel-off': (LONG_VECTOR, dict(
        type='profile', facet_by='vector', bins=20, auto_title=True, selection=SELECTION,
        shared_xlabel=False)),
    '2d-profile-long-names-default-size': (LONG_SCALAR, dict(
        type='profile', bins=20, facet_by=[ROWS, COLS], facet_by_bins=[2, 2])),
    '3d-profile-long-names': (LONG_SCALAR, dict(
        type='profile', bins=20, facet_by=[ROWS, COLS, 'd3'], facet_by_bins=[2, 2, None])),
    'selection-vector-overlay-16x4-margins': (LONG_SCALAR, dict(
        type='profile', bins=20, facet_by='cat', vector_compose='outer',
        selection_vector=[f'{NAME.format(0)}>1', f'{NAME.format(0)}<=1'])),
}
ROUTES = dict(FIT_ROUTES, **WARN_ROUTES)


@pytest.mark.parametrize('route', list(FIT_ROUTES))
def test_RED_T1_T2_every_route_fits_its_automatic_texts(route):
    expr, kw = FIT_ROUTES[route]
    figs, messages = _draw(expr, **kw)
    problems = [p for fig in figs for p in _problems(fig)]
    assert problems == [], problems
    assert _new_warnings(messages) == [], messages


@pytest.mark.parametrize('route', list(WARN_ROUTES))
def test_S1_T13_route_that_cannot_fit_warns_once_per_figure(route):
    expr, kw = WARN_ROUTES[route]
    figs, messages = _draw(expr, **kw)
    with_problems = [fig for fig in figs if _problems(fig)]
    assert with_problems, 'this route was expected not to fit'
    assert len(_new_warnings(messages)) == len(with_problems), messages


def test_CTL_T1_short_route_has_no_problem():
    """The quantile facets have short titles: nothing to fit, now and after S1."""
    figs, _ = _draw(LONG_SCALAR, type='profile', bins=20, quantiles=[0.1, 0.5, 0.9],
                    quantile_mode='discrete', facet_by='quantiles')
    assert [p for fig in figs for p in _problems(fig)] == []


@pytest.mark.parametrize('figsize', [(16, 8), (4, 3)], ids=['bug-report-size', 'tiny'])
def test_RED_T13_warning_exactly_when_a_text_does_not_fit(figsize):
    figs, messages = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20,
                           figsize=figsize)
    problems = _problems(figs[0])
    new = _new_warnings(messages)
    if problems:
        assert len(new) == 1, new
        assert E[0] in new[0] or f'vector={E[0]}' in new[0], new[0]
    else:
        assert new == [], new
    if figsize == (4, 3):
        assert problems and new, 'a 4 x 3 inch Figure cannot hold these texts at 7 pt'


def test_CTL_T13_no_new_warning_for_short_texts():
    _, messages = _draw('[y1,y2]:x', type='profile', facet_by='vector', bins=5)
    assert _new_warnings(messages) == []


# --------------------------------------------------------------------------
# T4 / B114-04: no character lost; the full original text is kept
# --------------------------------------------------------------------------
def test_RED_T4_wrap_keeps_the_space_at_the_break():
    original = 'alpha beta gamma delta epsilon'
    wrapped = drawer_module._wrap_text_line(original, 2)
    assert '\n' in wrapped and wrapped.replace('\n', '') == original, repr(wrapped)


def test_RED_T4_fit_keeps_existing_breaks_and_the_full_text():
    original = 'alpha beta gamma delta epsilon\nzeta eta theta iota kappa lambda mu'
    fig = plt.figure(figsize=(4, 3))
    text = fig.text(0.5, 0.5, original, fontsize=12, ha='center')
    fig.canvas.draw()
    drawer_module._fit_text_to_extent(text, fig.canvas.get_renderer(), 120.0, 'x')
    shown = text.get_text().split('\n')
    for line in original.split('\n'):       # every original line = consecutive shown lines
        joined = ''
        while shown and len(joined) < len(line):
            joined += shown.pop(0)
        assert joined == line, (line, text.get_text())
    assert not shown
    assert getattr(text, '_dfdraw_full_text', None) == original


def test_RED_T4_panel_texts_keep_their_full_text():
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20)
    for k, ax in enumerate(_panels(figs[0])):
        assert getattr(ax.title, '_dfdraw_full_text', None) == f'vector={E[k]}'
        assert getattr(ax.yaxis.label, '_dfdraw_full_text', None) == f'<{E[k]}>'
        assert _plain(ax.title) == f'vector={E[k]}'
        assert _plain(ax.yaxis.label) == f'<{E[k]}>'


def test_RED_T8_no_short_fragment():
    wrapped = drawer_module._wrap_text_line(f'<{E[0]}>', 3)
    assert wrapped is None or min(len(p) for p in wrapped.split('\n')) >= 3, repr(wrapped)


def test_S1_T8_break_before_a_sign_instead_of_a_short_line():
    wrapped = drawer_module._wrap_text_line(f'<{E[0]}>', 3)
    assert wrapped.split('\n')[-1] == '-1>', repr(wrapped)
    assert wrapped.replace('\n', '') == f'<{E[0]}>'


@pytest.mark.parametrize('line', ['name=(-0.00088, 0.5]', 'a=1e-5, b=-2, c=(+3)'])
def test_S1_T8_no_break_inside_a_signed_number(line):
    wrapped = drawer_module._wrap_text_line(line, 2)
    assert wrapped is not None and wrapped.replace('\n', '') == line
    first = wrapped.split('\n')[0]
    assert not first.endswith(('(-', '=-', 'e-', '(+', ' -')), repr(wrapped)
    assert not wrapped.split('\n')[1].startswith(' '), repr(wrapped)


def test_CTL_T8_mathtext_is_never_split():
    fig = plt.figure(figsize=(4, 3))
    text = fig.text(0.5, 0.5, r'$\alpha_{1}+\beta_{2}+\gamma_{3}+\delta_{4}+\epsilon_{5}$',
                    fontsize=12, ha='center')
    fig.canvas.draw()
    drawer_module._fit_text_to_extent(text, fig.canvas.get_renderer(), 60.0, 'x')
    assert '\n' not in text.get_text()


# --------------------------------------------------------------------------
# style keys: defaults, order, off, shortening, validation (T5, T6, T9, T10)
# --------------------------------------------------------------------------
def test_RED_style_defaults():
    assert tuple(get_style_value('text_fit.strategy')) == ('wrap', 'shrink')
    assert get_style_value('text_fit.min_fontsize') == 7.0
    assert get_style_value('text_fit.max_lines') == 3
    assert get_style_value('text_fit.break_chars') == '/*+-, '
    assert get_style_value('text_fit.min_fragment_chars') == 3


def test_RED_T5_default_wrap_keeps_the_title_size():
    """A Figure wide enough for the titles on two lines at the starting size
    (the default style starts panel titles at 14 pt)."""
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20, figsize=(22, 8))
    for ax in _panels(figs[0]):
        assert '\n' in ax.title.get_text()
        assert ax.title.get_fontsize() == TITLE_PT()


def test_RED_T5_shrink_only_gives_one_line():
    set_style({'text_fit.strategy': ('shrink',)})
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20)
    fig = figs[0]
    for ax in _panels(fig):
        assert '\n' not in ax.title.get_text()
        assert ax.title.get_fontsize() < TITLE_PT()
    assert not [p for p in _problems(fig) if p.startswith('title')]


def test_RED_T5_wrap_only_never_shrinks():
    set_style({'text_fit.strategy': ('wrap',)})
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20)
    for ax in _panels(figs[0]):
        assert '\n' in ax.title.get_text()
        assert ax.title.get_fontsize() == TITLE_PT()
        assert ax.yaxis.label.get_fontsize() == LABEL_PT()


def test_RED_T6_strategy_off_gives_the_start_code_panel_texts():
    set_style({'text_fit.strategy': ()})
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20)
    for k, ax in enumerate(_panels(figs[0])):
        assert ax.title.get_text() == f'vector={E[k]}'
        assert ax.title.get_fontsize() == TITLE_PT()
        assert ax.yaxis.label.get_text() == f'<{E[k]}>'
        assert ax.yaxis.label.get_fontsize() == LABEL_PT()


def test_RED_T9_shorten_last_step():
    """The category names differ at their end; a 9 x 4 inch Figure cannot hold
    them by wrapping (no break point) and shrinking; shortening keeps the
    start and the end, the texts stay distinct, no warning remains."""
    originals = {f'cat={CAT}{s}' for s in ('inner_A', 'inner_C', 'outer_A')}
    plain, _ = _draw(LONG_SCALAR, type='profile', facet_by='cat', bins=20, figsize=(9, 4))
    assert _problems(plain[0]), 'without shortening these titles must not fit'
    plt.close('all')
    set_style({'text_fit.strategy': ('wrap', 'shrink', 'shorten')})
    figs, messages = _draw(LONG_SCALAR, type='profile', facet_by='cat', bins=20,
                           figsize=(9, 4))
    titles = [ax.title for ax in _panels(figs[0])]
    assert all('\u2026' in t.get_text() for t in titles), [t.get_text() for t in titles]
    assert {t._dfdraw_full_text for t in titles} == originals
    for t in titles:
        head, _, tail = _plain(t).partition('\u2026')
        assert t._dfdraw_full_text.startswith(head) and t._dfdraw_full_text.endswith(tail)
        assert len(head) >= 3 and len(tail) >= 3
    assert len({t.get_text() for t in titles}) == len(titles)
    assert _problems(figs[0]) == [] and _new_warnings(messages) == []


def test_S1_T9_shortening_refused_when_texts_would_read_the_same():
    """The vector expressions differ near their start ('R0'..'R3'); in a
    4 x 3 inch Figure shortened texts would read the same, so they are not
    shortened and the warning names them."""
    set_style({'text_fit.strategy': ('wrap', 'shrink', 'shorten')})
    figs, messages = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20,
                           figsize=(4, 3))
    titles = [ax.title.get_text() for ax in _panels(figs[0])]
    assert len(set(titles)) == len(titles), titles
    assert len(_new_warnings(messages)) == 1


def test_CTL_T9_no_shortening_by_default():
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20, figsize=(6, 4))
    for ax in _panels(figs[0]):
        assert '…' not in ax.title.get_text() and '...' not in ax.title.get_text()


BAD_STYLE = {
    'shorten-not-last': ('text_fit.strategy', ('shorten', 'wrap')),
    'unknown-step': ('text_fit.strategy', ('wrap', 'squeeze')),
    'duplicate-step': ('text_fit.strategy', ('wrap', 'wrap')),
    'strategy-a-string': ('text_fit.strategy', 'wrap'),
    'min-font-zero': ('text_fit.min_fontsize', 0.0),
    'min-font-nan': ('text_fit.min_fontsize', float('nan')),
    'min-font-bool': ('text_fit.min_fontsize', True),
    'lines-zero': ('text_fit.max_lines', 0),
    'lines-float': ('text_fit.max_lines', 2.5),
    'lines-bool': ('text_fit.max_lines', True),
    'break-chars-empty': ('text_fit.break_chars', ''),
    'break-chars-not-text': ('text_fit.break_chars', 5),
    'fragment-zero': ('text_fit.min_fragment_chars', 0),
    'fragment-bool': ('text_fit.min_fragment_chars', True),
}


@pytest.mark.parametrize('case', list(BAD_STYLE))
def test_RED_T10_invalid_style_value_refused(case):
    key, value = BAD_STYLE[case]
    with pytest.raises(ValueError) as error:
        set_style({key: value})
    message = str(error.value)
    assert key in message and 'Unknown style key' not in message, message


# --------------------------------------------------------------------------
# B1: shared_ylabel=True with different panel labels
# --------------------------------------------------------------------------
def test_RED_B1_shared_ylabel_true_keeps_distinct_labels():
    figs, messages = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20,
                           shared_ylabel=True)
    fig = figs[0]
    assert [_plain(ax.yaxis.label) for ax in _panels(fig)] == [f'<{e}>' for e in E]
    assert not any(E[0] in t.get_text().replace('\n', '') for t in fig.texts)
    assert any('shared_ylabel' in m for m in messages), messages


def test_S1_B1_shared_xlabel_true_keeps_distinct_histogram_labels():
    figs, messages = _draw('[' + ','.join(E) + ']', type='hist', facet_by='vector', bins=30,
                           shared_xlabel=True)
    labels = [_plain(ax.xaxis.label) for ax in _panels(figs[0])]
    assert len(set(labels)) == 4 and all(label for label in labels), labels
    assert any(m.startswith('PHASE_13_114 (B1)') and 'shared_xlabel' in m for m in messages)


def test_CTL_B1_shared_ylabel_true_with_equal_labels_is_shared():
    figs, _ = _draw(LONG_SCALAR, type='profile', facet_by='cat', bins=20, shared_ylabel=True)
    fig = figs[0]
    assert all(ax.get_ylabel() == '' for ax in _panels(fig))
    assert any(t.get_text().replace('\n', '') == f'<{E[0]}>' for t in fig.texts)


def test_CTL_B1_shared_ylabel_string_is_the_callers():
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20,
                    shared_ylabel='relative difference')
    fig = figs[0]
    assert all(ax.get_ylabel() == '' for ax in _panels(fig))
    assert any(t.get_text() == 'relative difference' for t in fig.texts)


def test_S1_T6_strategy_off_also_leaves_the_shared_titles_unfitted():
    set_style({'text_fit.strategy': ()})
    figs, _ = _draw(LONG_SCALAR, type='profile', facet_by='cat', bins=20, shared_ylabel=True)
    shared = [t for t in figs[0].texts if t.get_text().replace('\n', '') == f'<{E[0]}>']
    assert shared and '\n' not in shared[0].get_text()


# --------------------------------------------------------------------------
# B114-06: the automatic title of a faceted plot is not shortened by default
# --------------------------------------------------------------------------
@pytest.mark.parametrize('route', ['auto-title-long-selection',
                                   'auto-title-long-selection-shared_xlabel-off',
                                   'normalize-facet-auto-title-long-selection', '2d'])
def test_RED_B114_06_faceted_auto_title_keeps_the_selection(route):
    if route == '2d':
        figs, _ = _draw(LONG_SCALAR, type='profile', bins=20, facet_by=[ROWS_MODERATE,
                        COLS_MODERATE], facet_by_bins=[2, 2], auto_title=True,
                        selection=SELECTION)
    else:
        figs, _ = _draw(ROUTES[route][0], **ROUTES[route][1])
    title = figs[0]._suptitle.get_text()
    assert '...' not in title and '\u2026' not in title, title
    assert SELECTION in title.replace('\n', ''), title


def test_CTL_F12_unfaceted_auto_title_unchanged_until_decided():
    """Open decision F-12 (S0 CRR): the unfaceted automatic title still cuts a
    long selection to '...' as on the start code."""
    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot()
    DFDraw(_frame()).draw(LONG_SCALAR, type='profile', bins=20, auto_title=True,
                          selection=SELECTION, ax=ax)
    shown = ' '.join(t.get_text() for t in ax.texts) + ax.get_title()
    assert '...' in shown, shown


# --------------------------------------------------------------------------
# controls: caller strings, AD-4 real names, one layout pass, short texts,
# legends (AD-6), numbers
# --------------------------------------------------------------------------
CALLER_TITLE = ' '.join(['caller title'] * 14)
CALLER_YLABEL = ' '.join(['caller y label'] * 8)


def test_CTL_T7_caller_title_untouched():
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20,
                    title=CALLER_TITLE)
    short, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20, title='T')
    assert figs[0]._suptitle.get_text() == CALLER_TITLE
    assert figs[0]._suptitle.get_fontsize() == short[0]._suptitle.get_fontsize()


def test_RED_T7_caller_ylabel_untouched():
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20,
                    ylabel=CALLER_YLABEL)
    short, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20, ylabel='Y')
    ylabel = [t for t in figs[0].texts if t.get_text() == CALLER_YLABEL]
    short_y = [t for t in short[0].texts if t.get_text() == 'Y']
    assert len(ylabel) == 1 and ylabel[0].get_fontsize() == short_y[0].get_fontsize(), \
        [t.get_text() for t in figs[0].texts]


class _AxisTitles:
    """Stands for AliasDataFrame: dfdraw asks the data source for axis titles."""
    def get_axis_title(self, name):
        return {'y1': 'R0 title'}.get(name)


LONG_TITLE = 'TPC relative gain difference, C++ fit over ADF fit minus one, all sectors (a.u.)'


class _LongAxisTitles:
    def get_axis_title(self, name):
        return {E[0]: LONG_TITLE}.get(name)


@pytest.mark.parametrize('source', ['metadata', 'caller'])
def test_S1_AD4_metadata_title_is_fitted_a_caller_string_is_not(source):
    """An AliasDataFrame axis title is dfdraw's text to place: it may be
    fitted (size and line breaks, never the wording).  The same words passed
    as ylabel= are the caller's: never fitted (F-9)."""
    drawer = DFDraw(_frame())
    if source == 'metadata':
        drawer._data_source = _LongAxisTitles()
        kw = {}
    else:
        kw = {'ylabel': LONG_TITLE}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig, _, _ = drawer.draw(LONG_SCALAR, type='profile', facet_by='cat', bins=20,
                                figsize=(9, 3))
        if source == 'caller':
            plt.close(fig)
            fig, _, _ = drawer.draw(LONG_SCALAR, type='profile', facet_by='cat', bins=20,
                                    figsize=(9, 3), **kw)
    shared = [t for t in fig.texts if t.get_text().replace('\n', '') == LONG_TITLE]
    assert len(shared) == 1, [t.get_text() for t in fig.texts]
    if source == 'metadata':
        assert getattr(shared[0], '_dfdraw_auto_text', False)
        assert shared[0].get_text() != LONG_TITLE or shared[0].get_fontsize() < LABEL_PT() + 2
    else:
        assert not getattr(shared[0], '_dfdraw_auto_text', False)
        assert shared[0].get_text() == LONG_TITLE


def test_CTL_AD4_panel_title_shows_the_real_name():
    drawer = DFDraw(_frame())
    drawer._data_source = _AxisTitles()
    drawer.draw('[y1,y2]:x', type='profile', facet_by='vector', bins=5)
    panels = _panels(plt.gcf())
    assert [ax.get_title() for ax in panels] == ['vector=y1', 'vector=y2']
    assert panels[0].get_ylabel() == 'R0 title'


def test_CTL_T14_one_layout_pass_and_no_new_axes():
    calls = []
    original = Figure.tight_layout

    def counting(self, *a, **k):
        calls.append(self)
        return original(self, *a, **k)
    Figure.tight_layout = counting
    try:
        figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20)
    finally:
        Figure.tight_layout = original
    assert len(calls) == 1 and calls[0] is figs[0]
    assert len(figs[0].axes) == 6 and len(_panels(figs[0])) == 4


def test_CTL_T15_short_panel_texts_unchanged():
    figs, _ = _draw('[y1,y2]:x', type='profile', facet_by='vector', bins=5)
    panels = _panels(figs[0])
    assert [(ax.get_title(), ax.title.get_fontsize()) for ax in panels] == \
        [('vector=y1', TITLE_PT()), ('vector=y2', TITLE_PT())]
    assert [(ax.get_ylabel(), ax.yaxis.label.get_fontsize()) for ax in panels] == \
        [('<y1>', LABEL_PT()), ('<y2>', LABEL_PT())]
    assert not hasattr(panels[0].title, '_dfdraw_full_text')


def test_CTL_AD6_legend_texts_unchanged():
    long_figs, _ = _draw('[' + ','.join(E[:2]) + ']:mdEdx1_V3', type='profile', bins=20,
                         facet_by='cat')
    short_figs, _ = _draw('[y1,y2]:x', type='profile', bins=5, facet_by='cat')
    long_legend, short_legend = long_figs[0].legends[0], short_figs[0].legends[0]
    assert [t.get_text() for t in long_legend.get_texts()] == E[:2]
    assert [t.get_fontsize() for t in long_legend.get_texts()] == \
        [t.get_fontsize() for t in short_legend.get_texts()]


def test_CTL_T16_panel_numbers_equal_the_unfaceted_profiles():
    figs, _ = _draw(LONG_VECTOR, type='profile', facet_by='vector', bins=20)
    faceted = [ax.lines[0].get_ydata() for ax in _panels(figs[0])]
    for k, e in enumerate(E):
        single, _ = _draw(f'{e}:mdEdx1_V3', type='profile', bins=20)
        reference = single[0].axes[0].lines[0].get_ydata()
        np.testing.assert_allclose(faceted[k], reference, rtol=0, atol=0)
        assert all(math.isfinite(v) for v in reference)


# --------------------------------------------------------------------------
# S1b (2026-11-24): findings of the consolidated S1 review
#   C01  the one warning must name every text that does not fit, also two
#        Figure texts (headings) with the same kind of problem;
#   C02  no automatic text lies on a drawn tick label or on a legend;
#   C04  a text object reused with a new text forgets the old full text.
# --------------------------------------------------------------------------
import re  # noqa: E402

_PROBLEM_NAME = re.compile(r'(title|ylabel|xlabel) of panel (\d+)|Figure text (\d+)')


def _offending_texts(fig):
    """The text objects named by ``_problems`` (both sides of an overlap)."""
    panels = _panels(fig)
    visible = [t for t in fig.texts if t.get_visible() and t.get_text()]
    found = []
    for problem in _problems(fig):
        for kind, panel, figure_text in _PROBLEM_NAME.findall(problem):
            if figure_text:
                text = visible[int(figure_text)]
            else:
                ax = panels[int(panel)]
                text = {'title': ax.title, 'ylabel': ax.yaxis.label,
                        'xlabel': ax.xaxis.label}[kind]
            if all(text is not t for t in found):
                found.append(text)
    return found


def test_S1b_C01_warning_names_two_figure_texts_with_the_same_problem():
    """The reviewers' call: two automatic Figure texts, both off the Figure."""
    set_style({'text_fit.strategy': ()})
    fig = plt.figure(figsize=(3, 2))
    first = fig.text(-0.4, 0.75, 'FIRST automatic heading')
    second = fig.text(-0.4, 0.25, 'SECOND automatic heading')
    first._dfdraw_auto_text = second._dfdraw_auto_text = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        drawer_module._finish_facet_text_fit(fig, [], drawn=False)
    new = _new_warnings([str(w.message) for w in caught])
    assert len(new) == 1, new
    assert 'FIRST automatic heading' in new[0] and 'SECOND automatic heading' in new[0], new[0]
    assert new[0].count('automatic heading') == 2, new[0]


# Routes whose texts do not fit: the outer headings with fitting switched off
# (several headings with the same kind of problem), and every WARN route.
C01_ROUTES = {
    '2d-outer-headings-fit-off': (LONG_SCALAR, dict(
        type='profile', bins=20, facet_by=['cat2', 'cat'], facet_labels='outer',
        figsize=(8, 6)), ()),
    '1d-outer-headings-fit-off': (LONG_VECTOR, dict(
        type='profile', bins=20, facet_by='vector', facet_labels='outer',
        figsize=(6, 4)), ()),
}
C01_ROUTES.update({name: (expr, kw, None) for name, (expr, kw) in WARN_ROUTES.items()})


@pytest.mark.parametrize('route', list(C01_ROUTES))
def test_S1b_C01_warning_names_every_text_that_does_not_fit(route):
    expr, kw, strategy = C01_ROUTES[route]
    if strategy is not None:
        set_style({'text_fit.strategy': strategy})
    figs, messages = _draw(expr, **kw)
    new = _new_warnings(messages)
    with_problems = [fig for fig in figs if _problems(fig)]
    assert with_problems and len(new) == len(with_problems), new
    for fig, message in zip(with_problems, new):
        missing = [drawer_module._full_text(t) for t in _offending_texts(fig)
                   if repr(drawer_module._full_text(t)) not in message]
        assert missing == [], (missing, message)


def _drawn_tick_label_boxes(fig, renderer):
    """The tick labels Matplotlib draws: inside the view interval (an Axis
    keeps old tick objects beyond it, with stale texts, that are not drawn)."""
    boxes = []
    for k, ax in enumerate(_panels(fig)):
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = 1e-9 * max(1.0, abs(hi - lo))
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - eps <= tick.get_loc() <= hi + eps:
                    continue
                for label in (tick.label1, tick.label2):
                    if label.get_visible() and label.get_text():
                        boxes.append((f'tick label {label.get_text()!r} of panel {k}',
                                      label.get_window_extent(renderer)))
    return boxes


QA_SHAPE = ('[' + ','.join([NAME.format(0), f'{NAME.format(1)}*{NAME.format(2)}',
                            f'{NAME.format(3)}*{NAME.format(2)}']) + ']:mdEdx1_V3')
C02_ROUTES = dict(FIT_ROUTES)
# the shape of a real QA page: three long curves, 4 bins of a column, 2
# columns, one shared legend, one y range, quantile lines, automatic title
C02_ROUTES['qa-page-2x2-shared-legend'] = (QA_SHAPE, dict(
    type='profile', bins=20, quantiles=[0.11, 0.5, 0.9], legend='shared', share_y='all',
    auto_title=True, facet_by=ROWS, facet_by_bins=4, ncols=2))


@pytest.mark.parametrize('route', list(C02_ROUTES))
def test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend(route):
    """Tick labels and legends are not fitted (legend texts: AD-6), so the
    final check does not list them; the one layout pass keeps them clear of
    the fitted texts.  This test measures that on every FIT route."""
    expr, kw = C02_ROUTES[route]
    figs, _ = _draw(expr, **kw)
    hits = []
    for fig in figs:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        texts = []
        for k, ax in enumerate(_panels(fig)):
            texts += [(f'{name} of panel {k}', t) for name, t in
                      (('title', ax.title), ('x label', ax.xaxis.label),
                       ('y label', ax.yaxis.label)) if t.get_visible() and t.get_text()]
        texts += [(f'Figure text {t.get_text()[:30]!r}', t) for t in fig.texts
                  if t.get_visible() and t.get_text()]
        obstacles = _drawn_tick_label_boxes(fig, r)
        legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes
                                       if ax.get_legend() is not None]
        obstacles += [(f'legend {j}', lg.get_window_extent(r))
                      for j, lg in enumerate(legends) if lg.get_visible()]
        for name, text in texts:
            a = text.get_window_extent(r)
            for other, b in obstacles:
                if (min(a.x1, b.x1) - max(a.x0, b.x0) > 1.0
                        and min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0):
                    hits.append(f'{name} lies on {other}')
    assert hits == [], hits


def test_S1b_C04_reused_text_object_forgets_the_old_full_text():
    fig, ax = plt.subplots(figsize=(3, 2))
    renderer = fig.canvas.get_renderer()
    first = '/'.join(['first_TaylorV3FitFull_v2'] * 4)        # '/' is a break point
    second = '/'.join(['second_QtmV3FitFull_v2occ'] * 4)
    ax.set_title(first)
    drawer_module._fit_text_to_extent(ax.title, renderer, 50.0, 'x')
    assert ax.title.get_text() != first and drawer_module._full_text(ax.title) == first
    ax.set_title('short')                       # the same Text object, a new text
    assert drawer_module._full_text(ax.title) == 'short'
    ax.set_title(second)
    drawer_module._fit_text_to_extent(ax.title, renderer, 50.0, 'x')
    assert drawer_module._full_text(ax.title) == second
    assert getattr(ax.title, '_dfdraw_full_text', None) == second


def test_S1b_C04_a_second_fit_of_the_same_text_keeps_the_first_original():
    fig, ax = plt.subplots(figsize=(3, 2))
    renderer = fig.canvas.get_renderer()
    original = '/'.join(['a_TaylorV3FitFull_v2'] * 4)
    ax.set_title(original)
    drawer_module._fit_text_to_extent(ax.title, renderer, 120.0, 'x')
    assert ax.title.get_text() != original
    drawer_module._fit_text_to_extent(ax.title, renderer, 40.0, 'x')
    assert drawer_module._full_text(ax.title) == original
