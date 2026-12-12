"""PHASE_13_118_DF S3b-3 - fit boxes stay inside their panels.

Plain-language background
-------------------------
In a faceted Figure with several groups and ``fit=``, each panel gets a fit
box with one line per group fit.  On the Architect's real data (12 dsector
panels x 6 |q/pT| groups, his Figure 10) the boxes were wider than their
panels, covered the neighbouring panels and hid the data.

Architect decisions of 2026-12-12 (a-c, the coder's recommendations):

a. on by default: after the final layout every fit box of a faceted Figure
   must lie inside its panel from left to right and be at most
   ``fit.box_max_height_fraction`` (0.5) of the panel height;
b. a box is first broken between whole tokens (two-space field separators:
   a value, its error and chi2/ndf stay whole), then its font is lowered in
   1 pt steps; if it still does not fit, ``fit.box_overflow='note'``
   (default) shows one line '<n> fits: see summary_fit' instead, 'keep'
   leaves it, 'off' switches the rule off; one warning names the panels;
c. the smallest font is ``text_fit.min_fontsize`` (7 pt, PHASE_13_114).

The fit numbers never change; the full text stays on the text object.
``test_RED_*`` fail on the S3b-2 commit ``481cad80`` (B03, B05 and B07 compare
against the new switch ``fit.box_overflow='off'``, which that commit does
not know); ``test_CTL_*`` pass on both (B06: a bad value is refused; before,
the whole key was unknown and refused).
"""
import copy
import warnings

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


def _frame(n=100000, seed=118):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({'mult': rng.uniform(0, 60, n), 'qpt': rng.uniform(0, 13.3, n),
                       'dsector': rng.uniform(0, 1, n)})
    df['ncl'] = 5 + 0.15 * df.mult * (1 + 0.05 * df.qpt) + rng.normal(0, 2, n)
    return df


DF = _frame()
CROWDED = dict(type='profile', bins=25, min_entries=20, group_by='qpt',
               group_by_bins=6, facet_by='dsector', facet_by_bins=12, ncols=4,
               figsize=(14, 9), legend='shared', fit='pol1')
WRAPPABLE = dict(type='profile', bins=20, min_entries=20, group_by='qpt',
                 group_by_bins=2, facet_by='dsector', facet_by_bins=4, ncols=2,
                 figsize=(8, 6), legend='shared', fit='pol1')


def _draw(call, df=DF):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, axes, st = DFDraw(df).draw('ncl:mult', **call)
    msgs = [str(w.message) for w in caught
            if 'do not fit their panel' in str(w.message)]
    return fig, st, msgs


def _boxes(fig):
    return [(ax, t) for ax in fig.axes if ax.get_visible()
            for t in ax.texts if getattr(t, '_dfdraw_fit_textbox', False)]


def _inside(fig, ax, t, share=0.5):
    r = fig.canvas.get_renderer()
    frame = ax.get_window_extent(r)
    t.update_bbox_position_size(r)
    e = t.get_bbox_patch().get_window_extent(r)
    edge = max(1.0, 0.03 * frame.width)     # box padding at the anchor edge
    return (e.x0 >= frame.x0 - edge and e.x1 <= frame.x1 + edge
            and e.height <= share * frame.height + 1)


def test_RED_B01_crowded_figure_every_box_inside_or_a_note():
    fig, st, msgs = _draw(CROWDED)
    fig.canvas.draw()
    boxes = _boxes(fig)
    assert len(boxes) == 12
    for ax, t in boxes:
        assert _inside(fig, ax, t), (ax.get_title(), t.get_text())
    notes = [t for _, t in boxes if getattr(t, '_dfdraw_fit_box_note', False)]
    assert notes, 'the crowded case needs the note'
    for t in notes:
        n = t._dfdraw_fit_count
        assert t.get_text() in (f"{n} fits: see summary_fit", f"{n} fits")
        assert t._dfdraw_full_text.count('pol1') == n          # full text kept
    assert len(msgs) == 1 and f"{len(notes)} fit box(es)" in msgs[0]


def test_RED_B02_box_broken_between_whole_tokens_when_that_suffices():
    fig_off = _draw(WRAPPABLE | {})[0]
    plt.close('all')
    set_style({'fit.box_overflow': 'off'})
    fig_off, _, _ = _draw(WRAPPABLE)
    original = [t.get_text() for _, t in _boxes(fig_off)]
    plt.close('all')
    set_style(None)
    fig, _, msgs = _draw(WRAPPABLE)
    fig.canvas.draw()
    assert not msgs
    for (ax, t), full in zip(_boxes(fig), original):
        assert _inside(fig, ax, t)
        assert not getattr(t, '_dfdraw_fit_box_note', False)
        assert t.get_text().count('\n') > full.count('\n')     # it was broken
        # every field is still there, whole, in the same order
        split = lambda s: [tok for line in s.split('\n') for tok in line.strip().split('  ') if tok]
        assert split(t.get_text()) == split(full)


def test_RED_B03_boxes_that_fit_are_unchanged():
    call = dict(CROWDED, group_by_bins=2, figsize=(28, 16))
    set_style({'fit.box_overflow': 'off'})
    ref = [t.get_text() for _, t in _boxes(_draw(call)[0])]
    plt.close('all')
    set_style(None)
    fig, _, msgs = _draw(call)
    assert [t.get_text() for _, t in _boxes(fig)] == ref and not msgs


def test_RED_B04_keep_mode_leaves_the_box_and_warns():
    set_style({'fit.box_overflow': 'off'})
    ref = [t.get_text() for _, t in _boxes(_draw(CROWDED)[0])]
    plt.close('all')
    set_style({'fit.box_overflow': 'keep'})
    fig, _, msgs = _draw(CROWDED)
    assert [t.get_text() for _, t in _boxes(fig)] == ref
    assert len(msgs) == 1 and 'left as they are' in msgs[0]


def test_RED_B05_off_mode_no_change_no_warning():
    set_style({'fit.box_overflow': 'off'})
    fig, _, msgs = _draw(CROWDED)
    assert not msgs
    assert not any(getattr(t, '_dfdraw_fit_box_note', False) for _, t in _boxes(fig))


@pytest.mark.parametrize('style', [{'fit.box_overflow': 'shorten'},
                                   {'fit.box_max_height_fraction': 0},
                                   {'fit.box_max_height_fraction': 1.5}],
                         ids=['overflow-unknown', 'height-zero', 'height-above-one'])
def test_CTL_B06_bad_style_values_refused(style):
    with pytest.raises(ValueError, match='fit.box_'):
        set_style(style)


def test_RED_B07_fit_numbers_unchanged():
    set_style({'fit.box_overflow': 'off'})
    ref = _draw(CROWDED)[1]
    plt.close('all')
    set_style(None)
    got = _draw(CROWDED)[1]
    for key, cell in got['per_group'].items():
        a, b = cell.get('fit') or {}, ref['per_group'][key].get('fit') or {}
        assert list(a) == list(b)
        for g in a:
            np.testing.assert_array_equal(a[g][0][0]['params'], b[g][0][0]['params'])


def test_CTL_B08_unfaceted_plot_not_touched():
    fig, _, msgs = _draw(dict(type='profile', bins=20, group_by='qpt',
                              group_by_bins=6, figsize=(3, 2.5), fit='pol1'))
    assert not msgs
    assert not any(getattr(t, '_dfdraw_fit_box_note', False) for _, t in _boxes(fig))


def test_RED_B09_faceted_overlay_boxes_inside():
    """The faceted hist2d+profile overlay (S1) goes through the same
    dispatcher, so its boxes are kept inside too."""
    call = dict(type='hist2d+profile', facet_by='dsector', facet_by_bins=12,
                ncols=4, figsize=(14, 9), legend='shared', fit='pol2')
    fig, _, _ = _draw(call)
    fig.canvas.draw()
    boxes = _boxes(fig)
    assert boxes
    for ax, t in boxes:
        assert _inside(fig, ax, t), (ax.get_title(), t.get_text())
