"""Presentation checks for drawn dfdraw Figures (PHASE_13_119 STYLE-1a).

Plain-language purpose
----------------------
These helpers look at a Figure the way a reader sees it, after drawing:
which legends are really on the Figure, how large their entry text is,
whether a legend lies inside the Figure, and whether two texts cover each
other.  They measure the drawn Matplotlib artists one by one (working style
section 12); they never read the values the code passed in.

They are used by the STYLE-1a tests and are offered to the ADF team for the
real-data gallery (PHASE_13_119_DF_ADF_Gallery_Oracle_Proposals).  They have
no dfdraw imports, so any Figure can be checked.
"""


def drawn_legends(fig):
    """Every legend still on ``fig``: [(owner, legend)], owner 'figure' or 'axes<i>'."""
    found = [('figure', lg) for lg in fig.legends]
    for i, ax in enumerate(fig.axes):
        lg = ax.get_legend()
        if lg is not None:
            found.append((f'axes{i}', lg))
    return found


def legend_labels(legend):
    """The entry labels of a legend, in drawn order."""
    return [t.get_text() for t in legend.get_texts()]


def legend_entry_sizes(legend):
    """The set of entry font sizes (points) of a legend, read from the drawn texts."""
    return {float(t.get_fontsize()) for t in legend.get_texts()}


def find_legend(fig, labels, owner=None):
    """The one drawn legend whose labels equal ``labels`` (optionally of one owner kind).

    Raises AssertionError with the legends that are there when none or several match,
    so a test never silently checks the wrong legend."""
    hits = [(o, lg) for o, lg in drawn_legends(fig)
            if legend_labels(lg) == list(labels) and (owner is None or o.startswith(owner))]
    assert len(hits) == 1, (f'expected one legend with labels {list(labels)} (owner {owner}), found {len(hits)}; '
                            f'drawn: {[(o, legend_labels(lg)) for o, lg in drawn_legends(fig)]}')
    return hits[0][1]


def _renderer(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def outside_figure(fig, legend, tol_px=0.5):
    """'' if the legend lies inside the Figure, else a short description of how far it sticks out."""
    r = _renderer(fig)
    b = legend.get_window_extent(r)
    w, h = fig.bbox.width, fig.bbox.height
    out = []
    if b.x0 < -tol_px:
        out.append(f'left by {-b.x0:.0f} px')
    if b.x1 > w + tol_px:
        out.append(f'right by {b.x1 - w:.0f} px')
    if b.y0 < -tol_px:
        out.append(f'bottom by {-b.y0:.0f} px')
    if b.y1 > h + tol_px:
        out.append(f'top by {b.y1 - h:.0f} px')
    return '; '.join(out)


def _texts(fig):
    """The text-like elements a reader must be able to read, with a name each."""
    items = []
    if getattr(fig, '_suptitle', None) is not None and fig._suptitle.get_text():
        items.append(('Figure title', fig._suptitle))
    for i, t in enumerate(fig.texts):
        if t is getattr(fig, '_suptitle', None):
            continue                       # the Figure title is also in fig.texts
        if t.get_visible() and t.get_text():
            items.append((f'Figure text {i} {t.get_text()[:30]!r}', t))
    for owner, lg in drawn_legends(fig):
        items.append((f'{owner} legend', lg))
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        for name, t in (('title', ax.title), ('x label', ax.xaxis.label), ('y label', ax.yaxis.label)):
            if t.get_visible() and t.get_text():
                items.append((f'axes{i} {name}', t))
    return items


def overlapping_texts(fig, min_overlap_px=1.0):
    """Pairs of readable elements (Figure title, Figure texts, legends, panel titles and
    axis labels) whose drawn boxes overlap by more than ``min_overlap_px`` in both
    directions.  Each element is measured on its own; tick labels are not included."""
    r = _renderer(fig)
    items = [(name, art, art.get_window_extent(r)) for name, art in _texts(fig)]
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (na, _, a), (nb, _, b) = items[i], items[j]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > min_overlap_px and dy > min_overlap_px:
                pairs.append((na, nb))
    return pairs
