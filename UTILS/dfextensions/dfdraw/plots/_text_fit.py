"""PHASE_13_114_DF: one rule for fitting the texts dfdraw writes itself.

Plain-language summary
----------------------
A text that is longer than its space (a panel title wider than its panel, a
y label taller than its panel) is fitted by the steps of the style key
``text_fit.strategy``, tried in order (default: wrap, then shrink):

* ``"wrap"``    break the line after one of ``text_fit.break_chars``, into at
                most ``text_fit.max_lines`` lines, no new line shorter than
                ``text_fit.min_fragment_chars``; mathtext is never split;
* ``"shrink"``  lower the font size in steps of 1 point, never below
                ``text_fit.min_fontsize``;
* ``"shorten"`` (opt-in, only as the last step) replace the middle of the
                longest line by an ellipsis, keeping the start and the end.

No character is lost by wrapping: a break after a space keeps the space at
the end of the line.  The original text is kept on the text object as
``_dfdraw_full_text`` whenever a fit changes it; ``full_text(text)`` reads
it, and forgets it once the text object shows a text the fit did not leave
(S1b: Matplotlib reuses a title object for a new title).  An empty strategy ``()``
switches every fit off.

The style keys are validated by ``validate_text_fit_style`` when they are set.
"""
import math
from numbers import Integral, Real

TEXT_FIT_STEPS = ('wrap', 'shrink', 'shorten')
ELLIPSIS = '…'
SHRINK_STEP_PT = 1.0          # PHASE_13_108 step, kept so its fits do not change

TEXT_FIT_DEFAULTS = {
    'text_fit.strategy': ('wrap', 'shrink'),
    'text_fit.min_fontsize': 7.0,
    'text_fit.max_lines': 3,
    'text_fit.break_chars': '/*+-, ',
    'text_fit.min_fragment_chars': 3,
}


def _bad(key, value, need):
    return ValueError(f"style key {key!r}: {value!r} is not valid; {need}")


def validate_text_fit_style(style):
    """Raise ValueError for an invalid text_fit.* value in ``style`` (a dict).
    Called before the style is changed, so a refused value changes nothing."""
    for key, value in style.items():
        if key == 'text_fit.strategy':
            if isinstance(value, str) or not isinstance(value, (tuple, list)):
                raise _bad(key, value, "give a tuple of steps, e.g. ('wrap', 'shrink')")
            steps = list(value)
            unknown = [s for s in steps if s not in TEXT_FIT_STEPS]
            if unknown:
                raise _bad(key, value, f"unknown step(s) {unknown}; allowed: {TEXT_FIT_STEPS}")
            if len(set(steps)) != len(steps):
                raise _bad(key, value, 'each step may appear only once')
            if 'shorten' in steps and steps[-1] != 'shorten':
                raise _bad(key, value, "'shorten' is allowed only as the last step")
        elif key == 'text_fit.min_fontsize':
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value)) or float(value) <= 0):
                raise _bad(key, value, 'give a finite positive number of points')
        elif key in ('text_fit.max_lines', 'text_fit.min_fragment_chars'):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise _bad(key, value, 'give a positive integer')
        elif key == 'text_fit.break_chars':
            if not isinstance(value, str) or not value:
                raise _bad(key, value, 'give a non-empty string of characters')


def text_fit_policy():
    """The active text_fit.* settings, read once per Figure."""
    from ..style import get_style_value
    get = lambda k: get_style_value(k, TEXT_FIT_DEFAULTS[k])   # noqa: E731
    return {
        'strategy': tuple(get('text_fit.strategy') or ()),
        'min_fontsize': float(get('text_fit.min_fontsize')),
        'max_lines': int(get('text_fit.max_lines')),
        'break_chars': str(get('text_fit.break_chars')),
        'min_fragment': int(get('text_fit.min_fragment_chars')),
    }


def wrap_text_line(line, parts, break_chars=None, min_fragment=None):
    """Split ``line`` into ``parts`` pieces after break characters, as close
    as possible to equal lengths.  A break after a space keeps the space at
    the end of the piece, so joining the pieces gives ``line`` back.  No
    piece is shorter than ``min_fragment`` characters (spaces not counted).
    None if there are not enough usable breaks."""
    if break_chars is None or min_fragment is None:
        policy = text_fit_policy()
        break_chars = policy['break_chars'] if break_chars is None else break_chars
        min_fragment = policy['min_fragment'] if min_fragment is None else min_fragment
    n = len(line)

    def binary(i):
        """A '+' or '-' at i is an operator, not the sign of a number
        ('(-0.5', '= -1', '1e-5') and not inside a word."""
        prev = line[i - 1] if i > 0 else ''
        if not prev or prev in '([{=,;:<>*/+- ':
            return False
        if prev in 'eE' and i >= 2 and line[i - 2].isdigit():
            return False
        return True

    after = [i + 1 for i, c in enumerate(line[:-1])
             if c in break_chars
             and (c not in '+-' or binary(i))
             and line[i + 1] != ' ']          # break after the space, not before it
    # Fallback only: a break BEFORE a '+' or '-' operator (the operator starts
    # the next line), used when no break after a character is usable, e.g.
    # '..._ADF-1>' -> '..._ADF' / '-1>' instead of a lone '1>'.
    before = [i for i, c in enumerate(line)
              if 0 < i and c in '+-' and c in break_chars and binary(i)]
    cuts = []
    for k in range(1, parts):
        target = k * n / parts
        start = cuts[-1] if cuts else 0
        usable = []
        for candidates in (after, before):
            usable = [c for c in candidates
                      if c > start
                      and len(line[start:c].strip()) >= min_fragment
                      # leave room for the pieces still to come
                      and len(line[c:].strip()) >= min_fragment * (parts - k)]
            if usable:
                break
        if not usable:
            return None
        cuts.append(min(usable, key=lambda c: abs(c - target)))
    pieces = [line[a:b] for a, b in zip([0] + cuts, cuts + [n])]
    if any(len(p.strip()) < min_fragment for p in pieces):
        return None
    return '\n'.join(pieces)


def shorten_middle(line, keep):
    """``line`` with its middle replaced by an ellipsis, ``keep`` characters
    kept in all (start and end)."""
    if keep >= len(line):
        return line
    head = (keep + 1) // 2
    tail = keep - head
    return line[:head] + ELLIPSIS + (line[len(line) - tail:] if tail else '')


def _length(text, renderer, along):
    box = text.get_window_extent(renderer)
    return box.height if along == 'y' else box.width


def _stored_full_text(text):
    """The stored original, or None.  It is valid only while the text object
    still shows what the last fit left (``_dfdraw_fitted_text``): a text object
    that Matplotlib reuses with a new text (``Axes.set_title`` keeps the same
    object) must not keep the old original (S1b, review finding C04)."""
    full = getattr(text, '_dfdraw_full_text', None)
    if full is not None and getattr(text, '_dfdraw_fitted_text', None) == text.get_text():
        return full
    return None


def _forget_stale_full_text(text):
    if (getattr(text, '_dfdraw_full_text', None) is not None
            and _stored_full_text(text) is None):
        del text._dfdraw_full_text
        if hasattr(text, '_dfdraw_fitted_text'):
            del text._dfdraw_fitted_text


def remember_full_text(text):
    """Store the original before a fit changes the text (kept if already
    stored and still valid)."""
    if _stored_full_text(text) is None:
        text._dfdraw_full_text = text.get_text()
        text._dfdraw_fitted_text = text.get_text()


def full_text(text):
    """The text before any fit: the stored original while it is valid, else
    the text shown."""
    full = _stored_full_text(text)
    return full if full is not None else text.get_text()


def set_fitted_text(text, new):
    """Show ``new`` on a text object that dfdraw fits, keeping its original
    (no stored original when ``new`` equals the text shown)."""
    if new == text.get_text():
        return
    remember_full_text(text)
    text.set_text(new)
    text._dfdraw_fitted_text = new


def fit_text_to_extent(text, renderer, limit_px, along, **kwargs):
    """Make ``text`` no longer than ``limit_px`` along 'x' (width) or 'y'
    (height); see ``_fit_steps``.  Keeps ``_dfdraw_full_text`` (the original)
    and ``_dfdraw_fitted_text`` (the text the fit left) together."""
    _forget_stale_full_text(text)
    result = _fit_steps(text, renderer, limit_px, along, **kwargs)
    if getattr(text, '_dfdraw_full_text', None) is not None:
        text._dfdraw_fitted_text = text.get_text()
    return result


def _fit_steps(text, renderer, limit_px, along, *, policy=None, steps=None,
               fits=None, allow_shorten=None, max_perp_px=None):
    """Make ``text`` no longer than ``limit_px`` along 'x' (width) or 'y'
    (height), with the steps of the strategy in order.

    ``steps`` limits the steps used (default: the whole strategy).
    ``fits()`` may replace the length test (for example to add a sideways
    check); ``allow_shorten(candidate)`` may refuse a shortened text (for
    example one that would read like another text).  ``max_perp_px`` bounds
    the size across the text: a wrap that makes the text taller (a title) or
    wider (a vertical label) than this is not used, and shrinking follows on
    the unwrapped text.  Returns True if the text fits afterwards."""
    policy = policy or text_fit_policy()
    use = [s for s in policy['strategy'] if steps is None or s in steps]
    if fits is None:
        fits = lambda: limit_px <= 0 or _length(text, renderer, along) <= limit_px  # noqa: E731
    if fits():
        return True
    if not use:
        return False
    remember_full_text(text)
    for step in use:
        if step == 'wrap' and '$' not in text.get_text():        # never split mathtext
            lines = text.get_text().split('\n')
            longest = max(range(len(lines)), key=lambda i: len(lines[i]))
            room = policy['max_lines'] - (len(lines) - 1)
            for parts in range(2, room + 1):
                wrapped = wrap_text_line(lines[longest], parts, policy['break_chars'],
                                         policy['min_fragment'])
                if wrapped is None:
                    break
                previous = text.get_text()
                text.set_text('\n'.join(lines[:longest] + [wrapped] + lines[longest + 1:]))
                if max_perp_px is not None:
                    across = _length(text, renderer, 'x' if along == 'y' else 'y')
                    if across > max_perp_px:
                        text.set_text(previous)       # too tall / too wide: no wrap
                        break
                if fits():
                    return True
        elif step == 'shrink':
            size = text.get_fontsize()
            while not fits() and size > policy['min_fontsize']:
                size = max(policy['min_fontsize'], size - SHRINK_STEP_PT)
                text.set_fontsize(size)
            if fits():
                return True
        elif step == 'shorten' and '$' not in text.get_text():
            full = text.get_text()
            lines = full.split('\n')
            found = None
            # From the longest kept part down: the first that fits and is
            # allowed (fitting and distinctness do not change monotonically
            # together, so no bisection).
            for keep in range(max(map(len, lines)) - 1, 2 * policy['min_fragment'] - 1, -1):
                # every line longer than ``keep`` loses its middle
                candidate = '\n'.join(shorten_middle(line, keep) for line in lines)
                text.set_text(candidate)
                if fits() and (allow_shorten is None or allow_shorten(candidate)):
                    found = candidate
                    break
            text.set_text(found if found is not None else full)
            if found is not None:
                return True
    return fits()
