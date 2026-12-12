"""Phase 13.42.DF — Inline-fit overlay & textbox rendering.

Pure-presentation helpers consumed by ``_apply_fits`` in each plot module.
Produces:
  - ``ax.lines`` entries: one per overlay; ``fit.linestyle_cycle`` when
    multiple fits stack on the same curve.
  - ``ax.texts`` entries: one textbox per ax, per-fit blocks for any fit
    with ``show_params`` not False.

Position policy (Phase 13.42 v1.3 CP2-2):
  fit textbox at ``style.fit.position`` (default 'upper left')
  stats textbox at ``style.stats.position`` (default 'upper right')
  matplotlib legend at ``legend.loc='best'`` (often 'upper right')
  → the three never collide by default.
"""

from typing import List, Dict, Any, Optional, Tuple

import numpy as np

# Style key lookup with safe fallback (the style dict is patched into
# DEFAULT_STYLE in style.py; we read via get_style_value() so set_style()
# updates take effect at draw time, not at module-import time).
# Phase 13.42.DF FIX1 (B1 deeper root cause): v1.0 used `get_style(key)` but
# `get_style()` takes no args — TypeError was caught and the default was
# returned, making set_style({'fit.text_fontsize_facet': N}) silently no-op.
def _style_get(key: str, default):
    try:
        from ..style import get_style_value
        return get_style_value(key, default)
    except Exception:
        try:
            from dfdraw.style import get_style_value
            return get_style_value(key, default)
        except Exception:
            return default


# ---------------------------------------------------------------------------
# Phase 13.50.DF — Display-name map (render-only)
# ---------------------------------------------------------------------------
# Canonical Python identifiers in plots/fits.py (slope, intercept, amplitude,
# center, sigma, decay) are UNCHANGED. This map is consulted ONLY at render
# time to produce shorter / mathtext display names in fit textboxes and
# summary_fit tables. The FIT_TEXTBOX_SHOW_FIELDS whitelist (below) still
# accepts canonical names, so users pass show_fields=['slope','chi2'] etc. by
# canonical name; the renderer alone does the display swap.
#
# Rationale for p0/p1: _polynomial_factory in plots/fits.py builds ascending
# powers (c0 + c1*x + c2*x^2 + ...), so c0=constant=intercept and
# c1=x-coefficient=slope. The linear mapping follows the same convention:
# intercept → p0 (constant), slope → p1 (x-coefficient).
_DISPLAY_NAMES = {
    'slope':     'p1',
    'intercept': 'p0',
    'amplitude': 'A',
    'center':    r'$\mu$',
    'sigma':     r'$\sigma$',
    'decay':     r'$\tau$',
}


def _resolve_display_name(canonical, rename_params=None):
    """Map a canonical param name to its display form.

    Resolution order (highest priority first):
      1. ``rename_params={old: new}`` — per-call override from
         ``fit_textbox_kwargs`` (wired in Phase 13.50 step 3; for step 1 the
         arg is always None and the branch is unused).
      2. ``_DISPLAY_NAMES`` — module-level short/Greek-mathtext map.
      3. The literal canonical name — for callable-fit param names or any
         identifier not in the map.

    Parameters
    ----------
    canonical : str
        The canonical Python identifier (as supplied by ``param_names`` from
        ``dispatch_fit`` results — same names as in ``fits.py`` function
        signatures).
    rename_params : dict or None
        Optional ``{canonical_name: display_name}`` override map. Wired by
        Phase 13.50 step 3 from ``fit_textbox_kwargs={'rename_params': ...}``.

    Returns
    -------
    str
        The display name to render in the textbox or table.
    """
    if rename_params and canonical in rename_params:
        return rename_params[canonical]
    return _DISPLAY_NAMES.get(canonical, canonical)


# ---------------------------------------------------------------------------
# Phase 13.50.DF — Precision pair formatter
# ---------------------------------------------------------------------------
# Replaces the single ``fit.text_format`` (removed in step 2 [BREACH]) with
# separate value/error precision keys + optional physics mode.
#
# Physics mode: error → 1 sig fig (standard convention), then value's decimal
# place is aligned to error's. Example: error=0.045 (formatted as '0.05',
# 2 decimal places) → value=1.234 rendered as '1.23' (matched 2 decimals),
# not '1.2' (which is plain '.2g').
#
# Edge cases (error ≤ 0, NaN, ±inf) fall back to ``value_format`` / sentinel.
def _format_value_error_pair(val, error, value_format, error_format, precision_mode):
    """Return ``(value_str, error_str_or_None)`` per current precision mode.

    Caller checks ``error_str is None`` to decide whether to render
    ``"name=val±err"`` vs ``"name=val"`` (matches the pre-Phase-13.50 branch on
    ``np.isfinite(error)``).
    """
    if not np.isfinite(error):
        return format(val, value_format), None
    if precision_mode == 'physics' and error > 0:
        err_s = format(error, error_format)
        # Decimal place of the leading digit of error (after .1g rounding):
        # n_decimals = max(0, -floor(log10(abs(error))))
        n_decimals = max(0, -int(np.floor(np.log10(abs(error)))))
        val_s = f"{val:.{n_decimals}f}"
        return val_s, err_s
    return format(val, value_format), format(error, error_format)


# ---------------------------------------------------------------------------
# Overlay rendering
# ---------------------------------------------------------------------------

def _outline_line(line, linewidth):
    """Draw ``line`` with an outline from the style keys fit.outline_color
    and fit.outline_width (points on each side; 0 or None: no outline)."""
    import matplotlib.patheffects as patheffects
    width = _style_get('fit.outline_width', 1.0)
    colour = _style_get('fit.outline_color', 'white')
    if not width or colour is None:
        return
    line.set_path_effects([
        patheffects.Stroke(linewidth=linewidth + 2.0 * float(width),
                           foreground=colour),
        patheffects.Normal()])
    line._dfdraw_fit_outline = (colour, float(width))


def render_fit_overlays(ax,
                        curves_list: List[Dict[str, Any]],
                        fits_per_curve: List[List[Dict[str, Any]]]) -> None:
    """Draw fit-function overlays on ``ax``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    curves_list : list of dict
        Per-curve data dicts (built upstream per §4.3). Each entry must have
        ``x_data``, ``y_data``, ``yerr_data``, ``color``, ``label`` keys.
    fits_per_curve : list of list of dict
        ``fits_per_curve[i]`` = list of per-fit result dicts from
        ``dispatch_fit`` for curve ``i``. Shape mirrors §3.5 canonical form.
    """
    linewidth     = _style_get('fit.linewidth', 1.5)
    linestyle_cyc = _style_get('fit.linestyle_cycle', ['-', '--', '-.', ':'])

    for curve_idx, curve_results in enumerate(fits_per_curve):
        if not curve_results:
            continue
        curve = curves_list[curve_idx]
        x_curve = np.asarray(curve['x_data'], dtype=float)
        color = curve.get('color', None)

        # Evaluate overlay on a dense x-grid within the fit range.
        for fit_idx, result in enumerate(curve_results):
            if result.get('fit_status') != 'ok':
                continue
            func = result.get('function')
            if func is None:
                continue
            x_lo, x_hi = result.get('x_range', (None, None))
            if x_lo is None or not np.isfinite(x_lo):
                x_lo = float(np.nanmin(x_curve)) if x_curve.size else 0.0
            if x_hi is None or not np.isfinite(x_hi):
                x_hi = float(np.nanmax(x_curve)) if x_curve.size else 1.0
            x_eval = np.linspace(x_lo, x_hi, 200)
            try:
                y_eval = func(x_eval)
            except Exception:
                continue
            linestyle = linestyle_cyc[fit_idx % len(linestyle_cyc)]
            line, = ax.plot(x_eval, y_eval,
                            linewidth=linewidth,
                            linestyle=linestyle,
                            color=color)
            # PHASE_13_112_DF (AD-1/13.112.DF, decision 3b): a fit over
            # filled bars of its own curve keeps the curve colour and gets an
            # outline, so it is visible on the bars.
            if curve.get('outline'):
                _outline_line(line, linewidth)


# ---------------------------------------------------------------------------
# Textbox rendering
# ---------------------------------------------------------------------------

# Canonical position → (x, y, ha, va) in axes-fraction coords
_POSITION_COORDS = {
    'upper left':   (0.02, 0.98, 'left',  'top'),
    'upper right':  (0.98, 0.98, 'right', 'top'),
    'lower left':   (0.02, 0.02, 'left',  'bottom'),
    'lower right':  (0.98, 0.02, 'right', 'bottom'),
    'upper center': (0.50, 0.98, 'center', 'top'),
    'lower center': (0.50, 0.02, 'center', 'bottom'),
    'center left':  (0.02, 0.50, 'left',   'center'),
    'center right': (0.98, 0.50, 'right',  'center'),
    'center':       (0.50, 0.50, 'center', 'center'),
}


# PHASE_13_118_DF S1 v0.2 (review finding C02): the accepted sub-keys of
# fit_textbox_kwargs and their value rules, in one place.  render_fit_textbox
# calls check_fit_textbox_kwargs; a facet route calls it before any Figure.
FIT_TEXTBOX_SUB_KEYS = frozenset({
    'fontsize', 'format', 'show_fields',
    # Phase 13.50 step 3 — fit-rendering overhaul extensions
    'rename_params', 'value_format', 'error_format', 'precision_mode',
})
FIT_TEXTBOX_SHOW_FIELDS = frozenset({
    'amplitude', 'center', 'sigma', 'slope', 'intercept',
    'chi2', 'ndf', 'redchi', 'fit_name', 'x_range',
})


def check_fit_textbox_kwargs(textbox_kwargs) -> None:
    """Check ``fit_textbox_kwargs`` without drawing anything.

    Raises ``ValueError`` with a ``[fit_textbox_kwargs]`` message for a value
    that is not a dict, an unknown sub-key, or a sub-key value of the wrong
    type.  ``None`` and ``{}`` are accepted.
    """
    if textbox_kwargs is None:
        return
    if not isinstance(textbox_kwargs, dict):
        raise ValueError(
            f"[fit_textbox_kwargs] must be a dict of text box options; got "
            f"{type(textbox_kwargs).__name__}. Fix: e.g. "
            f"fit_textbox_kwargs={{'fontsize': 6}}."
        )
    for _k in textbox_kwargs:
        if _k not in FIT_TEXTBOX_SUB_KEYS:
            raise ValueError(
                f"[fit_textbox_kwargs] unknown sub-key {_k!r}. "
                f"Fix: choose from {sorted(FIT_TEXTBOX_SUB_KEYS)}."
            )
    # PHASE_13_118_DF S1r (re-review RR-2): a string that is not a number
    # format (e.g. 'zz') is refused here, not inside the first panel.
    for _name, _example in (('value_format', '.4g'), ('error_format', '.2g')):
        _v = textbox_kwargs.get(_name)
        if _v is None:
            continue
        _ok = isinstance(_v, str)
        if _ok:
            try:
                format(1.0, _v)
            except (ValueError, TypeError):
                _ok = False
        if not _ok:
            raise ValueError(
                f"[fit_textbox_kwargs] {_name} must be a format-spec "
                f"string (e.g. '{_example}'), got {_v!r}."
            )
    _v = textbox_kwargs.get('precision_mode')
    if _v is not None and _v not in ('physics', 'uniform'):
        raise ValueError(
            f"[fit_textbox_kwargs] precision_mode must be "
            f"'physics'|'uniform'|None, got {_v!r}."
        )
    _v = textbox_kwargs.get('rename_params')
    if _v is not None:
        if not isinstance(_v, dict):
            raise ValueError(
                f"[fit_textbox_kwargs] rename_params must be a dict mapping "
                f"canonical names to display strings, got {type(_v).__name__}."
            )
        for _rk, _rv in _v.items():
            if not isinstance(_rk, str) or not isinstance(_rv, str):
                raise ValueError(
                    f"[fit_textbox_kwargs] rename_params keys and values "
                    f"must be strings, got ({_rk!r}: {_rv!r})."
                )
    _v = textbox_kwargs.get('fontsize')
    if _v is not None and (not isinstance(_v, int) or _v <= 0):
        raise ValueError(
            f"[fit_textbox_kwargs] fontsize must be a positive int, "
            f"got {_v!r}."
        )
    _v = textbox_kwargs.get('format', 'auto')
    if _v not in ('multiline', 'compact', 'auto'):
        raise ValueError(
            f"[fit_textbox_kwargs] format must be 'multiline'|'compact'|'auto', "
            f"got {_v!r}."
        )
    _v = textbox_kwargs.get('show_fields')
    if _v is not None:
        # PHASE_13_118_DF S1r (re-review RR-4): a list of names, not a
        # single value.
        if isinstance(_v, (str, bytes, dict)) or not np.iterable(_v):
            raise ValueError(
                f"[fit_textbox_kwargs] show_fields must be a list of field "
                f"names, got {_v!r}. Fix: e.g. show_fields=['slope', 'chi2']."
            )
        for _f in _v:
            if _f not in FIT_TEXTBOX_SHOW_FIELDS:
                raise ValueError(
                    f"[fit_textbox_kwargs] unknown show_fields entry {_f!r}. "
                    f"Fix: choose from {sorted(FIT_TEXTBOX_SHOW_FIELDS)}."
                )


def render_fit_textbox(ax,
                       curves_list: List[Dict[str, Any]],
                       fits_per_curve: List[List[Dict[str, Any]]],
                       *,
                       facet_mode: bool = False,
                       textbox_kwargs: Optional[Dict[str, Any]] = None,
                       wrap_to_axes: bool = False) -> None:
    """Render the ROOT-style fit-parameter textbox on ``ax``.

    Per-fit blocks are concatenated. Each block shows:
        <fit_name>
          <param> = <value> ± <error>
          ...
          χ²/ndf = <chi2>/<ndf> = <redchi>
    Blocks separated by a short separator. Blocks with ``show_params=False``
    are skipped (their overlay was still drawn by ``render_fit_overlays``).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    curves_list, fits_per_curve : see ``render_fit_overlays``.
    facet_mode : bool
        If True, use the smaller facet fontsize (``fit.text_fontsize_facet``,
        default 7). Otherwise use ``fit.text_fontsize_default`` (default 9).
    textbox_kwargs : dict, optional
        Per-call overrides for textbox formatting. Phase 13.42.DF FIX1
        (B2/B3/R5) introduced fontsize/format/show_fields. Phase 13.50.DF
        step 3 added rename_params/value_format/error_format/precision_mode.

        Accepted sub-keys (names + enum values LOCKED):
        - 'fontsize' (int): overrides facet/default fontsize style key
        - 'format' (str): 'multiline' | 'compact' | 'auto' (default 'auto').
            'multiline' = one block per fit (header + per-param lines + chi²/ndf)
            'compact'   = one LINE per fit (slot params + chi²/ndf inline)
            'auto'      = compact if facet_mode AND more than 1 fit, else multiline
        - 'show_fields' (list[str]): subset of {'amplitude','center','sigma',
            'slope','intercept','chi2','ndf','redchi','fit_name','x_range'}.
            None or absent → all available fields rendered. CANONICAL names —
            the _DISPLAY_NAMES map (Phase 13.50 step 1) transforms display only.
        - 'rename_params' (dict[str, str]): override _DISPLAY_NAMES per-call.
            E.g. ``{'sigma': 'sigma_x'}`` → textbox shows ``'sigma_x'`` instead
            of the default ``'$\\sigma$'`` mathtext. Keys are canonical names;
            values are display strings.
        - 'value_format' (str): format-spec for fit param VALUES (e.g. '.4g').
            Overrides ``fit.value_format`` style key for this call only.
        - 'error_format' (str): format-spec for param ERRORS (e.g. '.2g').
            Overrides ``fit.error_format`` style key for this call only.
        - 'precision_mode' (str|None): None | 'physics' | 'uniform'.
            Overrides ``fit.precision_mode`` for this call. 'physics' aligns
            value's decimal place to error's place (after error → 1 sf).
    """
    # ---- Resolve overrides from textbox_kwargs vs style defaults -------
    # PHASE_13_118_DF S1 v0.2: every sub-key and value rule lives in
    # check_fit_textbox_kwargs (one owner); below only the values are read.
    check_fit_textbox_kwargs(textbox_kwargs)
    textbox_kwargs = textbox_kwargs or {}

    position = _style_get('fit.position', 'upper left')
    # Phase 13.50.DF — separate value/error precision keys replace fit.text_format
    # (text_format read removed; the [BREACH] was disclosed in style.py + this
    # phase's CRR §2). precision_mode='physics' wires _format_value_error_pair
    # to auto-align value decimals to error's place.
    value_format = _style_get('fit.value_format', '.2g')
    error_format = _style_get('fit.error_format', '.1g')
    precision_mode = _style_get('fit.precision_mode', None)
    padding = _style_get('fit.text_padding', 0.4)

    # Phase 13.50 step 3 — per-call overrides from fit_textbox_kwargs.
    # Override-then-style precedence (same as 'fontsize' override below).
    _override_value_format = textbox_kwargs.get('value_format')
    if _override_value_format is not None:
        value_format = _override_value_format

    _override_error_format = textbox_kwargs.get('error_format')
    if _override_error_format is not None:
        error_format = _override_error_format

    _override_precision_mode = textbox_kwargs.get('precision_mode')
    if _override_precision_mode is not None:
        precision_mode = _override_precision_mode

    # rename_params is threaded into _resolve_display_name() calls below.
    # No style fallback — it's per-call only (the _DISPLAY_NAMES map is the
    # global default; rename_params is the per-call override layer).
    _rename_params = textbox_kwargs.get('rename_params')

    # B1/R5 fontsize resolution: per-call override > facet/default style.
    _override_fontsize = textbox_kwargs.get('fontsize')
    if _override_fontsize is not None:
        fontsize = _override_fontsize
    elif facet_mode:
        fontsize = _style_get('fit.text_fontsize_facet', 7)
    else:
        fontsize = _style_get('fit.text_fontsize_default', 9)

    # B2 format resolution: 'auto' → compact when in facet mode with multiple
    # fits (the density case that motivated B2). 'multiline' (v1.0 default)
    # remains the explicit verbose form. 'compact' = one line per fit.
    _format_mode = textbox_kwargs.get('format', 'auto')
    if _format_mode == 'auto':
        # Count total fit blocks across curves to decide auto threshold
        _n_blocks = sum(len(cr) for cr in fits_per_curve if cr)
        _format_mode = 'compact' if (facet_mode and _n_blocks > 1) else 'multiline'

    # show_fields filter (None → all)
    _show_fields = textbox_kwargs.get('show_fields')
    if _show_fields is not None:
        _show_set = set(_show_fields)
    else:
        _show_set = None  # show all

    def _field_allowed(name: str) -> bool:
        """Check if a field name should be rendered. None set means show all."""
        if _show_set is None:
            return True
        return name in _show_set

    blocks: List[str] = []
    for curve_idx, curve_results in enumerate(fits_per_curve):
        if not curve_results:
            continue
        # Optional group/curve label prefix when there's more than one curve
        curve_label = curves_list[curve_idx].get('label') if curve_idx < len(curves_list) else None

        for result in curve_results:
            # 'show_params' default True. False suppresses the textbox block
            # for this specific fit (overlay still drawn).
            spec = result.get('fit_spec', {})
            if spec.get('show_params', True) is False:
                continue

            label = spec.get('label') or result.get('fit_name', '?')
            if curve_label and len(fits_per_curve) > 1:
                header = f"{label} [{curve_label}]"
            else:
                header = str(label)

            # Failed-fit short-circuit (same for both formats)
            if result.get('fit_status') == 'failed':
                err = result.get('fit_error') or 'no convergence'
                if _format_mode == 'compact':
                    blocks.append(f"{header}: FIT FAILED")
                else:
                    blocks.append(f"{header}\n  FIT FAILED: {err}")
                continue

            params = result.get('params', [])
            perr = result.get('param_errors', [])
            names = result.get('param_names') or [
                f'p{i}' for i in range(len(params))
            ]
            chi2 = result.get('chi2', float('nan'))
            ndf = result.get('ndf', 0)
            redchi = result.get('redchi', float('nan'))

            if _format_mode == 'compact':
                # B2: one line per fit. Pack params + chi²/ndf inline.
                pieces = []
                for i, val in enumerate(params):
                    canonical = names[i] if i < len(names) else f'p{i}'
                    if not _field_allowed(canonical):
                        continue
                    # Phase 13.50: canonical name preserved for _field_allowed
                    # check; display name (short/Greek) used in user-facing
                    # output only. Step 3 wires rename_params (per-call
                    # override) on top of the _DISPLAY_NAMES default map.
                    name_s = _resolve_display_name(canonical, rename_params=_rename_params)
                    error = perr[i] if i < len(perr) else float('nan')
                    # Phase 13.50 step 2: value/error formatted with separate
                    # precision keys (and physics-mode auto-alignment via the
                    # helper). err_s_or_None signals "no finite error".
                    val_s, err_s_or_None = _format_value_error_pair(
                        val, error, value_format, error_format, precision_mode)
                    if err_s_or_None is not None:
                        pieces.append(f"{name_s}={val_s}±{err_s_or_None}")
                    else:
                        pieces.append(f"{name_s}={val_s}")
                if np.isfinite(chi2) and ndf > 0 and (
                    _field_allowed('chi2') or _field_allowed('ndf') or _field_allowed('redchi')
                ):
                    # chi²/ndf/redchi are value-like (no paired error) → value_format
                    pieces.append(
                        f"χ²/ndf={format(chi2, value_format)}/{ndf}"
                        f"={format(redchi, value_format)}"
                    )
                blocks.append(f"{header}: " + "  ".join(pieces) if pieces else header)
            else:
                # multiline (v1.0 default)
                block_lines = [header]
                for i, val in enumerate(params):
                    canonical = names[i] if i < len(names) else f'p{i}'
                    if not _field_allowed(canonical):
                        continue
                    # Phase 13.50: canonical name preserved for _field_allowed;
                    # display name (short/Greek) used in user-facing output.
                    # Step 3 threads rename_params (per-call override).
                    name_s = _resolve_display_name(canonical, rename_params=_rename_params)
                    error = perr[i] if i < len(perr) else float('nan')
                    val_s, err_s_or_None = _format_value_error_pair(
                        val, error, value_format, error_format, precision_mode)
                    err_s = err_s_or_None if err_s_or_None is not None else '—'
                    block_lines.append(f"  {name_s} = {val_s} ± {err_s}")

                if np.isfinite(chi2) and ndf > 0 and (
                    _field_allowed('chi2') or _field_allowed('ndf') or _field_allowed('redchi')
                ):
                    block_lines.append(
                        f"  χ²/ndf = {format(chi2, value_format)}/{ndf} "
                        f"= {format(redchi, value_format)}"
                    )
                blocks.append('\n'.join(block_lines))

    if not blocks:
        return

    # Separator: compact mode uses just \n, multiline uses the v1.0 hr
    if _format_mode == 'compact':
        full_text = '\n'.join(blocks)
    else:
        full_text = ('\n' + ('─' * 18) + '\n').join(blocks)

    coords = _POSITION_COORDS.get(position, _POSITION_COORDS['upper left'])
    x, y, ha, va = coords
    fit_text_artist = ax.text(
        x, y, full_text,
        transform=ax.transAxes,
        fontsize=fontsize,
        verticalalignment=va,
        horizontalalignment=ha,
        family='monospace',
        bbox=dict(
            boxstyle=f'round,pad={padding}',
            facecolor='white',
            edgecolor='gray',
            alpha=0.85,
        ),
    )
    # PHASE_13_103 B2: identify annotations owned by the fit-textbox
    # renderer so vector composition can replace only its own new boxes.
    # Scalar textboxes and annotations from other owners are unchanged.
    fit_text_artist._dfdraw_fit_textbox = True
    # PHASE_13_118_DF S3b-3: the number of fits shown, for the note that
    # replaces a box too large for its panel.
    fit_text_artist._dfdraw_fit_count = len(blocks)
    # The PHASE_13_103 vector aggregate (wrap_to_axes) has its own contract:
    # all branch labels stay visible inside the facet.  S3b-3 then only
    # requires the box inside its panel, not the height share.
    fit_text_artist._dfdraw_fit_box_aggregate = bool(wrap_to_axes)
    if wrap_to_axes:
        _wrap_fit_textbox_to_axes(ax, fit_text_artist)


def _wrap_fit_textbox_to_axes(ax, artist):
    """B2b: wrap an aggregated fit annotation to the owning axes width.

    Reflows only at whitespace and retains all fit labels, numerical values,
    and caller-selected precision. Called for the B2 vector aggregate only;
    scalar/legacy annotations retain their existing byte-level text layout.
    """
    canvas = ax.figure.canvas
    if not hasattr(canvas, 'get_renderer'):
        return  # Unsupported renderer: preserve text verbatim.
    renderer = canvas.get_renderer()
    extent = ax.get_window_extent(renderer)
    if not extent.width or extent.width <= 0:
        return
    # Reserve spare width for the textbox border and subsequent facet layout.
    max_line_pixels = max(32.0, extent.width * 0.72)
    font = artist.get_fontproperties()

    def width(text):
        return renderer.get_text_width_height_descent(text, font, False)[0]

    lines = []
    for original in artist.get_text().split('\n'):
        # Keep intentional blank-line section boundaries.
        if not original.strip():
            lines.append(original)
            continue
        if width(original) <= max_line_pixels:
            lines.append(original)  # preserve explicit indentation and spacing
            continue
        indent = original[:len(original) - len(original.lstrip())]
        words = original.split()
        # Preserve scientific values by breaking only between complete tokens.
        current = indent + words[0]
        for word in words[1:]:
            candidate = current + ' ' + word
            if width(candidate) <= max_line_pixels:
                current = candidate
            else:
                lines.append(current)
                current = indent + word
        lines.append(current)
    artist.set_text('\n'.join(lines))
