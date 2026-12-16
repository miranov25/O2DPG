# ARCHITECT_DECISIONS.md
# dfdraw — Architect Decision Registry
# Version: 1.6.0 (PHASE_13_112_DF — AD-1/13.112.DF to AD-9/13.112.DF: fit line outline over filled bars, in-panel level labels, shared legend with global bins decided before drawing, shared legend placement, group legend title, interval closure in legends, group style by rank, legend off text boxes, smaller corrections)
# Previous: 1.4.0 (PHASE_13_111_DF — AD-1/13.111.DF to AD-8/13.111.DF added: one identity (colour and name) per curve fixed before drawing, stable colours across facet cells, explicit band and central='both' checks, grey quantile-level legend samples)
# Date: 2026-11-20 (v1.6.0); 2026-11-18 (v1.4.0); 2026-11-10 (v1.3.0, v1.2.1, v1.2.0); 2026-06-06 (v1.1.0); 2026-06-04 (v1.0 / v1.0.1)
# Maintainer: Marian Ivanov (architect)
#
# This document is the canonical AD registry for the dfdraw project.
# STYLING_FRAMEWORK_DECISIONS.md §2 is superseded by this file.
#
# Naming conventions:
#   AD-N          — legacy format, Phases 13.12–13.33 (single sequential counter)
#   AD-N/PHASE    — current format, Phase 13.34+ (counter restarts per phase)
#   AD-N/BUG-ID   — bug-driven decisions
#   GP-N          — General Principles (frozen set GP-1..GP-9 as of v1.1.0)
#
# Note on AD-39b: legacy letter-suffix grandfathered. New AD-N/PHASE format uses integer N only.
#
# Source-code citation pattern:
#   # AD-67: 1-element list silently degrades to scalar          (legacy)
#   # AD-2/13.37.DF: Poisson error bars (hist_errors=True)       (current)
#
# Grep pattern (matches all forms including GP):
#   grep -rnE "(AD-[0-9]+[a-z]?(/[A-Za-z0-9._-]+)?|GP-[0-9]+)" --include="*.py" .
#
# Rules:
#   - AD identifiers are immutable once ratified
#   - Withdrawn decisions keep their number with status: withdrawn
#   - Numbers are never reused
#   - GP-3: architect quotes preserved verbatim including typos

---

## About this document

This file consolidates all dfdraw architect decisions from Phase 13.12.DF onward.

**Source of truth:** This file is the canonical AD registry for dfdraw. `STYLING_FRAMEWORK_DECISIONS.md §2` is superseded by this document. In case of conflict, this file takes precedence.

**Legacy format (AD-1 through AD-82):** single sequential global counter, ratified through Phase 13.33.DF. Source text from Sonnet56 (verbatim, highest-version proposal) + Sonnet57 (source code references at HEAD `07606c02`).

**Current format (AD-N/PHASE):** per-phase counter restarts at 1, Phase tag matches canonical PHASE_*.md identifier. Ratified from Phase 13.34.DF onward. This registry supersedes the candidate table (`AD_candidate_table_FINAL.md`) — entries here are the ratified record.

**Schema variation:** Legacy entries (AD-1..AD-82) carry richer fields (verbatim decision text block, version history, rejected alternatives) because they were backfilled from full proposal documentation. New-format entries (AD-N/PHASE) use a leaner schema. Both are valid; the minimum required fields are: Decision, Ratification, Source.

**Gaps in legacy numbering:** AD-4 through AD-14, AD-19 through AD-28, AD-33 and AD-34 are not in the archive — they predate the Phase 13.12 archive and were never promoted from brainstorming to formal decisions. These gaps are permanent.

---

## General Principles

**Transitional authority.** GP-1..GP-8 are the frozen legacy GP set as of v1.0. GP-6..GP-8 record architect-ratified cross-subproject principles originating from dfdraw incidents. They bind dfdraw in this registry. Their adoption in AliasDataFrame and GBAI follows the Option B decision (2026-06-04): each subproject's own `ARCHITECT_DECISIONS.md` records adoption. This file is the provenance source.

General Principles (GP-N) are project-wide governance rules that bind all phases and all reviewers. They are derived from real incidents — the triggering failure case is documented. Rules are never applied retroactively to closed phases.

GPs are distinct from Architect Decisions (AD-N): ADs record what was decided about the implementation; GPs record how the project governs itself.

**Cross-team applicability:** GP-1 through GP-5 apply to dfdraw. GP-6 through GP-8 apply to all three subprojects (dfdraw, AliasDataFrame, GBAI).

---

### GP-1 — Style configurability lands at interface introduction, not deferred

**Date:** 2026-05-05 (Phase 13.26.DF) | **Scope:** dfdraw

**Origin:** Phase 13.26.DF v1.0 review cycle (Path B vs Path A debate), Claude49 draft review.

**Statement:** When a phase introduces a new internal mechanism, the style keys controlling it must land in the same phase — not deferred to a "later" Phase C+. Deferral creates a refactor cost when the deferred phase has to retrofit style lookups everywhere.

**Precedent:** Phase 13.25.DF Phase A landed `quantile.*` style keys (AD-53) in the same phase as the rendering modes. Phase 13.26.DF Phase B landed all 10 `channels.*` style keys in the same phase as Algorithm A.

---

### GP-2 — Internal APIs accepting new data-channel types must be list-based from day one

**Date:** 2026-05-05 (Phase 13.26.DF v1.2) | **Scope:** dfdraw

**Origin:** Phase 13.26.DF v1.2 G-7, Claude48 reviewer note 2026-05-05.

**Statement:** When an internal API will accept a new data-channel type in a future phase (e.g., `selection_delta` in Phase D), the API must accept a `list[DataChannel]` (or equivalent extensible structure) from day one — not a fixed-arity signature with hardcoded boolean flags. Adding a channel type later requires adding a list entry, not changing a signature.

**Precedent:** v1.1 used three booleans (`has_vector`, `has_group`, `has_quantile_channel`); v1.2 G-7 generalized to `list[DataChannel]` with `EXPLICIT_RULES: dict[frozenset[str], dict[str, str]]`. Same total LOC; eliminates Phase D internal-API redo.

**Corollary — additive contract:** `EXPLICIT_RULES` is append-only across phases. Modifying an existing entry would be a regression of a prior phase's locked behaviour; new entries are additive only.

---

### GP-3 — Architect signals preserved verbatim with typos

**Date:** 2026-05-03 (Phase 13.25.DF) | **Scope:** dfdraw

**Origin:** Reviewer Card v1.29 Rule 9, Phase 13.25.DF AD-50 reformulation incident.

**Statement:** Architect quotes embedded in proposals, decision logs, and review documents must be verbatim. Typos and informal phrasing are the strongest signals of authenticity. Reformulating an architect quote into "polished" prose risks summarising away architect intent — has caused production bugs (AD-50 cascade-vs-independence resolution required FIX1 to recover).

**Operationally:** the 2026-05-05 quotes in STYLING_FRAMEWORK_DECISIONS.md §1.2 contain *"wan"*, *"defuat"*, *"begining"*, *"psoponed"*, *"easly"*, *"quentiles"*, *"asnwer"*, *"Parametrizrtion"*. All preserved.

---

### GP-4 — Backward-compat scope must be justified by production-usage verification

**Date:** 2026-05-05 (Phase 13.26.DF v1.2) | **Scope:** dfdraw

**Origin:** Phase 13.26.DF v1.2 G-1/G-3 amendment, "no quantile users" incident.

**Statement:** Before locking backward-compatibility constraints on a code path, the proposing party (drafter or reviewer) must verify the path has production users — by `grep`/AST against production scripts. Otherwise the constraints are unjustified and lock implementation freedom for no benefit.

**Precedent:** Phase 13.26.DF v1.0 → v1.1 took three review iterations to converge. None of the 6 reviewers verified that the quantile-touching code path had production users until the architect amendment chat 2026-05-05. v1.2 G-3 reframed Class 10 around real `makeSmoothMapsWithTPC.py` patterns; 2 of 7 backward-compat tests were removed as locking-greenfield-paths.

---

### GP-5 — Drafter rotation across phases is healthy

**Date:** 2026-05-05 (Phase 13.26.DF v1.2) | **Scope:** dfdraw

**Origin:** Phase 13.26.DF v1.0/v1.1 (Claude48) → v1.2 (Claude49Coder) handoff. Claude48 review of v1.2 endorsed the rotation explicitly.

**Statement:** Different drafters across phase iterations bring different lenses. The G-7 forward-extensibility upgrade in v1.2 was a structural improvement the original drafter did not surface in v1.0/v1.1. The successor drafter caught it. This is evidence that the multi-model drafter rotation pattern works.

**Reviewer note (Claude48, v1.2 review):** *"The drafter handoff (Claude48 → Claude49Coder) is healthy — different drafter caught an architectural improvement (G-7) that the original drafter did not surface in v1.0/v1.1."*

---

### GP-6 — Rendered artifacts require actual rendering before approval

**Date:** 2026-05-30 (Phase 13.49.DF FIX1) | **Scope:** dfdraw, AliasDataFrame, GBAI

**Origin:** Phase 13.49.DF FIX1 — architect rendered the HTML in a browser and found 3 bugs (H-1 stale artifact, H-2 JS selector scope, H-3 duplicate category headers) that the 8-reviewer v1.1 panel missed by reading the diff only.

**Statement:** When a phase delivers an HTML or other rendered artifact, at least one reviewer MUST render and navigate it before approval. Diff-reading does not discharge visual-render verification. This is now formalized as Reviewer QRC v1.31 Rule 14 caveat.

**Triggering failure:** H-1 META Broken in HTML vs Verified in MD (stale-artifact hypothesis); H-2 JS selector `[data-status]` too broad — clicking feature `<tr>` row hijacked filter state; H-3 15 duplicate category headers. All three missed by every diff-reading reviewer; all three caught on first render.

---

### GP-7 — Pre-CRR source-vs-spec audit before writing the CRR (§0 attestation)

**Date:** 2026-05-30 (Phase 13.50.DF) | **Scope:** dfdraw, AliasDataFrame, GBAI

**Origin:** Phase 13.50.DF CRR v1.0 — architect's "Was all functionality from spec implemented?" challenge caught 4 undisclosed partials in the v1.0 draft. Draft was scrapped. §0 audit table cross-checked all 20 v2.5 in-scope items; second sweep confirmed conformance; THEN the CRR was drafted. Proposed as Coder QRC R17.

**Statement:** Before writing the CRR, the coder must perform a source-vs-spec audit: list every in-scope item from the proposal, verify each against source, and attest in §0 of the CRR. Catching partial implementations at CRR time is the right gate — catching them in the reviewer round wastes panel time.

**R17 extension (Phase 13.50.DF FIX1):** When the audit covers a rename or scope change, the sweep MUST include documentation surfaces — `feature_taxonomy.py` "name" fields, `CAPABILITY_MATRIX.md/.html` generated content, inline source comments. Fingerprint command: `grep -rn "OLD_TOKEN" tests/feature_taxonomy.py plots/ docs/`.

---

### GP-8 — Three consecutive recurrences triggers infrastructure enforcement

**Date:** 2026-06-03 (Phase 13.50.DF FIX2) | **Scope:** dfdraw, AliasDataFrame, GBAI

**Origin:** Phase 13.50.DF FIX2 — `CAPABILITY_MATRIX.html` missing from reviewer zip recurred in Phase 13.48 (first occurrence), Phase 13.49 (second), and Phase 13.50 (third). On third recurrence, a mechanical enforcement gate was added to `run_tests.sh` rather than another flag-and-promise cycle.

**Statement:** When a governance failure recurs three times in consecutive phases despite flag-and-promise resolutions, the correct response is infrastructure enforcement — a mechanical check that makes the failure impossible — not another verbal commitment.

**Implementation:** `unzip -l reviewer_bundle.zip | grep -q '\.html'` non-fatal check added to `run_tests.sh`. Closes the gap mechanically at commit df3057a3 + gate enforcement at 07606c02.

---

### GP-9 — Archive Substantive Deliberation Before Phase Close

**Date:** 2026-06-06 (Phase TS_v6 cycle close) | **Scope:** dfdraw, AliasDataFrame, GBAI

**Origin:** Phase TS_v6 governance cycle (2026-06-05 / 2026-06-06) — motivation framing for the dfdraw Technical Summary lived only in chat transcripts across multiple sessions until the 2026-06-06 session exposed the gap. The architect's verbal context (Run 1/2 vs Run 3 history; 2026-06-05 causal-chain quote; political reformulation framing) was repeated across multiple governance sessions without a permanent home before this codification landed.

**Statement:** Substantive design rationale, source materials, and architect-originated content produced during ephemeral sessions (chat, voice, draft documents) must be migrated to permanently-tracked artifacts before the originating phase closes. Chat transcripts are not durable governance media.

**Substantive threshold** (architect, 2026-06-06):

> *"I think a substantive threshold is when I have to vote against the reviewers — something that is not trivial. Usually, if it is not stored, it means that in the next review or refactoring, the problem will reappear."*
> — M. Ivanov, dfdraw governance session, 2026-06-06

This gives two operational triggers:

1. **Architect override** — the architect had to vote against, override, or correct a reviewer recommendation. This is not trivial.
2. **Recurrence test** — if not stored, the same problem (decision, finding, correction) will reappear in the next review or refactoring.

A decision meeting **either** trigger is substantive and must be migrated to a permanently-tracked artifact before phase close.

**Routing by content type:**

1. **Decisions** → `ARCHITECT_DECISIONS.md` (AD registry, machine-citable, append-only)
2. **Source materials** — verbatim quotes, quantifications, foundational principles → vision / foundations doc (e.g., `dfextensions_VISION.md` when it lands). Until `dfextensions_VISION.md` exists, store in `~/dfdraw_governance/phase_NN/` alongside process history (item 3).
3. **Process history** — drafting alternatives, panel deliberation, rejected paths → `~/dfdraw_governance/phase_NN/`
4. **Technical specifications** — the relevant Technical Summary or API doc

**Audit point:** Phase close checklist — before tagging `PHASE_NN_END`, audit the session for chat-only content meeting the substantive threshold. Anything found is migrated; if migration is deferred, an open AD item logs it.

**Cross-references:**
- GP-3 — verbatim quote preservation (what to preserve; this GP handles where to store)
- GP-6 — rendered-artifact validation (visual artifacts; this GP handles substantive content)
- GP-8 — three-recurrence threshold (infrastructure enforcement when archiving gaps recur)
- AD-1/TS_v6.DF — first concrete decision logged under this principle
- AD-2/TS_v6.DF — quantification-deferral policy logged under this principle

---


## Phase 13.12.DF — Profile enhancements (AD-1 to AD-3)

**Phase trigger:** TPC calibration plot review — rows 0–3 showed huge error bars (N < 3). Calibration workflow requires per-bin statistics exported for downstream fitting.

---

### AD-1 — `min_entries=3` default

**Phase:** 13.12.DF | **Source:** `PHASE_13_12_DF_Proposal.md` v1.1, §2 | **Date:** 2026-03-22

**Decision text (verbatim):**
> `min_entries=3` default — Minimum to have error bar defined (SEM requires n ≥ 2, n=3 for stability)

**Motivation:** `plots/profile.py` was producing bins with undefined/unstable error bars. SEM requires n ≥ 2; n=3 provides one degree of stability margin.

**Verbatim architect quote:** *"3 as default minimum — to have error bar defined"*

**Rejected alternatives:** None documented; default value was architect-determined.

**Ratification:** v1.1 2026-03-22 — listed in revision history as architect decision.

**Source references:**
- `drawer.py:5394` — `AD-1: default=3 for stable error bars. Phase 13.12.DF F2.`
- `plots/profile.py:16` — module header: `F2: min_entries=3 → suppress low-statistics bins (AD-1)`
- `plots/profile.py:277` — `return_data=True. AD-1: default=3 for stable error bars.`

---

### AD-2 — Features F1–F4 apply to `profile()` only

**Phase:** 13.12.DF | **Source:** `PHASE_13_12_DF_Proposal.md` v1.1, §2 + §4 | **Date:** 2026-03-22

**Decision text (verbatim):**
> Features F1–F4 apply to `profile()` only — Other plot types (`hist`, `scatter`) not in scope

**Motivation:** Scope discipline — calibration workflow enhancements were specifically designed for profile plots. Extending to hist/scatter was not needed for the TPC dE/dx use case.

**Verbatim architect quote:** *"Only and only to profile"* (§4 Scope)

**Rejected alternatives:** Implementing F1–F4 across all plot types — explicitly rejected.

**Ratification:** v1.1 2026-03-22.

**Source references:** *(enforced by parameter placement — no inline AD-2 comment in source)*

---

### AD-3 — Interval label format: custom `0.0-1.5`

**Phase:** 13.12.DF | **Source:** `PHASE_13_12_DF_Proposal.md` v1.1, §2 + §3.3 | **Date:** 2026-03-22

**Decision text (verbatim):**
> Interval label format: custom `0.0-1.5` — Cleaner than pandas default `(0.0, 1.5]`

**Motivation:** pandas default interval notation `(0.0, 1.5]` is less readable in physics plot legends.

**Verbatim architect quote:** *"custom format"*

**Implementation (from proposal):**
```python
def _format_interval_label(interval) -> str:
    """Format interval as 'low-high' (AD-3: custom format)."""
    return f"{interval.left:.2g}-{interval.right:.2g}"
```

**Rejected alternatives:** pandas default `(0.0, 1.5]` notation — rejected as less clean for display.

**Ratification:** v1.1 2026-03-22.

**Source references:**
- `plots/profile.py:40` — `# Phase 13.12.DF: Interval label formatting (AD-3)`
- `plots/profile.py:47` — `AD-3: Custom format instead of pandas default '(0.0, 1.5]'.`
- `tests/test_profile_phase13_12.py:209` — `"""Verify custom interval label format (AD-3)."""`

---

## [GAP: AD-4 through AD-14]

These AD numbers do not appear in any governance document in the archive. Brainstorming v1.1/v1.2 used AO-x (Architect Opinion) notation; Phase 13.13 was the first to promote AO items to numbered ADs. The gap from AD-3 to AD-15 is intentional — early brainstorming AOs were renumbered starting at AD-15 in Phase 13.13.

---

## Phase 13.13.DF — `same=True` superposition (AD-15 to AD-18, AD-35 to AD-37)

**Phase trigger:** ROOT users expect `Draw("same")` overlay syntax. Current dfdraw required capturing and passing axes explicitly — verbose and error-prone in interactive calibration analysis.

**Production use cases:** A-side vs C-side calibration comparison, before/after correction, multi-variable overlay.

---

### AD-15 — `same=True` uses `self._last_ax` with `plt.gca()` fallback

**Phase:** 13.13.DF | **Source:** `PHASE_13_13_DF_v1_0_Proposal_Same.md` §3.1, §4 | **Date:** 2026-03-25

**Decision text (verbatim):**
> `same=True` uses `self._last_ax` with `plt.gca()` fallback

**Motivation:** Two implementation options:
- **Option A:** `plt.gca()` only — simple but risky in Jupyter (cell execution order can give wrong axes)
- **Option B (chosen):** `self._last_ax` with `plt.gca()` fallback — each DFDraw tracks its own axes; predictable in notebooks

**Verbatim architect quote:** *"I assume Option B is safer."*

**Rejected alternatives:** Option A (`plt.gca()` only) — rejected due to Jupyter notebook hazard.

**Ratification:** Architect approval of Option B. Proposal v1.0 §4 AD table.

**Source references (19 occurrences — every draw method docstring):**
- `drawer.py:363` — `# Phase 13.13.DF: Track last axes for same=True (AD-15)`
- `drawer.py:995` — `AD-15: self._last_ax with plt.gca() fallback.`
- `drawer.py:1027` — `# Fallback to plt.gca() (AD-15)`
- `drawer.py:4163, 4261, 4502, 4617, 4924, 5023, 5280, 5412, 5996, 6071, 6244, 6301` — `same=True` parameter docstrings
- `tests/test_same.py:4, 67, 196`

---

### AD-16 — Auto-increment colors from palette when `same=True`

**Phase:** 13.13.DF | **Source:** `PHASE_13_13_DF_v1_0_Proposal_Same.md` §3.2, §4 | **Date:** 2026-03-25

**Decision text (verbatim):**
> Auto-increment colors from palette when `same=True`

**Motivation:** Without automatic color cycling, all overlaid curves render in the same color — "useless" per reviewer consensus.

**Note:** Color cycle starts at index 1 (first call uses index 0). **Resets per-figure — intentional.** ADF-side continuity is AD-50/AD-37 scope.

**Ratification:** Reviewer vote V0.1 (4-0 unanimous).

**Source references:**
- `drawer.py:365` — `self._color_cycle_index = 1  # Start at 1: first plot uses index 0 (AD-16, A2)`
- `drawer.py:1041` — `AD-16: Auto-increment colors from palette.`
- `tests/test_same.py:5, 164, 264`

---

### AD-17 — Auto-generate label from expression when `same=True`

**Phase:** 13.13.DF | **Source:** `PHASE_13_13_DF_v1_0_Proposal_Same.md` §3.2, §4 | **Date:** 2026-03-25

**Decision text (verbatim):**
> Auto-generate label from expression when `same=True`

**Motivation:** Legend mandatory for overlaid plots. Requiring manual `label=` is a DRY violation when the expression string already describes the curve.

**Ratification:** Reviewer vote V0.2 (3-1).

**Source references:**
- `drawer.py:1062` — `AD-17: Auto-generate label from expression (user can override with label=).`
- `tests/test_same.py:6, 181, 292, 300`

---

### AD-18 — Append to title when `same=True` + `auto_title=True`

**Phase:** 13.13.DF | **Source:** `PHASE_13_13_DF_v1_0_Proposal_Same.md` §3.3, §4 | **Date:** 2026-03-25

**Decision text (verbatim):**
> Append to title when `same=True` + `auto_title=True`

**Verbatim architect quotes:**
> *"We need same with auto_title."*
> *"In my case title is basic — it should show which query and how was done."*

**Ratification:** AO-0 promoted to AD-18.

**Source references:**
- `drawer.py:988` — `# Phase 13.13.DF: same=True Support (AD-15 through AD-18)`
- `drawer.py:2128` — `# AD-18: Append to title when same=True + auto_title=True`
- `plots/_auto_title.py:135` — `AD-18: Append to title when same=True + auto_title=True.`
- `tests/test_same.py:7, 107`

---

### AD-35 — No hard limit on title lines

**Phase:** 13.13.DF | **Source:** `PHASE_13_13_DF_v1_0_Proposal_Same.md` §3.3, §4 | **Date:** 2026-03-25

**Decision text (verbatim):**
> No hard limit on title lines; user decides when plot becomes unreadable

**Motivation:** Reviewers voted for a max 3-line title limit. Architect overrode.

**Verbatim architect quote:** *"User should know consequence — we should not limit him until plot is still visible."*

**Rejected alternatives:** Max 3-line limit proposed by reviewers — rejected by architect override.

**Ratification:** Architect override of reviewer vote.

**Source references:**
- `plots/_auto_title.py:136` — `AD-35: No hard limit on title lines.`
- `tests/test_same.py:8, 119`

---

### AD-36 — Truncation indicator `(+N more)`

**Phase:** 13.13.DF | **Source:** `PHASE_13_13_DF_v1_0_Proposal_Same.md` §4 | **Date:** 2026-03-25

**Decision text (verbatim):**
> Truncation indicator: `(+N more)` when needed

**Ratification:** Vote V6.2 (4-0).

**Source references:**
- `tests/test_same.py:9` — `AD-36: Truncation: (+N more)`

---

### AD-37 — AliasDataFrame must cache DFDraw instance for safe `same=True` (OPEN)

**Phase:** 13.13.DF | **Source:** `PHASE_13_13_DF_v1_0_Proposal_Same.md` §11.1, §4 | **Date:** 2026-03-25

**Decision text (verbatim):**
> AliasDataFrame must cache DFDraw instance for `same=True` to work safely.

**Motivation:**
```python
# Problem: new DFDraw instance each call
aDF.draw("y1:x")            # DFDraw #1, stores _last_ax
aDF.draw("y2:x", same=True) # DFDraw #2, _last_ax is None → fallback to plt.gca()
```

**Status:** OPEN PROBLEM; implementation strategy superseded by pending AD-50. The `same=True` continuity problem remains unresolved on the ADF side; full `DFDraw` instance caching must not be implemented. See AD-50 for the admissible C1b pattern.

**Rejected alternatives:** Relying on `plt.gca()` fallback — unreliable in notebooks.

**Ratification:** Architect decision. AD-37 is an ADF-team responsibility.

**Source references (11 occurrences across 5 files):**
- `drawer.py:1014` — `tracked _last_ax. AD-37 requires AliasDataFrame to cache DFDraw instance`
- `examples/generate_gallery.py:30, 368, 371, 388, 397, 418` — gallery centerpiece before/after
- `tests/test_phase_13_48_df_visual_testing.py:296` — `"""V.4 — AD-37: per-group colors are distinct (no color-cycle reset)."""`
- `tests/test_vector.py:672, 687` — `f"Expected >= 3 distinct colors (AD-37 fix), got {all_colors}"`
- `tests/feature_taxonomy.py:1687` — `"per-group colors distinct — color-cycle not reset (AD-37 class)"`

---

## [GAP: AD-19 through AD-28]

These AD numbers do not appear in any governance document. Brainstorming v1.2 lists candidate AOs/ADs in this range (quantile interface, multi-group layout options) but they were never formally promoted to numbered ADs in a phase proposal. AD-29 through AD-34 were proposed in Phase 13.13.DF v1.1 / 13.14.DF for batch/layout features.

---

## Phase 13.14.DF — `draw_batch` group format (AD-29 to AD-32)

**Phase trigger:** `draw_batch` took a flat dict — no shared defaults, no subplot grid. Production calibration dashboards need controlled layout.

---

### AD-29 — `layout=(rows, cols)` parameter; `layout` overrides `ncols`

**Phase:** 13.13.DF v1.1 / 13.14.DF | **Source:** `PHASE_13_14_DF_v1_0_Proposal_Batch_Rev2.md` §AD table | **Date:** 2026-03-25+

**Decision text (verbatim):**
> `layout=(rows, cols)` — parameter name for explicit grid control in `draw_batch()`

**Motivation:** Batch drawing needs explicit grid layout. `layout=(nrows, ncols)` overrides `ncols` shorthand.

**Ratification:** Architect decision D1. Phase 13.14 AD compliance table.

**Source references:**
- `drawer.py:6913` — `# Layout resolution: layout > ncols > auto (AD-29)`

---

### AD-30 — `layout=` works with and without `facet=True`

**Phase:** 13.14.DF | **Source:** `PHASE_13_14_DF_v1_0_Proposal_Batch_Rev2.md`

**Decision text (verbatim):**
> `layout=` works with and without `facet=True` (needed for `vary=` use case)

**Ratification:** Phase 13.14 AD compliance table. *(no inline source comment)*

---

### AD-31 — Extend `draw_batch()`, reject `draw_multi()`

**Phase:** 13.14.DF | **Source:** `PHASE_13_14_DF_v1_0_Proposal_Batch_Rev2.md`

**Decision text (verbatim):**
> Reject `draw_multi()` — extend `draw_batch()` with `layout=` parameter

**Motivation:** Extending `draw_batch()` keeps batch API consolidated. No API surface proliferation.

**Ratification:** Phase 13.14 AD compliance table. *(no inline source comment)*

---

### AD-32 — Non-ASCII filenames: sanitize by default

**Phase:** 13.14.DF | **Source:** `PHASE_13_14_DF_v1_0_Proposal_Batch_Rev2.md`

**Decision text (verbatim):**
> Non-ASCII filenames: sanitize by default, style option to control

**Ratification:** Phase 13.14 AD compliance table. *(no inline source comment)*

---

## [GAP: AD-33, AD-34]

Referenced in brainstorming v1.2 but not promoted in formal proposals. Not recoverable from current archive.

---

### AD-35 — (see Phase 13.13.DF section above)

### AD-36 — (see Phase 13.13.DF section above)

### AD-37 — (see Phase 13.13.DF section above)

---

## Phase 13.18.DF — Robust statistics (AD-38 to AD-43)

**Phase trigger:** Architect observed `std=0.613` on a distribution with visible FWHM ≈ 0.2 — a 3× overestimate for heavy-tailed TPC calibration distributions (χ²/ndf with misassociations).

---

### AD-38 — Parameter name: `stat_fields`

**Phase:** 13.18.DF | **Source:** `PHASE_13_18_DF_v1_2_Proposal_RobustStats.md` §AD table | **Date:** 2026-04-29

**Decision text (verbatim):**
> Parameter name: **`stat_fields`**

**Motivation:** Decouples computation from display — `stat_fields` controls what gets computed; existing `stats=` controls what gets displayed. The architect's key observation: `std=0.613` on FWHM ≈ 0.2 distribution — a 3× overestimate for heavy-tailed data.

**Ratification:** Architect + 5/5 reviewers unanimous.

**Source references:** *(expressed throughout the codebase — no single inline AD-38 comment)*

---

### AD-39 — No scipy dependency — numpy manual implementation

**Phase:** 13.18.DF | **Source:** `PHASE_13_18_DF_v1_2_Proposal_RobustStats.md` §AD table | **Date:** 2026-04-29

**Decision text (verbatim):**
> Scipy dependency: **Option A: numpy manual** (no dependency)

**Motivation:** scipy was undesirable for the O2DPG build environment. The robust statistics formulas are short numpy expressions (4 lines each).

**Rejected alternatives:** `scipy.stats.skew/kurtosis` — rejected to avoid dependency.

**Ratification:** 5/5 reviewers unanimous.

**Source references:** *(no inline AD-39 comment — expressed by absence of scipy import)*

---

### AD-39b — ddof=0 for skewness/kurtosis (ROOT-compatible)

**Phase:** 13.18.DF | **Source:** `PHASE_13_18_DF_v1_2_Proposal_RobustStats.md` §AD table v1.2 | **Date:** 2026-04-29

**Decision text (verbatim):**
> ddof for skewness/kurtosis: **ddof=0** (ROOT-compatible, matches dfdraw's `std`)

**Motivation:** ROOT uses population-based (ddof=0). Using ddof=1 (scipy default) would produce values inconsistent with ROOT.

**Ratification:** Claude42 raised; reviewer consensus in v1.2.

---

### AD-40 — `group_by_quantiles=True` guard bundled as P2 bugfix

**Phase:** 13.18.DF | **Source:** `PHASE_13_18_DF_v1_2_Proposal_RobustStats.md` §AD table | **Date:** 2026-04-29

**Decision text (verbatim):**
> `group_by_quantiles=True` guard: **Bundle** as P2 bugfix

**Ratification:** 4/5 reviewers.

**Source references:**
- `drawer.py:1287` — `- boolean True passed (must be integer, per AD-40 pattern)`
- `plots/profile.py:321` — `# Phase 13.18.DF (AD-40): guard against boolean True (must be integer)`

---

### AD-41 — profile() summary stats included; per-bin median/MAD deferred

**Phase:** 13.18.DF | **Source:** `PHASE_13_18_DF_v1_2_Proposal_RobustStats.md` §AD table | **Date:** 2026-04-29

**Decision text (verbatim):**
> profile() stats: **Summary stats included** (same code as hist2d); per-bin median/MAD deferred

**Motivation:** Include the same summary stat computation in profile() as in hist2d. Per-bin robust statistics requires restructuring `_compute_profile()` — deferred.

**Ratification:** Architect directive + Claude40 recommendation.

**Source references:** *(no inline AD-41 comment — expressed by implementation scope)*

---

### AD-42 — Reserve `fit=` kwarg with `NotImplementedError` guard

**Phase:** 13.18.DF | **Source:** `PHASE_13_18_DF_v1_2_Proposal_RobustStats.md` §AD table | **Date:** 2026-04-29

**Decision text (verbatim):**
> Reserve `fit=` kwarg: **Yes** — `NotImplementedError` guard

**Motivation:** Reserves the parameter name for Phase 13.42. Raises clear error rather than silent kwarg ignore. Guard removed when Phase 13.42 ships.

**Ratification:** 5/5 reviewers + o2DistAI reviewer unanimous.

**Source references:**
- `drawer.py:4316` — `# Phase 13.42.DF: AD-42 guard removed; 'fit=' is now the inline-fit`

---

### AD-43 — Defer `stat_fields='core'` to v2

**Phase:** 13.18.DF | **Source:** `PHASE_13_18_DF_v1_2_Proposal_RobustStats.md` §AD table | **Date:** 2026-04-29

**Decision text (verbatim):**
> Defer `stat_fields='core'` to v2

**Motivation:** `stat_fields='core'` would be shorthand for the most common use case. Deferred to keep Phase 13.18 scope manageable.

**Ratification:** 5/5 reviewers + o2DistAI reviewer unanimous.

**Source references:** *(no inline AD-43 comment)*

---

## Phase 13.25.DF — Quantiles on profile (AD-44 to AD-54)

**Phase trigger:** Architect needs `quantiles=[…]` on `profile()` for batch calibration QA. Heavy-tailed distributions make `std` unreliable. Brainstorm v1.4 (2026-04-30) established the framework. Phase A = zero-channel-cost modes (error_bars, band) only.

---

### AD-44 — Phase A scope: `quantiles=` on `profile()` with error_bars + band only

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table | **Date:** 2026-05-03+

**Decision text (verbatim):**
> Phase A scope = `quantiles=` on `profile()` with error_bars + band only

**Motivation:** Zero-channel-cost modes per brainstorm v1.4 §3.1 Step 0. `quantiles=` provides IQR and custom quantile bands without needing scipy.

**Ratification:** Session 5 M-Q1. ✅ Architect-approved.

**Source references:**
- `channels.py:21` — block reference: `AD-44 through AD-59 — see docs/STYLING_FRAMEWORK_DECISIONS.md`
- `style.py:170` — same block reference

---

### AD-45 — `central='mean'` default; `None` sentinel resolves via style key

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table | **Date:** 2026-05-03+

**Decision text (verbatim):**
> `central='mean'` default

**Note (from proposal):** Signature literal default is `None`, which resolves to `'mean'` via `quantile.central_default` style key. The public-documented default is `'mean'`.

**Ratification:** Session 5 Q-Q2. ✅ Architect-approved.

**Source references:**
- `style.py:104` — `# behavior per AD-45.`

---

### AD-46 — 4×4 interaction matrix is the test specification

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.4 | **Date:** 2026-05-03+

**Decision text (verbatim):**
> 4×4 matrix is test spec

**Motivation:** The 4×4 matrix of `central=` × `quantile_mode=` interactions defines all valid and invalid combinations exhaustively. Machine-checkable completeness.

**Ratification:** Session 5 Q-Q2. ✅ Architect-approved.

**Source references:** *(expressed in test structure — no inline AD-46 comment)*

---

### AD-47 — `error_bars` locked as 4th error mode

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.1/§P3.2 | **Date:** 2026-05-03+

**Decision text (verbatim):**
> `error_bars` locked as 4th mode

**Meaning:** The existing `error=` kwarg (`'sem' | 'std' | 'none'`) gains `'quantile'` as a fourth value, extending the existing error-mode slot.

**Ratification:** Session 5 C1. ✅ Architect-approved.

**Source references:** *(no inline AD-47 comment)*

---

### AD-48 — Quantile binning lives in dfdraw (not ADF)

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table | **Date:** 2026-05-03+

**Decision text (verbatim):**
> Quantile binning lives in dfdraw

**Motivation:** Architectural boundary — per-bin quantile computation belongs in dfdraw, not AliasDataFrame. ADF passes data; dfdraw computes all per-bin statistics. Single source of truth principle (brainstorm P-Q3).

**Ratification:** Brainstorm P-Q3. ✅ Architect-approved.

**Source references:**
- `plots/profile.py:1488` — `Single source of truth for quantile computation per AD-48.`

---

### AD-49 — `fill_style` is renderer machinery in Phase A

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.6 | **Date:** 2026-05-03+

**Decision text (verbatim):**
> `fill_style` is renderer machinery in Phase A

**Meaning:** `fill_style` is internal renderer state for `_render_quantile_band()`; NOT in `_VALID_STYLE_CHANNELS`; NOT a user-facing parameter in Phase A.

**Ratification:** Session 5 M-Q1. ✅ Architect-approved.

**Source references:** *(no inline AD-49 comment)*

---

### AD-50 — Cached `_last_ax` only (NOT cached DFDraw); color cycle resets per-figure

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.5 | **Date:** 2026-05-03+; revised v1.2 + v1.3

**Decision text (verbatim, v1.3 final):**
> P-Q4: cached `_last_ax` (Option C1b) — **NOT cached DFDraw** — fixes `same=True` continuity. Color cycle behavior unchanged from current source.

**Relationship to AD-37:** AD-50 revises the implementation strategy proposed in AD-37. The original problem identified by AD-37 remains valid; caching the complete `DFDraw` instance is rejected because it would break per-call filtering. The admissible pending solution is the `_last_ax`-only pattern described here.

**Motivation:** Per architect Session 5: *"Not clear. Computing experts should decide."* dfdraw + ADF teams co-decided Option C1b. ADF constructs `DFDraw(df_subset)` where `df_subset` is per-call-filtered at `AliasDataFrame.py:10870, 11868, 12348`. Caching full DFDraw would lose per-call filtering.

**Rejected alternatives:**
- Option C1a: cached DFDraw instance in AliasDataFrame — rejected; breaks per-call filtering semantics
- Option A: `plt.gca()` only — unreliable in Jupyter

**Version history:**
- v1.1: incorrect characterization of `_last_ax` behavior
- v1.2: corrected per Claude49 source verification
- v1.3: C1b implementation pattern added per Claude38 P1-1

**Ratification:** Pending Claude49 + ADF team co-sign at v1.3 review. Status: OPEN.

**Source references:**
- `tests/test_quantiles_profile.py:399` — `@pytest.mark.skip(reason="AD-50 ADF-side Option C1b not yet shipped")`

---

### AD-51 — `central='none'` + `error_bars` raises ValueError

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.4 | **Date:** 2026-05-03+

**Decision text (verbatim):**
> `central='none'` + `error_bars` raises ValueError

**Motivation:** `error_bars` mode requires a central line to attach bars to. Geometrically incoherent without one.

**Ratification:** ✅ Locked (Claude40 + Claude49).

**Source references:**
- `plots/profile.py:405` — `# AD-51: central='none' + error_bars is invalid`

---

### AD-52 — Default `error="sem"` → `"quantile"` rebinding when `quantiles=` set

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.3 | **Date:** 2026-05-03+

**Decision text (verbatim):**
> Default `error="sem"` → `"quantile"` rebinding

**Meaning:** When `quantiles=` is set and `error=` is at default `"sem"`, internally rebind to `"quantile"` for `error_bars` mode only. Explicit `error="sem"` is honored (uses `None` sentinel to distinguish).

**Ratification:** ✅ Locked (Claude40 + Claude49).

**Source references:**
- `plots/profile.py:427` — `# AD-52 FIX1: rebind error only when user did NOT explicitly set it.`
- `tests/test_quantiles_profile.py:5` — `I-1: AD-52 error=None sentinel (distinguish explicit from default)`
- `tests/test_quantiles_profile.py:337, 351` — FIX1 sentinel behavior tests

---

### AD-53 — 4 `quantile.*` style keys independent; no cascading from `profile.*`

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.8 | **Date:** 2026-05-03+; revised v1.2

**Decision text (verbatim, v1.2/v1.3 final):**
> 4 `quantile.*` keys in Phase A; **independent (no cascading from `profile.*`)**

**Motivation:** Consistent with existing dfdraw pattern (`grid.alpha`, `scatter.alpha`, `hist.alpha` are all independent siblings — verified at `style.py:37,41,48,73`).

**Version history:**
- v1.1: cascading from `profile.*` was considered
- v1.2: rejected per Claude49 + Claude37 convergence

**Ratification:** Pending Claude49 flip at v1.3 review.

**Source references:**
- `style.py:83` — `# Phase 13.25.DF (Phase A): Quantile rendering style keys (AD-53)`
- `plots/profile.py:1680` — `Capsize read from quantile.error_bars.capsize style key (AD-53).`
- `plots/profile.py:1712` — `style keys (AD-53). Band color matches the central line's color.`
- `tests/test_quantiles_profile.py:264` — `"""AD-53 lock: rendered cap sizes must match each key independently.`

---

### AD-54 — Naming conventions locked

**Phase:** 13.25.DF | **Source:** `PHASE_13_25_DF_v1_3_Proposal_QuantilesProfile.md` §AD table + §P3.9 | **Date:** 2026-05-03+

**Decision text (verbatim):**
> Naming conventions locked

**Meaning:** Parameter names (`quantiles=`, `central=`, `quantile_mode=`), style key prefix (`quantile.*`), and mode names (`'error_bars'`, `'band'`, `'discrete'`) are locked — cannot change without [BREACH] disclosure.

**Ratification:** ✅ Locked (Claude40 + Claude49).

**Source references:** *(expressed throughout naming — no single inline AD-54 comment)*

---

## Phase 13.26.DF — N-Channel Framework Phase B (AD-55 to AD-60)

**Phase trigger:** Collision problem — 3 active channels (vector × group_by × quantiles discrete) produce indistinguishable lines (vector and quantiles both default to `linestyle`). Algorithm A (brainstorm v1.4) resolves this.

**Key finding (v1.2 amendment):** Zero production quantile users (grep-verified against `makeSmoothMapsWithTPC.py`). Full greenfield design freedom for quantile path.

**Verbatim architect quotes (2026-05-05, typos preserved per GP-3):**
> *"is the proposal sufficiently configurable by style so we can define different use cases? Can we start? If style can parameterize I am happy - wan we need good defuat style"*
> *"We need styles and default style from the begining. we should be able to change style. Has to be done and not psoponed. If it is parametrized I do not need to asnwer in details on the questions. Parametrizrtion si important. We can start with defaults as you proposed - Once we will have style we can easly change. We have to have style to be able to change ..."*
> *"We did not use quentiles yet. We do not need to be back compatible. for quentiles"*
> Session 5 A-Q1: *"I assume this will be parameter in style. I agree that the proposed order is good default."*

---

### AD-55 — Channel priority order: `["color", "linestyle", "marker"]`

**Phase:** 13.26.DF | **Source:** `PHASE_13_26_DF_v1_2_Proposal_NChannelFramework.md` §AD table | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Priority order: Default `["color", "linestyle", "marker"]` — changeable via `channels.priority.categorical`

**Motivation:** Color is the strongest visual discriminator (maximum contrast, largest preattentive pop-out). Linestyle second. Marker third. All changeable via style per architect direction.

**Ratification:** Per architect direction. Reviewer consensus resolved AD-55 through AD-59 as "use proposed defaults, all changeable via `set_style()`."

**Source references:**
- `style.py:174` — `# data-channel combinations). AD-55.`
- `tests/test_channel_assignment.py:10` — module header citing AD-55 through AD-59

---

### AD-56 — 3-channel assignment: `group_by→color, vector→marker, quantiles→linestyle`

**Phase:** 13.26.DF | **Source:** `PHASE_13_26_DF_v1_2_Proposal_NChannelFramework.md` §AD table | **Date:** 2026-05-06+

**Decision text (verbatim):**
> 3-channel assignment: Explicit-case rule (Option C): `group_by→color, vector→marker, quantiles→linestyle` — changeable via `channels.default.*`

**Motivation:** Vector cardinality bounded (≤ 8, fits marker cycle). Quantiles ordinal (linestyle natural). `group_by` primary categorical dimension gets color. Implemented in `EXPLICIT_RULES` dict (append-only per GP-2).

**Ratification:** Reviewer consensus.

**Source references:**
- `channels.py:96` — `# Provenance: AD-56 (3-channel default), brainstorm v1.4 §13 deliverable table.`
- `channels.py:110` — `# 3-channel case (AD-56)`
- `style.py:188` — `# AD-56.`
- `plots/profile.py:808` — `# picked by Algorithm A (default 'linestyle' per AD-56). The`
- `tests/test_channel_assignment.py:184` — `"""3-channel default assignment per AD-56."""`

---

### AD-57 — Nested-band auto-detection: `'nested_band'` for ≥2 symmetric pairs

**Phase:** 13.26.DF | **Source:** `PHASE_13_26_DF_v1_2_Proposal_NChannelFramework.md` §AD table | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Nested-band auto-detection: Default `'nested_band'` for ≥2 symmetric pairs (with or without 0.5) — user overrides with `quantile_mode='discrete'`

**Motivation:** Multi-pair symmetric quantile lists produce most readable nested-band visualizations. This is greenfield (zero production quantile users). Max 3 nested bands — silent truncation of outermost.

**Ratification:** Reviewer consensus. No hard lock — changeable via `set_style()`.

**Source references:**
- `plots/profile.py:781` — `# Phase 13.26.DF Phase B (Option A, AD-57): nested alpha-stacked`
- `plots/profile.py:1456` — `# Phase 13.26.DF Phase B (Option A, AD-57): multiple symmetric pairs`
- `plots/profile.py:1741` — docstring: `Phase 13.26.DF Phase B (Option A, AD-57).`
- `plots/profile.py:1782` — `# Max 3 nested bands per AD-57 / v1.2 §7.2 (silent truncation, outermost 3).`
- `tests/test_quantiles_profile.py:181` — `"""Multi-pair symmetric (≥2 pairs) → nested_band mode (AD-57, Phase 13.26.DF)."""`
- `tests/test_channel_assignment.py:473` — `"""Nested-band detection (Option A, AD-57) and rendering."""`

---

### AD-58 — Overflow behavior default `"error"` with actionable suggestions

**Phase:** 13.26.DF | **Source:** `PHASE_13_26_DF_v1_2_Proposal_NChannelFramework.md` §AD table | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Overflow behavior: Default `"error"` — changeable via `channels.overflow`

**Meaning:** When active channels exceed the framework's capacity (3 visual + 1 spatial), raises error with actionable suggestions (`top_k=`, `facet_by=`, etc.). Changeable to `"warn"` or `"clip"` via style.

**Ratification:** Reviewer consensus.

**Source references:**
- `style.py:194` — `# assigned visual channel's capacity. AD-58.`
- `tests/test_phase_13_27_facet_refactor.py:246` — `# Ensure overflow is 'error' (default per Phase 13.26 AD-58)`
- `tests/test_channel_assignment.py:299` — `"""Capacity check per v1.2 §3.1 Step 5 + AD-58."""`

---

### AD-59 — Factored legend default `True`

**Phase:** 13.26.DF | **Source:** `PHASE_13_26_DF_v1_2_Proposal_NChannelFramework.md` §AD table | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Legend style: Default `True` (factored) — changeable via `channels.legend.factored`

**Meaning:** Multiple channels → one legend entry per channel value (not per combination). 3 channels with cardinalities 5/3/5 → 11 entries vs 75 unfactored.

**Ratification:** Reviewer consensus.

**Source references:**
- `style.py:199` — `# Legend factoring. AD-59.`
- `tests/test_channel_assignment.py:522` — `"""Factored legend (AD-59) — sum-not-product entry count."""`

---

### AD-60 — FIX2 visual elements preserved as channel-aware defaults

**Phase:** 13.26.DF Commit 2 / FIX2 | **Source:** `PHASE_13_26_DF_v1_0_END_CODE_REVIEW_REQUEST.md` §4.4; `STYLING_FRAMEWORK_DECISIONS.md §5` | **Date:** 2026-05-06+

**Decision text (verbatim):**
> FIX2 visual elements (on-line percentage annotations + linestyle cycle for discrete quantiles) preserved as channel-aware default for `quantile_style='linestyle'`. Solid linestyle reserved for central line via `[1:]` slice. Annotations suppressed for marker/color styles (self-disambiguating).

**Ratification:** CRR §4.4 note; STYLING_FRAMEWORK_DECISIONS.md AD-60 entry.

**Source references:** *(no inline AD-60 comment — expressed via channels.cycles.linestyle[1:] pattern)*

---

## Phase 13.27.DF Commit 2 — Selection/Weights/DeltaFacet (AD-61 to AD-68)

**Phase trigger:** Production scripts (`makeSmoothMapsWithTPC.py`) need multiple cuts of the same plot (different `abs(trkAngle-tgSlp)` thresholds, weights, sector overlays). Requires manual loops today. `selection_vector`/`weights_vector` make it declarative.

---

### AD-61 — `selection_delta`/`weights_delta` ordinal default; kwarg-controlled

**Phase:** 13.27.DF Commit 2 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §10 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> `selection_delta` and `weights_delta` semantics — ordinal default, kwarg-controlled (per architect Q9 2026-05-06)

**Motivation:** Production cuts are ordered (loose-to-tight); ordinal encoding (linestyle) conveys order naturally. Architect Q9: partition-first-then-vector composition is correct semantics (matches Vega-Lite "facet defines panel, vector defines curves").

**Ratification:** Architect Q9 confirmation 2026-05-06. Originally proposed in v1.0; preserved unchanged in v1.2.

**Source references:**
- `channels.py:117` — `# AD-61: selection_delta and weights_delta are introduced as new`
- `drawer.py:1631` — `# not added to _channels). AD-61: is_categorical controlled by`
- `drawer.py:4176, 4527, 4944, 5302` — `# AD-61, AD-62, AD-65, AD-66, AD-67. Method body wiring lands in Turn 3.`
- `style.py:209, 214`
- `tests/feature_taxonomy.py:754, 765`

---

### AD-62 — Composition: inner default; outer opt-in via `vector_compose='outer'`

**Phase:** 13.27.DF Commit 2 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §10 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Composition rule: inner default mirrors `[Y1,Y2]:X` semantics; outer opt-in via `vector_compose='outer'`

**Motivation:** `[Y1,Y2]:X` multi-expression syntax (Phase 13.26) uses inner/zip composition. `selection_vector`/`weights_vector` mirror this. Outer product available but requires explicit opt-in to prevent accidental combinatorial explosion.

**Ratification:** Originally proposed in v1.0; preserved unchanged in v1.2.

**Source references:**
- `channels.py:121` — `# AD-62: composition rule (inner default / outer opt-in) governs how the`
- `style.py:218` — `# AD-62 (NEW IN v1.1 §5.4).`
- `drawer.py:4176, 4527, 4944, 5302`
- `tests/feature_taxonomy.py:776, 787`

---

### AD-63 — Facet as 4th visual encoding ("spatial channel")

**Phase:** 13.27.DF Commit 1 / 13.31 / 13.32 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §10 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Facet as 4th visual encoding ("spatial channel") — `'facet'` in `_VALID_STYLE_CHANNELS`, treated by Algorithm A like color/linestyle/marker

**Meaning:** `facet_by` is not a special case. It is a fourth channel type in Algorithm A's resolution chain.

**Ratification:** Originally proposed in v1.0; realized via Phase 13.27 Commit 1 + 13.31 + 13.32.

**Source references:**
- `style.py:222` — `# legend entries. Used by Commit 2 (selection/weights vectors). AD-63, AD-64.`

---

### AD-64 — API surface: `facet_by='<channel>'` primary; `facet=True` legacy alias

**Phase:** 13.27.DF Commit 1 / 13.31 / 13.32 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §10 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> API surface for facet: `facet_by='<channel>'` primary + `facet=True` legacy alias + `<channel>_style='facet'` internal — all three accepted, collision is error

**Ratification:** Originally proposed in v1.0; preserved unchanged in v1.2.

**Source references:**
- `style.py:222` — same comment as AD-63

---

### AD-65 — Visual-channel budget: max 4 (3 visual + 1 spatial)

**Phase:** 13.27.DF Commit 2 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §7 + §10 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Visual-channel budget: max 4 encodings (3 visual + 1 spatial); 5+ channel cases refuse with actionable error

**Motivation:** 4 simultaneous visual dimensions is the practical readable maximum for physics plots. Beyond 4, the plot is uninterpretable. Actionable error guides the user.

**Ratification:** Originally proposed in v1.0; preserved unchanged in v1.2.

**Source references:**
- `channels.py:123` — `# AD-65/66/67: 4-channel non-facet cases intentionally omitted — they`
- `drawer.py:4176, 4527, 4944, 5302`
- `style.py:227` — `# Used by Commit 2. AD-65, AD-66.`

---

### AD-66 — Logical composition: AND for selections, MULTIPLY for weights

**Phase:** 13.27.DF Commit 2 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §10 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Logical composition: `selection ∧ selection_vector[i]` for filters; `weights × weights_vector[i]` for weights

**Meaning:** Base `selection` AND each vector element (restricts within base). Base `weights` TIMES each vector element (scales the base weight).

**Ratification:** Originally proposed in v1.0; preserved unchanged in v1.2.

**Source references:**
- `drawer.py:4176, 4527, 4944, 5302`
- `style.py:227`
- `tests/feature_taxonomy.py:754, 765`

---

### AD-67 — 1-element list kwargs silently degrade to scalar (cost-0 channel)

**Phase:** 13.27.DF Commit 2 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §10 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> 1-element list-valued kwargs silently degrade to scalar (cost-0 channel)

**Meaning:** `selection_vector=["sector==1"]` (1-element list) is treated identically to `selection="sector==1"` (scalar). No channel consumed. Avoids penalizing users who conditionally build lists.

**Ratification:** Originally proposed in v1.0; preserved unchanged in v1.2.

**Source references (17 occurrences — most widely cited non-AD-78 pattern):**
- `drawer.py:1121` — FORWARDED_NAMES `# ...(AD-67)`
- `drawer.py:1344, 1353` — `per AD-67: 1-element silently degrades to scalar`
- `drawer.py:1630` — `# AD-67: 1-element list silently degrades to scalar (cost 0,`
- `drawer.py:4176, 4527, 4944, 5302, 4779, 5160, 5292, 5852`
- `tests/test_phase_13_27_commit2_selection_weights.py:492` — `"""§9.CIO.7: 1-element list degrades silently (AD-67) — cost-0 channel."""`
- `tests/feature_taxonomy.py:754, 765`

---

### AD-68 — 2D faceting deferred to Phase E

**Phase:** 13.27.DF Commit 1 / 13.31 / 13.32 | **Source:** `PHASE_13_27_DF_v1_2_Proposal_SelectionWeightDeltaFacet.md` §10 + §13 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> 2D faceting deferred to Phase E — Phase 13.27 supports 1D facet only

**Motivation:** 2D faceting has substantial design effort with subtle semantic questions (ROW/COL ordering, figure-level vs axes-level layout, shared-axis contract in 2D). Reviewer Q5: *"AD-68 should be LOCKED — 2D facet is a substantial design effort, not casual extension."*

**Ratification:** Locked per reviewer Q5. Originally proposed in v1.0; preserved unchanged in v1.2.

**Source references:**
- `drawer.py:3691` — `# AD-68: ax provided per-subplot; selection already applied at top`
- `style.py:209` — `# extends to facet via channels.cycles.facet_max. AD-61..AD-68.`

---

## Phase 13.28.DF — Robust Data Handling (AD-69 to AD-77)

**Phase trigger:** Three production failure modes from Phase 13.26 real-data validation on TPC calibration scripts: (1) `inf` in expression (`y/x` with `x==0`) crashed matplotlib; (2) NaN in column produced silent `n=0`/empty histogram; (3) `stats['n']` reflected full selection even with `range=` set.

**Verbatim architect principle:**
> *"the user is not responsible for curating data produced by automated pipelines (reconstruction, online calibration, fit failures). dfdraw should be robust by default and configurable when the user wants strict mode."*
> *"do not cut PDF without outliers"* (2026-05-06)

---

### AD-69 — Centralized `_data_sanitize.py` module

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Centralized sanitization module `plots/_data_sanitize.py` — uniform handling across hist/hist2d/hexbin/profile/scatter

**Motivation:** All 5 plot types benefit from uniform NaN/inf semantics. Single implementation prevents drift.

**Ratification:** v1.0. Confirmed v1.1.

**Source references:**
- `plots/_data_sanitize.py:10` — module header: `- AD-69 (centralized sanitization module)`
- `plots/histogram.py:415, 1258, 1502`
- `plots/profile.py:486`
- `plots/scatter.py:176`
- `tests/test_data_sanitize_autorange.py:11` — test module header

---

### AD-70 — `nan_policy` default `'filter'`; alternatives `'warn'`, `'raise'`

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> `nan_policy` parameter — default `'filter'` (backward compat); alternatives `'warn'`, `'raise'`. Per-call kwarg + per-process style key

**Verbatim architect quote:** *"do not cut PDF without outliers"* (2026-05-06)

**Ratification:** v1.0 per architect Q1. Confirmed v1.1.

**Source references (21 occurrences — 4th most cited AD):**
- `plots/_data_sanitize.py:11` — module header: `- AD-70 (nan_policy default 'filter')`
- `drawer.py:1120, 1157, 1206, 1245, 4165, 4506, 4926, 5290, 6000` — FORWARDED_NAMES + entry points
- `plots/histogram.py:216, 415, 1173, 1258, 1422, 1502`
- `plots/profile.py:203, 486`
- `plots/scatter.py:53, 176`

---

### AD-71 — Counter keys always populated regardless of `nan_policy`

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Counter keys (`n_input`, `n_filtered`, `n_inf_*`, `n_nan_*`) always populated regardless of nan_policy. Additive — existing keys unchanged

**Motivation:** Diagnostic visibility even in `'filter'` mode for downstream programmatic inspection.

**Ratification:** v1.0 per architect Q5. Confirmed v1.1.

**Source references:**
- `plots/_data_sanitize.py:12` — module header: `- AD-71 (counters always populated)`
- `plots/histogram.py:477, 1281, 1511`
- `plots/profile.py:532`
- `plots/scatter.py:231`

---

### AD-72 — Hybrid autorange algorithm formal definition

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §4.1 + §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Hybrid autorange algorithm formal definition (§4.1) — combines robust window with `(min, max)` based on per-side outlier detection

**Motivation:** `(min, max)` destroyed by single outliers. Percentile clipping trims clean distributions arbitrarily. Hybrid: clean data → full range; outlier-bearing → robust bounds on affected side only.

**Verbatim architect:** *"do not cut PDF without outliers"*

**Ratification:** v1.0. Confirmed v1.1.

**Source references:**
- `plots/_autorange.py:11` — module header: `- AD-72 (hybrid algorithm formal definition)`

---

### AD-73 — Default autorange strategy `'hybrid'`

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Default autorange strategy `'hybrid'`. Alternatives: `'minmax'` (backward compat), `'percentile_99'`, `'percentile_95'`, `'robust_3mad'`, `'robust_4mad'`. Set via style key

**Verbatim architect motivation:** *"do not cut PDF without outliers"* — `'hybrid'` is the minimum-surprise default that does the right thing for both clean and outlier-bearing distributions.

**Ratification:** v1.0 per architect Q2. Confirmed v1.1.

**Source references:**
- `plots/_autorange.py:12, 20` — module header + `# Valid strategy preset names (AD-73)`
- `style.py:73, 78` — `# Phase 13.28.DF FIX1: autorange.* style keys (AD-73 / AD-77).` + default assignment
- `plots/histogram.py:455, 1263`
- `plots/profile.py:515`

---

### AD-74 — 2D autorange per-axis independent

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §4.2 + §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> 2D autorange per-axis independent — no cross-axis correlation in outlier decision (per architect Q7 2026-05-06)

**Verbatim architect:** *"Independent"* (Q7 2026-05-06)

**Ratification:** v1.0 per architect Q7. Confirmed v1.1.

**Source references:**
- `plots/_autorange.py:13, 258, 298` — module header + `per-axis independent — AD-74`
- `plots/histogram.py:1263`

---

### AD-75 — Backward compat: existing tests use explicit `range='minmax'`

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §6.1 + §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Backward compat — existing tests use explicit `range='minmax'` to lock pre-Phase-13.28 behavior (per architect Q10 2026-05-06)

**Verbatim architect:** *"In old test we can use explicitly old autorange"* (Q10 2026-05-06)

**Ratification:** v1.0 per architect Q10. Confirmed v1.1.

**Source references:** *(expressed in test annotations — no single inline AD-75 comment)*

---

### AD-76 — Strategy parameters tunable via style keys only in v1.0

**Phase:** 13.28.DF | **Source:** `PHASE_13_28_DF_v1_0_Proposal_RobustDataHandling.md` §AD table; confirmed v1.1 | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Strategy parameters (`k_robust=4.0`, `k_outlier=1.5`) tunable via style keys only in v1.0. Per-call strategy-parameter kwarg override deferred to Phase 13.29

**Motivation:** Keeps Phase 13.28 scope manageable. Style key tuning covers the production use case.

**Ratification:** v1.0. Confirmed v1.1.

**Source references:** *(no inline AD-76 comment)*

---

### AD-77 — Diagnostic stats keys always populated; `stats['n']` semantics locked

**Phase:** 13.28.DF v1.1 (NEW in v1.1) | **Source:** `PHASE_13_28_DF_v1_1_Proposal_RobustDataHandling.md` §AD table | **Date:** 2026-05-06+

**Decision text (verbatim):**
> Diagnostic stats keys (`autorange_used`, `autorange_strategy`) always populated; `autorange_strategy='explicit'` when user passes numeric range. `stats['n']` semantics: finite count after selection + sanitize, NOT clipped to range (§6.4)

**Motivation:** Without surfacing `autorange_used` and `autorange_strategy`, the hybrid autorange is opaque — production QA cannot verify what range was actually used. The `stats['n']` semantics clarification: `n` counts finite points after selection and sanitization; range filtering is visual only and does NOT reduce `n`.

**Origin:** Added in v1.1 after GPT4 #1 + #2 convergent P1 findings; architect overrode Claude40's "no revision needed" verdict.

**Ratification:** v1.1 per architect amendment post-review (2026-05-06).

**Source references:**
- `plots/_autorange.py:14, 152` — module header + `Caller stores in stats['autorange_used'] (AD-77).`
- `style.py:73` — `# Phase 13.28.DF FIX1: autorange.* style keys (AD-73 / AD-77).`
- `plots/histogram.py:455, 477, 1263, 1281`
- `plots/profile.py:515, 532`
- `tests/test_data_sanitize_autorange.py:380` — `n stats reflect post-sanitize count, NOT range-clipped count (per AD-77 / §6.4).`
- `tests/feature_taxonomy.py:863` — `"Stats keys autorange_used + autorange_strategy (AD-77)"`

---

## Phase 13.31.DF — `facet_by` column-name mode (AD-78)

**Phase trigger:** Production reproducer (M. Ivanov, 2026-05-12):
```python
adfSec.draw("dyp_I0345_rms:row", facet_by="side", ...)
# Phase 13.27 Commit 1: ValueError: facet_by must be one of (group_by, vector, quantiles)
# Phase 13.31: works — 2 subplots, each with 5 quantile-band overlays
```
The natural mental model for physicists is column-name semantics (matching ggplot2 `facet_wrap(~side)`).

---

### AD-78 — `facet_by` accepts column names (dual-path tagged union)

**Phase:** 13.31.DF | **Source:** `PHASE_13_31_DF_v1_0_Proposal_FacetByColumnName.md` §1 + §2; `AD_facet_by_dual_path.md` | **Date:** 2026-05-12

**Decision text (verbatim):**
> `facet_by` accepts DataFrame column names in addition to channel-name enum. Disambiguation order: channel-enum first, then column check. Channel-enum and `df.columns` are disjoint by construction.

**Motivation:** Direct production need. Validation moved to `_dispatch_faceted_render()` rather than `_PROFILE_COLUMN_REFERENCES` — this was a Sonnet P1 cross-review finding: adding `facet_by` to `_PROFILE_COLUMN_REFERENCES` would break every existing `facet_by="group_by"` call because Phase 13.30's validator raises if value not in `df.columns`.

**Ratification:** AD-78 signed 2026-05-12. Confirmed AD-78 numbering in cross-review (Sonnet, 2026-05-12).

**Source references (30 occurrences — most cited AD in codebase, 7 files):**
- `drawer.py:1450-1454` — `# Phase 13.31.DF (AD-78) NOTE: 'facet_by' is a tagged union... 'facet_by' must NOT be added to these tuples — Sonnet P1 catch in AD-78`
- `drawer.py:3241-3253` — full disambiguation algorithm comment block
- `drawer.py:3390, 3681, 3717, 3843` — column-mode facet implementation sites
- `drawer.py:1159, 1207` — FORWARDED_NAMES for hist, scatter
- `tests/test_phase_13_31_facet_by_column.py:13, 23, 44, 122, 160, 184, 189, 263` — test module header + test bodies
- `tests/test_phase_13_27_facet_refactor.py:200, 210, 214` — updated for AD-78
- `tests/feature_taxonomy.py:907, 911`

---

## Phase 13.32.DF — `group_by × quantiles` + symmetric `facet_by` binning (AD-79)

**Phase trigger:** Two production incidents: (A) `quantiles=` silently dropped when `group_by=` is set; (B) `facet_by='group_by'` ignores `group_by_bins/_quantiles`. Plus missing `facet_by_bins`/`facet_by_quantiles` API.

---

### AD-79 — Symmetric `facet_by_bins`/`facet_by_quantiles` apply to all plot types

**Phase:** 13.32.DF | **Source:** `PHASE_13_32_DF_v1_2_Proposal_GroupByQuantilesFacetBinning.md` §0 changelog + §3.3 | **Date:** 2026-05-14

**Decision text (verbatim):**
> Symmetric `facet_by_bins`/`facet_by_quantiles` apply to all plot types (profile, hist, hist2d, scatter). Extension of Phase 13.12 F3, implied by AD-78 column-name semantics.

**Motivation:** AD-78 established column-name faceting. `facet_by_bins`/`facet_by_quantiles` is the natural symmetric extension — if you can facet by a column, you should be able to bin that column for faceting, just as `group_by_bins`/`group_by_quantiles` bins the group_by column (Phase 13.12 F3). Hoisting binning to `_dispatch_faceted_render` gives single implementation across all 4 plot types.

**Ratification:** AD-79 signed 2026-05-14.

**Source references (22 occurrences — 3rd most cited AD, 4 files):**
- `drawer.py:1122, 1160, 1208, 1247` — FORWARDED_NAMES in all 4 draw methods
- `drawer.py:1274, 3398, 3634, 3726, 4167, 4518, 4774, 4928, 5156, 5294, 5888, 6002, 6145` — dispatcher implementation sites
- `tests/test_phase_13_32_groupby_quantiles_facet.py:20, 372`
- `tests/feature_taxonomy.py:929, 933`

---

## Phase 13.33.DF — Normalized Differential Profiles (AD-80 to AD-82)

**Phase trigger:** Architect's daily calibration workflow — comparing residual profiles between fills, epochs, track-selection cuts requires 3 manual steps today. MDA foundation (CHEP 2023): σ(A ⊖ A_ref) ≤ σ(A) ⊕ σ(A_ref) — differential map is alarm-grade signal.

**Verbatim architect quotes (2026-05-16, typos preserved):**
> *"Deltas are very useful — only we should invent better user interface which will look natural."*
> *"Has to be supported from beginning — also facet_by should be supported. We should not postpone proper solution. Postponing means more work."*
> *"Yes we need pull mode also."*

---

### AD-80 — Reference convention: `vector[0]` = signal, `vector[1]` = reference

**Phase:** 13.33.DF | **Source:** `PHASE_13_33_DF_v1_1_Proposal_NormalizedDifferentialProfiles.md` §AD table | **Date:** 2026-05-16+

**Decision text (verbatim):**
> Reference convention: `vector[0]` = new/signal, `vector[1]` = reference. `delta = v[0] − v[1]`, `ratio = v[0] / v[1]`. Matches `"[dy_new, dy_ref]:row"` and ROOT `h_data.Divide(h_mc)`.

**Motivation:** Physicist's natural ordering: subject first, reference second. Matches ROOT `h_data.Divide(h_mc)` convention.

**Version history:** AD number renumbered from AD-70 to AD-80 in v1.1 (AD-69..77 taken by Phase 13.28).

**Ratification:** Architect D1 2026-05-16.

**Source references (26 occurrences — 2nd most cited AD, 6 files):**
- `plots/profile.py:1804, 1824` — `AD-80 sign convention: stats_0 is the signal (vector[0]), stats_1 is the reference`
- `drawer.py:2280` — `# Per-curve label: AD-80 — signal first, reference second.`
- `drawer.py:5511` — `# (d) Exactly 2 vector elements required (AD-80: vector[0]=signal,`
- `style.py:241` — `# AD-80 fixes sign convention (vector[0]=signal, vector[1]=reference; delta = v[0] − v[1]).`
- `tests/test_normalize.py:648, 652, 668` — `"""§9.NSC.1 (AD-80 LOCK): when vector[0] mean > vector[1] mean, delta must be positive"""` + `f"AD-80 SIGN VIOLATION:..."`
- `tests/feature_taxonomy.py:1049`

---

### AD-81 — `group_by` + `facet_by` both in scope for v1.0; no deferral

**Phase:** 13.33.DF | **Source:** `PHASE_13_33_DF_v1_1_Proposal_NormalizedDifferentialProfiles.md` §AD table + §3.6 + §3.7 | **Date:** 2026-05-16+

**Decision text (verbatim):**
> `group_by` + `facet_by` both in scope for v1.0. No deferral. Per-group differential from day one.

**Verbatim architect quote:** *"Has to be supported from beginning — also facet_by should be supported. We should not postpone proper solution. Postponing means more work."*

**Version history:** AD number renumbered from AD-71 to AD-81 in v1.1.

**Ratification:** Architect D2 2026-05-16.

**Source references (10 occurrences):**
- `drawer.py:2189` — `see AD-81 stats contract)`
- `drawer.py:2434, 2457, 2462, 2787`
- `style.py:242` — `# AD-81 covers group_by + facet_by composition (per-group differential, K×2 facet grid).`
- `tests/test_normalize.py:167, 536`
- `tests/test_phase_13_34_df_m2_robustness.py:140`

---

### AD-82 — `normalize="pull"` with ±1σ, ±2σ bands

**Phase:** 13.33.DF | **Source:** `PHASE_13_33_DF_v1_1_Proposal_NormalizedDifferentialProfiles.md` §AD table + §3.5 | **Date:** 2026-05-16+

**Decision text (verbatim):**
> `normalize="pull"` included. Formula: `(v[0] − v[1]) / √(σ₀²/n₀ + σ₁²/n₁)`. With ±1σ, ±2σ bands.

**Motivation:** Statistical significance of the differential. The ±1σ and ±2σ bands provide immediate visual reference lines at standard significance thresholds.

**Verbatim architect quote:** *"Yes we need pull mode also."*

**Version history:** AD number renumbered from AD-72 to AD-82 in v1.1.

**Ratification:** Architect D3 2026-05-16.

**Source references:**
- `plots/profile.py:1982` — `# Phase 13.33.DF: Normalize-panel rendering (AD-82 pull bands; AD-80 ref line)`
- `style.py:243, 270` — `# AD-82 covers pull mode formula. Pull-mode bands (AD-82): ±1σ and ±2σ shaded regions`
- `tests/test_normalize.py:389` — `# Pull errors must be exactly 1.0 (AD-82 — pull is already in σ).`
- `tests/feature_taxonomy.py:1021`

---

---

# ─────────────────────────────────────────────────────────────────────────────
# AD-N/PHASE FORMAT — Phase 13.34.DF onward
# ─────────────────────────────────────────────────────────────────────────────

## AD-1/13.34.DF — Capability matrix updated at every phase end

**Phase:** 13.34.DF | **Date:** 2026-05-18 | **Original notation:** Q2

**Decision:** The capability matrix must be updated at the end of every phase. Registry update is part of every phase commit checklist.

**Motivation:** Phase 13.34 established the capability matrix as a live project artifact, not a periodic snapshot. Letting it drift between phases was identified as a governance gap — reviewers could not verify coverage claims.

**Ratification:** Architect Q2. `PHASE_13_34_DF_v1_0_Proposal_CapabilityMatrixRefresh.md` §10.

**Source:** `tests/feature_taxonomy.py`, `tests/test_layer_classification.py`

---

## AD-1/13.35.DF — `group_by_bins` + `hist_norm` must work on `hist()`

**Phase:** 13.35.DF | **Date:** 2026-05-20 | **Original notation:** Production call verbatim

**Decision:** `group_by_bins=` and `hist_norm=` must work on `hist()`. The acceptance criterion is that the architect's production call no longer raises `AttributeError`.

**Motivation — architect production call (2026-05-20, verbatim):**
```python
adf.draw("dyp_I6-dyp_recoV2", selection="(detType==1)&(sec<9)",
         type="hist", group_by="z", group_by_bins=5,
         min_entries=25, facet_by="sec")
# Was: AttributeError: Polygon.set() got an unexpected keyword argument 'group_by_bins'
```

**Ratification:** Architect production call. `PHASE_13_35_DF_v1_3_Proposal_HistGroupByNorm.md` §3.1.

**Source:** `plots/histogram.py`, `drawer.py:_HIST_FORWARDED_NAMES`

---

## AD-1/13.36.DF — User style kwargs take priority over channel auto-cycle

**Phase:** 13.36.DF | **Date:** 2026-05-20 | **Original notation:** §3.1 Priority rule

**Decision:** User-specified per-call style kwargs take priority over channel auto-assigned cycle values. Applied uniformly to ALL groups in the call. `None` = user did not pass. Non-`None` = user explicitly passed; apply uniformly.

**Motivation — architect production call (2026-05-18, verbatim):**
```python
adf.draw("dyp_I0:row", group_by="sec", color="red")
# Expected: all groups rendered red
# Was: only first group red; rest reverted to palette cycling
```

**Implementation pattern:** `_user_color`, `_user_marker`, `_user_markersize` as named params (default `None`); `is None` check before palette/cycle assignment. Named-param forwarding, not kwargs pop.

**Ratification:** §3.1 architect decision 2026-05-20; Sonnet53_R2 Option A architect-greenlit. `PHASE_13_36_DF_v1_2_Proposal_UserStyleOverride.md` §3.1, §5.

**Source:** `plots/profile.py:_draw_profile_grouped`, `plots/histogram.py:_draw_hist_grouped`

---

## AD-1/13.37.DF — BUG-016 retained in PHASE_NEXT_STEPS

**Phase:** 13.37.DF | **Date:** 2026-05-21 | **Original notation:** CP1-11 + architect sign-off

**Decision:** BUG-016 (`_interval_sort_key` lexicographic sort on interval labels) is kept in PHASE_NEXT_STEPS rather than fixed in Phase 13.37.

**Verbatim architect quote (2026-05-21):** *"Yes. I added it and I want to have it there."*

**Ratification:** Explicit architect retention sign-off. `PHASE_13_37_DF_v1_1_Proposal.md` §5, CP1-11.

**Source:** `plots/profile.py`

---

## AD-2/13.37.DF — Poisson error bars on `hist()` (`hist_errors=True`)

**Phase:** 13.37.DF | **Date:** 2026-05-21 | **Original notation:** Item 4

**Decision:** `hist_errors=True` on `hist()` adds Poisson ±√N error bars. Available on ungrouped, grouped (non-stacked), and faceted paths. Composition with `group_by` and `facet_by` in scope.

**Motivation:** Physics histograms require statistical error visualization. Poisson errors (±√N) are the standard for count distributions.

**Ratification:** `PHASE_13_37_DF_v1_1_Proposal.md` §6.

**Source:** `plots/histogram.py`

---

## AD-3/13.37.DF — Per-group linestyle cycling (`linestyle_cycle=True`)

**Phase:** 13.37.DF | **Date:** 2026-05-21 | **Original notation:** Item 5

**Decision:** `linestyle_cycle=True` on `hist()` cycles linestyles alongside color within a group_by call. Respects AD-1/13.36.DF explicit-kwarg precedence — user-passed `linestyle=` overrides the cycle.

**Ratification:** `PHASE_13_37_DF_v1_1_Proposal.md` §7.

**Source:** `plots/histogram.py`

---

## AD-1/13.38.DF — `_process_color()` dispatch: column-name check before `to_rgba()`

**Phase:** 13.38.DF | **Date:** 2026-05-22 | **Original notation:** CP0-1 (3-reviewer convergence)

**Decision:** In `_process_color()`, the DataFrame column-name check MUST precede `to_rgba()` conversion. `to_rgba('b')` succeeds for matplotlib blue regardless of `df.columns` membership — without this ordering, columns named after matplotlib colors ('b', 'g', 'r', etc.) are silently misinterpreted as fixed colors.

**Rejected alternative:** `to_rgba()` first — rejected because `to_rgba('b')` returns RGBA for matplotlib blue, meaning a column named 'b' would never reach the column-name path.

**Ratification:** 3-reviewer convergence (Opus2, Sonnet53_R2, Sonet50). Backward-compat lock test §9.ECM.6. `PHASE_13_38_DF_v1_1_ScatterEnhancements_Proposal.md` §4.

**Source:** `plots/scatter.py:_process_color`

---

## AD-2/13.38.DF — Scatter error bars (`xerr=`, `yerr=`)

**Phase:** 13.38.DF | **Date:** 2026-05-22 | **Original notation:** Item 2

**Decision:** `scatter()` gains `xerr=` and `yerr=` column-expression parameters. NaN/inf in error columns subject to `nan_policy`. `yerr=` alone is the opt-in (simplified later in AD-1/13.42.DF-FIX1 — `use_errors=True` no longer required). [Annotation added 2026-06-04: original Phase 13.38 spec required `use_errors=True` alongside `yerr=`; architect R3 simplified this.]

**Ratification:** `PHASE_13_38_DF_v1_1_ScatterEnhancements_Proposal.md` §3.

**Source:** `plots/scatter.py`

---

## AD-3/13.38.DF — Expression-based `color=` and `marker=` for scatter

**Phase:** 13.38.DF | **Date:** 2026-05-22 | **Original notation:** Item 3

**Decision:** `scatter()` accepts column-name strings for `color=` and `marker=` (per-point encoding). Dispatch follows AD-1/13.38.DF order: column-name check first, then `to_rgba()`.

**Ratification:** `PHASE_13_38_DF_v1_1_ScatterEnhancements_Proposal.md` §4.

**Source:** `plots/scatter.py`

---

## AD-1/13.39.DF — 2D Profile (`z:y:x` → `pcolormesh`)

**Phase:** 13.39.DF | **Date:** 2026-05-23 | **Original notation:** Item 1

**Decision:** `draw_profile2d()` dispatched when `colon_count==2` in the expression. `scipy.stats.binned_statistic_2d` backend. `range=` as single-level outer list `[x_range, y_range]`. `group_by` raises clean `ValueError` (explicit scope boundary).

**Ratification:** `PHASE_13_39_DF_v1_2_Profile2D_TimeAxis_Scatter3D_Proposal.md` §2.

**Source:** `drawer.py`, `plots/profile.py`

---

## AD-2/13.39.DF — Time Axis dtype auto-detection

**Phase:** 13.39.DF | **Date:** 2026-05-23 | **Original notation:** Item 2, CP1-4/N3

**Decision:** `time_format=` auto-detects dtype: if `np.issubdtype(x_data.dtype, np.datetime64)` → `mdates.date2num(x_data)`; else unit='s' numeric conversion. The two paths (datetime64 and epoch-seconds) are distinct and must not be conflated.

**Ratification:** CP1-4/N3 resolution. `PHASE_13_39_DF_v1_2_Profile2D_TimeAxis_Scatter3D_Proposal.md` §3.

**Source:** `plots/profile.py`, `drawer.py`

---

## AD-3/13.39.DF — Scatter3D (`type='scatter3d'`)

**Phase:** 13.39.DF | **Date:** 2026-05-23 | **Original notation:** Item 3

**Decision:** `type='scatter3d'` dispatches `draw_scatter3d()`. `mpl_toolkits.mplot3d` backend. Stats dict locks `mean_x`, `mean_y`, `mean_z` all to 1e-9. scipy is a required dependency — no fallback.

**Ratification:** `PHASE_13_39_DF_v1_2_Profile2D_TimeAxis_Scatter3D_Proposal.md` §4.

**Source:** `drawer.py`

---

## AD-1/13.40.DF — Cumulative histogram via matplotlib native `cumulative`

**Phase:** 13.40.DF | **Date:** 2026-05-24 | **Original notation:** Design choice §1

**Decision:** Binned CDF implemented via matplotlib's native `ax.hist(cumulative=±1)`. Not a post-processing step. Matches ROOT `TH1::Draw("cumulative")`. Composes with `hist_norm`/`group_by`/`facet_by`/`stacked`.

**Ratification:** `PHASE_13_40_DF_v1_2_CumulativeHist_Proposal.md` §1.

**Source:** `plots/histogram.py`

---

## AD-2/13.40.DF — `hist_errors=True` + `cumulative` raises `NotImplementedError`

**Phase:** 13.40.DF | **Date:** 2026-05-24 | **Original notation:** M5 correctness guard

**Decision:** `hist_errors=True` combined with `cumulative=True` or `cumulative=-1` raises `NotImplementedError`. Binned CDF with Poisson error bars is statistically ill-defined. Explicit guard with diagnostic message.

**Ratification:** `PHASE_13_40_DF_v1_2_CumulativeHist_Proposal.md` §4, item 6.

**Source:** `plots/histogram.py`

---

## AD-1/13.41.DF — ROW/COL/FIGID convention LOCKED

**Phase:** 13.41.DF | **Date:** 2026-05-25 | **Original notation:** §3 interface, locked v1.2

**Decision:** `facet_by=['ROW', 'COL']` syntax with `FIGID` as figure-level grouping channel. ROW = subplot rows within a figure, COL = subplot columns, FIGID = separate figures. Convention locked in v1.2 and carried unchanged through v1.6.

**Ratification:** `PHASE_13_41_DF_v1_6_RowColumnFigIDFaceting_Proposal.md` §1–§4.

**Source:** `drawer.py`, `facet.py`

---

## AD-2/13.41.DF — N-D faceted return contract

**Phase:** 13.41.DF | **Date:** 2026-05-25 | **Original notation:** §3 return type, CP2-3

**Decision:** N-D faceted calls with `FIGID` return `(List[Figure], List[axes_2d], List[stats_dict])`. Single-figure faceted calls return `(fig, axes_array, stats)`. The deviation from the standard 3-tuple is explicit and prominently documented.

**Ratification:** `PHASE_13_41_DF_v1_6_RowColumnFigIDFaceting_Proposal.md` §3.

**Source:** `drawer.py`

---

## AD-3/13.41.DF — `share_x`/`share_y`/`share_across_figures` defaults

**Phase:** 13.41.DF | **Date:** 2026-05-25 | **Original notation:** §4, CP0-1

**Decision:** `share_x='row'` (default), `share_y='col'` (default), `share_across_figures=True` (default). Dispatch dict `{'all': True, 'row': 'row', 'col': 'col', 'none': False}` — symmetric for both axes.

**Ratification:** `PHASE_13_41_DF_v1_6_RowColumnFigIDFaceting_Proposal.md` §4.

**Source:** `drawer.py`, `facet.py`

---

## AD-1/13.42.DF — Single `fit=` kwarg; no convenience top-level kwargs

**Phase:** 13.42.DF | **Date:** 2026-05-22 | **Original notation:** Q-B (architect)

**Decision:** All per-fit configuration travels in the dict spec. Single kwarg surface: `fit=`. No `fit_range=`, `fit_initial=`, or other convenience top-level kwargs.

**Motivation:** v1.0 was rejected by architect on this point. The unified `fit=` surface is cleaner and composable with the vector convention.

**Ratification:** Architect Q-B. `PHASE_13_42_DF_v1_4_InlineFits_Proposal.md` §2 v1.0→v1.1.

**Source:** `drawer.py`

---

## AD-2/13.42.DF — `fit=` follows standard Phase 13.16 vector convention

**Phase:** 13.42.DF | **Date:** 2026-05-22 | **Original notation:** Q-A (architect)

**Decision:** scalar → broadcast to all curves; list → per-curve inner pairing via N:1/N:N broadcasting. Per-channel different fits IS in v1.0 scope.

**Verbatim architect quote:** *"exactly the same as for vectors ... This is our standard, we should not change it."*

**Ratification:** Architect Q-A. `PHASE_13_42_DF_v1_4_InlineFits_Proposal.md` §2, §3.4.

**Source:** `drawer.py`, `plots/fits.py`

---

## AD-3/13.42.DF — scipy.optimize.curve_fit only; lmfit dropped

**Phase:** 13.42.DF | **Date:** 2026-05-22 | **Original notation:** Q-3 (architect)

**Decision:** scipy.optimize.curve_fit is the only fit engine. lmfit dropped.

**Verbatim architect quote:** *"adds soft dependency for marginal benefit."*

**Rejected alternative:** lmfit — rejected by architect.

**Ratification:** Architect Q-3. `PHASE_13_42_DF_v1_4_InlineFits_Proposal.md` §2, engine table.

**Source:** `plots/fits.py`

---

## AD-4/13.42.DF — `stats['fit']` canonical shape LOCKED

**Phase:** 13.42.DF | **Date:** 2026-05-22 | **Original notation:** CP1-3, v1.3 lock

**Decision:** `stats['fit']` canonical shape: outer list = curves (render order); inner list = fits per curve. With group_by/facet_by: dict-keyed.

**Ratification:** v1.3 panel lock (CP1-3). `PHASE_13_42_DF_v1_4_InlineFits_Proposal.md` §3.5.

**Source:** `plots/fits.py`, `drawer.py`

---

## AD-5/13.42.DF — Predefined fit registry minimum set

**Phase:** 13.42.DF | **Date:** 2026-05-22 | **Original notation:** OQ1, locked v1.3

**Decision:** Predefined registry minimum set: gauss/gaussian, linear, pol0–pol5, expo/exponential, lorentz/lorentzian, powerlaw. Deferred: landau, crystalball, breitwigner.

**Verbatim architect quote:** *"can be done later."*

**Ratification:** OQ1 locked at v1.3. `PHASE_13_42_DF_v1_4_InlineFits_Proposal.md` §12.

**Source:** `plots/fits.py:_initialize_registry()`

---

## AD-6/13.42.DF — Initial-parameter resolution order (4-tier)

**Phase:** 13.42.DF | **Date:** 2026-05-22 | **Original notation:** OQ2, v1.2 lock

**Decision:** Initial-parameter resolution order: (1) user `initial` → (2) user `guess` callable → (3) registry heuristic → (4) scipy default + warning.

**Ratification:** OQ2 locked at v1.2. `PHASE_13_42_DF_v1_4_InlineFits_Proposal.md` §3.3.

**Source:** `plots/fits.py`

---

## AD-1/13.42.DF-FIX1 — `yerr=` alone is opt-in for scatter fits

**Phase:** 13.42.DF-FIX1 | **Date:** 2026-05-26 | **Original notation:** R3 (architect MODIFY)

**Decision:** `yerr="col"` alone is the opt-in for scatter fit error weighting. `use_errors=True` NOT required when `yerr=` is provided.

**Verbatim architect quote:** *"optional, used if provided."*

**Ratification:** Architect R3 modification. `PHASE_13_42_DF_FIX1_v1_2_Proposal.md` §3.3.

**Source:** `plots/scatter.py`

---

## AD-2/13.42.DF-FIX1 — stacked + group_by + fit → N per-group fits

**Phase:** 13.42.DF-FIX1 | **Date:** 2026-05-26 | **Original notation:** R4 (architect MODIFY)

**Decision:** stacked + group_by + fit produces N fits (one per group_by group). Stacking is purely visual and does NOT alter fit targets.

**Verbatim architect quote:** *"fit all figures, all gb."*

**Ratification:** Architect R4 modification. `PHASE_13_42_DF_FIX1_v1_2_Proposal.md` §3.4.

**Source:** `plots/histogram.py`, `plots/fits.py`

---

## AD-3/13.42.DF-FIX1 — `fit_textbox_kwargs` LOCKED including per-call fontsize

**Phase:** 13.42.DF-FIX1 | **Date:** 2026-05-26 | **Original notation:** R5 (architect OK with emphasis)

**Decision:** `fit_textbox_kwargs` interface locked. Per-call `fontsize` override must work. Regression test F.33 added to guard it.

**Verbatim architect quote:** *"but we need also font size working."*

**Ratification:** Architect R5 emphasis. `PHASE_13_42_DF_FIX1_v1_2_Proposal.md` §3.5.

**Source:** `plots/_fit_render.py`

---

## AD-1/13.43.DF — summary_fit main goal: quick prototyping

**Phase:** 13.43.DF | **Date:** 2026-05-27 | **Original notation:** Architect framing v0→v0.1

**Decision:** MAIN GOAL is quick prototyping — sensible defaults over many knobs. Sophistication is the user's responsibility, not dfdraw's. Two pad kinds, non-exclusive: table and parameter-trend plot. Auto-overflow to new figure when capacity exceeded. Heatmap explicitly rejected.

**Verbatim architect quotes (2026-05-27):**
- *"quick prototyping — sensible defaults > many knobs. Sophistication is the user's responsibility, not dfdraw's."*
- *"I hate heatmap — I do not see values."*

**Ratification:** Architect v0→v0.1 framing + Q-B1. `PHASE_13_43_DF_v1_1_SummaryFit_Proposal.md` §0.

**Source:** `plots/_summary_fit.py`

---

## AD-2/13.43.DF — `draw()` return contract unchanged; summary inside `stats`

**Phase:** 13.43.DF | **Date:** 2026-05-27 | **Original notation:** §3.2 return contract

**Decision:** `draw()` returns exactly `(fig, ax, stats)` 3-tuple — unchanged. Phase 13.43 attaches summary figures only inside `stats['summary_fit']`. No change to the public return contract.

**Ratification:** Architect 2026-05-27. `PHASE_13_43_DF_v1_1_SummaryFit_Proposal.md` §3.2.

**Source:** `drawer.py`, `plots/_summary_fit.py`

---

## AD-3/13.43.DF — summary_fit data format controlled via style key

**Phase:** 13.43.DF | **Date:** 2026-05-27 | **Original notation:** C-10, architect override

**Decision:** `stats['summary_fit']['data']` ships alongside figures. Default format = dict; opt-in pandas via `style['summary_fit.data_format'] = 'pandas'`. Public `fit_results_to_df()` rejected in favour of style-controlled format.

**Ratification:** Architect override of panel recommendation (Sonet50). `PHASE_13_43_DF_v1_1_SummaryFit_Proposal.md` C-10.

**Source:** `plots/_summary_fit.py`

---

## AD-4/13.43.DF — `summary_fit` is outer-layer consumed; not in FORWARDED_NAMES

**Phase:** 13.43.DF | **Date:** 2026-05-27 | **Original notation:** P1-2

**Decision:** `summary_fit` is consumed at top-level dispatcher before `_dispatch_faceted_render`. It MUST NOT be in `_*_FORWARDED_NAMES`. `fit_textbox_kwargs` IS forwarded (Pattern B). This distinction — Pattern A (outer-consumed) vs Pattern B (forwarded) — is locked.

**Ratification:** P1-2 (Claude48 + Sonnet53_R2). `PHASE_13_43_DF_v1_1_SummaryFit_Proposal.md` P1-2.

**Source:** `drawer.py`

---

## AD-5/13.43.DF — Faceted stats aggregation: Option A

**Phase:** 13.43.DF | **Date:** 2026-05-27 | **Original notation:** P1-3, architect V2

**Decision:** `_dispatch_faceted_render` aggregates per-cell `stats[(row,col)]['fit']` into a top-level `stats['fit']` flat list before returning. Both top-level and per-cell exist (additive). Phase 13.42 D4 per-cell contract preserved.

**Verbatim architect quote (V2):** *"cleaner option, do not postpone."*

**Rejected alternative:** Option B (caller aggregates) — rejected per architect V2.

**Ratification:** Architect V2. `PHASE_13_43_DF_v1_1_SummaryFit_Proposal.md` P1-3, §4.2.0.

**Source:** `drawer.py:_dispatch_faceted_render`

---

## AD-6/13.43.DF — Kwarg renamed `summary_pad` → `summary_fit`

**Phase:** 13.43.DF | **Date:** 2026-05-27 | **Original notation:** OQ-A1 (architect)

**Decision:** Kwarg renamed `summary_pad` → `summary_fit` throughout. `stats['summary_fit']` is the extension key.

**Ratification:** Architect OQ-A1. `PHASE_13_43_DF_v1_1_SummaryFit_Proposal.md` §0.

**Source:** `drawer.py:summary_fit=`, `plots/_summary_fit.py`

---

## AD-7/13.43.DF — `same=True` replace mode for summary_fit

**Phase:** 13.43.DF | **Date:** 2026-05-27 | **Original notation:** OQ-A2 (architect "OK")

**Decision:** `same=True` → replace mode: each `draw(same=True)` replaces previous `stats['summary_fit']`. Accumulate mode deferred.

**Ratification:** Architect OQ-A2 approval. `PHASE_13_43_DF_v1_1_SummaryFit_Proposal.md` §3.11 + §0.

**Source:** `drawer.py`

---

## AD-1/13.46.DF — Faceted scatter `range=`: shared-global view

**Phase:** 13.46.DF | **Date:** 2026-05-28 | **Original notation:** §2.1 Option-1

**Decision:** For faceted scatter: `range=` applies the shared-global view — a single range computed across all facet cells, each cell filters its own points to that global range, shared axes autoscale to the union of filtered data. Prevents last-cell-wins artifact.

**Ratification:** §2.1 Option-1. `PHASE_13_46_DF_v1_0_AuditFixes_Proposal.md` §2 footnote.

**Source:** `plots/scatter.py`, `drawer.py`

---

## AD-1/13.46.DF-FIX1 — Scatter `range=` removes points (point filter)

**Phase:** 13.46.DF-FIX1 | **Date:** 2026-05-28 | **Original notation:** Architect ruling

**Decision:** Scatter `range=` removes/filters out-of-range points (a point filter), consistent with how `hist`/`profile` `range=` excludes points from binning. It does NOT merely clip the view. `stats_dict` is computed AFTER the filter — honest counts.

**Motivation:** Semantic consistency across all plot types. Clipping the view would leave misleading stats (n counts points outside the visible range).

**Ratification:** Architect ruling 2026-05-28. `PHASE_13_46_DF_FIX1_Code_Review_Request.md` §1–§3.

**Source:** `plots/scatter.py`

---

## AD-1/13.48.DF — Tier 1 visual testing: primitive-only, renderer-free

**Phase:** 13.48.DF | **Date:** 2026-05-30 | **Original notation:** ⚑ AUTHOR DECISION N-2 (architect delegated)

**Decision:** Tier 1 only: primitive-only, renderer-free, deterministic, backend-independent. New `visual_primitive` layer in `feature_taxonomy.py` distinct from `invariance`/`smoke`. Tier 2 (text-extent, overlap, clipping — needs real renderer) is out of scope, gated behind a future phase.

**Ratification:** ⚑ AUTHOR DECISION N-2 — architect delegated. `PHASE_13_48_DF_v1_4_VisualTesting_Proposal.md` §0.

**Source:** `tests/feature_taxonomy.py`, `tests/test_layer_classification.py`, `tests/test_phase_13_48_df_visual_testing.py`

---

## AD-1/13.49.DF — Explicit `tests:[list]` per feature; no grandfathering

**Phase:** 13.49.DF | **Date:** 2026-05-28 | **Original notation:** §3, Option A, panel 9×[!]

**Decision:** Each feature in `feature_taxonomy.py` carries `"tests": [explicit node-ID list]` — a direct link, not pattern matching. No grandfathering — M.1 must pass on commit.

**Ratification:** Option A, Sonet50 recommendation, 9×[!] panel. `PHASE_13_49_DF_v1_2_CapabilityMatrixTraceability_Proposal.md` §3.

**Source:** `tests/feature_taxonomy.py`, `tests/test_meta_capability_matrix.py`

---

## AD-2/13.49.DF — `KNOWN_UNCLAIMED` governance

**Phase:** 13.49.DF | **Date:** 2026-05-28 | **Original notation:** §3.7, v1.2

**Decision:** Bounded, versioned allow-list for tests classified in `TEST_LAYERS` but not yet claimed by a feature. Required fields: `reason` ≥ 10 chars, valid `target_phase`. Growth discipline: new entries require reviewer justification at commit. Visual-primitive tests NEVER enter `KNOWN_UNCLAIMED` — must always be claimed by a feature.

**Ratification:** v1.2 panel. `PHASE_13_49_DF_v1_2_CapabilityMatrixTraceability_Proposal.md` §3.7.

**Source:** `tests/test_meta_capability_matrix.py`

---

## AD-3/13.49.DF — Visual tests claimable by any feature category

**Phase:** 13.49.DF | **Date:** 2026-05-28 | **Original notation:** M.4 relaxation, v1.2

**Decision:** Visual tests can be claimed by ANY feature category (`FIT.*`, `PROF.*`, `HIST.*`, `VISUAL.*`) — not restricted to `VISUAL.*` only. Visual evidence is orthogonal; any feature can add a V-check.

**Ratification:** v1.2 M.4 relaxation. `PHASE_13_49_DF_v1_2_CapabilityMatrixTraceability_Proposal.md` §3.7, M.4.

**Source:** `tests/test_meta_capability_matrix.py`

---

## AD-1/13.50.DF — `fit.text_format` removed; split into value/error format [BREACH]

**Phase:** 13.50.DF | **Date:** 2026-05-30 | **Original notation:** [BREACH], §3.3

**Decision:** Single `fit.text_format='.4g'` style key removed. Replaced by `fit.value_format` (default `.2g`) and `fit.error_format` (default `.1g`). Physics convention: errors → 1 sig fig; values → matched to error's decimal place.

**Ratification:** [BREACH] ratified. `PHASE_13_50_DF_v2_5_FitRenderingOverhaul_Proposal.md` §3.3; `PHASE_13_50_DF_CRR_v1_0.md` §2.1.

**Source:** `style.py`, `plots/_fit_render.py`

---

## AD-2/13.50.DF — `summary_fit.precision` removed; `precision_mode='physics'` [BREACH]

**Phase:** 13.50.DF | **Date:** 2026-05-30 | **Original notation:** [BREACH], §3.2

**Decision:** `summary_fit.precision` style key removed. Replaced by `fit.value_format`/`fit.error_format` + `precision_mode='physics'`. `precision_mode='physics'`: error rounded to 1 sig fig, value matched to error's decimal place.

**Ratification:** [BREACH] ratified. `PHASE_13_50_DF_v2_5_FitRenderingOverhaul_Proposal.md` §3.2; `PHASE_13_50_DF_CRR_v1_0.md` §2.2.

**Source:** `style.py`, `plots/_summary_fit.py`

---

## AD-3/13.50.DF — `_DISPLAY_NAMES` render-only map in `_fit_render.py`

**Phase:** 13.50.DF | **Date:** 2026-05-30 | **Original notation:** §3.1

**Decision:** `_DISPLAY_NAMES` dict maps canonical parameter names (from `fits.py` signatures) to display names for textbox rendering. Lives in `_fit_render.py`, NOT in `fits.py`. No changes to `fits.py` signatures. Example: `'slope'→'p1'`, `'intercept'→'p0'` (ascending-powers convention: c0 = constant = intercept, c1 = x-coeff = slope).

**Ratification:** `PHASE_13_50_DF_v2_5_FitRenderingOverhaul_Proposal.md` §3.1.

**Source:** `plots/_fit_render.py`

---

## AD-4/13.50.DF — `legend=` polymorphic + `show_legend=` permanent back-compat

**Phase:** 13.50.DF | **Date:** 2026-05-30 | **Original notation:** §3.4 + §3.1 back-compat rule

**Decision:** `legend=` accepts `True`/`False`/`'shared'`/`'first'`/dict. `show_legend=` retained as permanent back-compat parallel — NOT deprecated, NOT removed. If both passed, `legend=` wins. No warning emitted. Back-compat guarantee is permanent (not time-limited).

**Ratification:** `PHASE_13_50_DF_v2_5_FitRenderingOverhaul_Proposal.md` §3.4.

**Source:** `drawer.py`, `plots/_legend.py`

---

## AD-5/13.50.DF — `summary_fit.placement` — 3 modes

**Phase:** 13.50.DF | **Date:** 2026-05-30 | **Original notation:** §3.5

**Decision:** Three placement modes:
- `'figure'` — separate Figure object returned in `stats['summary_fit']`
- `'subfigure'` — per-panel inset axes showing **only that panel's fits** (per-panel slices, NOT full-table copies per panel)
- `'pad'` — GridSpec pad column pre-planned before `plt.subplots` (immutable post-creation); requires pre-planning at top of `_dispatch_faceted_render`

`ax` returned to caller is always the main-plot axes array. Pad axes not in `ax`; reachable via `stats['summary_fit']` or by walking `fig.axes`.

**Ratification:** `PHASE_13_50_DF_v2_5_FitRenderingOverhaul_Proposal.md` §3.5.

**Source:** `drawer.py`, `plots/_summary_fit.py`

---

## AD-6/13.50.DF — F19 (textbox-bbox-overlap) architecturally deferred to Phase 13.5X

**Phase:** 13.50.DF | **Date:** 2026-05-30 | **Original notation:** §0 Note + §3.8

**Decision:** F19 (Tier 2 textbox-bbox-overlap test that proves the spacing bug is fixed) is architecturally deferred to Phase 13.5X. Phase 13.50 green is necessary but not sufficient evidence for the spacing bug being cured. Tier 2 requires `fig.canvas.get_renderer()` draw cycles that the Phase 13.48 framework does not yet support.

**Motivation:** The motivating bug — architect-flagged *"problems only with spacing of the fits in the latest test"* (2026-05-30) — is empirically addressed by this phase's API surface. The regression lock lands in 13.5X.

**Ratification:** `PHASE_13_50_DF_v2_5_FitRenderingOverhaul_Proposal.md` §0 Note + §3.8.

**Source:** `tests/` (future Phase 13.5X)

---

## Phase 13.119.DF — STYLE-1a: legend entry font size as a style setting (AD-1/13.119.DF)

**Phase trigger:** PHASE_13_119 Common STYLE Audit v0.7 (STYLE-1a: narrowly defined entry-font roles at unchanged effective values) and the Common Presentation Policy and Style v0.3 (with its ratification ledger), with the Architect's selection CP-D08 = A (STYLE-1a exposes exact font sizes only; automatic legend fitting is a later, separately approved step). Proposal `PHASE_13_119_DF_STYLE1a_Proposal_v0_6`.

**History:** proposals v0.1 to v0.4 also carried a second decision, AD-2/13.119.DF (automatic legend fitting and titles for the pictures); it was never ratified or committed, and was withdrawn with v0.5 after the Architect chose CP-D08 = A, so this phase records only AD-1/13.119.DF. Review of v0.5 (GPT44, consolidated): design approved, one bounded correction (v0.6: supported minimum of 1 point, a safe refusal message, corrected wording on geometry).

---

## AD-1/13.119.DF — Two legend entry font sizes are exact style settings

**Phase:** 13.119.DF | **Date:** 2026-12-16 | **Original notation:** STYLE-1a roles A and B; decisions D-S1a-2 (which legends are covered; the excluded ones are listed under "Not covered"), D-S1a-3 (an explicit `legend={'fontsize': ...}` keeps its old meaning); CP-D08 = A

**Decision:** `legend.facet_figure_fontsize` (default 9 points) is the entry font size of the shared Figure legend dfdraw composes for a faceted plot: the facet legend composer, the two-facet group/vector, statistics and colour legends, and the 1-facet group/statistics legend. `summary_fit.figure.legend_fontsize` (default 8 points) is the entry font size of the two legends of the summary-fit parameter Figure: the Axes legend of parameter names in overlay mode (site B1) and the Figure legend of group names in subplots mode (site B2). The defaults are the values these legends always had; the presets do not set them. Both sizes are **exact**: STYLE-1a adds no new shrinking, re-columning, room reservation or moving of the legend (CP-D08 = A). The layout mechanisms that already existed are preserved and keep reacting to the size they are given, so the geometry can change with the size (for example the facet composer reduces its columns when the legend gets wider, and the shared-legend placement lowers the panels by the measured legend height); what is kept is the mechanism, not the geometry. A large size can therefore make a legend stick out of the Figure, cover a title, or lose entries that fall outside the Figure edge (accepted limitation, no warning); automatic legend fitting is a later step under the Common Presentation Policy (CP-D05). An explicit `legend={'fontsize': ...}` keeps its old meaning: honoured by the composer (a falsy value falls back to the setting), ignored by the two-facet legends as before (known defect). A value must be a finite real number of points, at least 1 (Matplotlib draws any smaller size at 1 point, so a smaller value would be stored but not drawn); not a bool, not a `Decimal` or complex number, not outside the float range; a Python or NumPy integer is stored as a Python int, any other real as a Python float, so the style can always be saved as JSON; the caller's dict is not changed; a bad value is refused before anything changes, with a short message that names the key, the type and the reason but never prints the value. `set_style(dict)` and `load_style` patch the active style; a style file without the keys keeps the active values; a file saved with the keys is refused by an older dfdraw (`Unknown style keys`). Not covered: legend titles, the per-cell 7-point legend, the reference-curve legend, the vector "Variable" legend, the generic shared legend (follows `legend.fontsize`), fit-box text (STYLE-2).

**Ratification:** Architect, 2026-12-16. The STYLE-1a CRR v0.6 is accepted (six of six reviewers approved the implementation). The supported minimum of 1 point is accepted. The large-size limitation is kept, without a warning, until the legend-fitting step, following the reviewers' consensus. Production-script check: the scans of `makeSmoothMapsWithTPC.py` and `dEdxCalibAI.py` are accepted for STYLE-1a for now; real production scripts are checked again in the layout stage. ADF and RI owner acceptance (ADF: the identities of the known test failures, the lazy-branch evidence and the gallery; RI: the matched seven-family receipt) is scheduled for one synchronisation after STYLE-2; until then no ADF or RI acceptance of STYLE-1a is claimed. STYLE-1b work started before this commit: a scheduling exception, not a waiver of either stage's acceptance. The capability matrix is committed at the end of the phase.

**Source:** `style.py` (`DEFAULT_STYLE`, `_normalise_legend_font_sizes`, `set_style`), `drawer.py` (`_scope_figure_legend`, `_compose_facet_semantic_legend`, `_dispatch_2d_facet`), `plots/_summary_fit.py` (`_render_params_figure`, `_place_shared_legend`); tests `test_phase_13_119_style1a_legend_fontsize.py`

**Cross-references:** Common Presentation Policy and Style v0.3 and its ratification ledger (CP-R02, CP-R03, CP-D05, CP-D08); PHASE_13_114 AD-6 (legends excluded from text fitting)

---

## Phase 13.112.DF — Legend, label and placement clean-up (AD-1/13.112.DF to AD-9/13.112.DF)

**Phase trigger:** presentation defects found after PHASE_13_111: a group legend without the variable name, interval names without their closure, a shared legend over intervals computed per facet cell, legends placed over the X title or over the fit box, an empty band above the shared legend, a fit line invisible on filled bars, and repeated in-panel level labels. Proposal `PHASE_13_112_DF_LegendLabelCleanup_Proposal_v0_2_Fable5_1_5_20261119.md` (MD5 `91d1e481b85e306bc676782895662c08`); consolidated review GPG35, 2026-11-19, approved with comments (6 of 6); decision addendum `PHASE_13_112_DF_S0_Decision_and_Acceptance_Addendum_Fable5_1_5coder_20261119.md` (decisions D-1 to D-6). Stage reviews: S2 (GPG35, REVISE), S3 + S2b (GPG35, REVISE); corrections in S4-A. Decision material for the three 2026-11-20 decisions: `PHASE_13_112_DF_Architect_Decisions_Material_S4A_20261120.md`.

**Architect decisions (GP-3, quoted from the session record):**

> 2026-11-19: Looks like it is approved. You can use the consensus decision as architect decision.

> 2026-11-20, decision 1 (on the shared legend): Yes. we should have - automatic global bins for facet_by - `legend="shared"`

> 2026-11-20, decisions 2 and 3: 2.b) Use your proposal as a starting point. 3.) b

No computed number changes in this phase, except where AD-3/13.112.DF replaces a refusal by global bins.

---

## AD-1/13.112.DF — A fit line over filled histogram bars keeps the curve colour and gets an outline

**Phase:** 13.112.DF | **Date:** 2026-11-20 | **Original notation:** D-5, decision 3b; finding O-1/13.111

**Decision:** A fit line drawn over the **filled** bars of its own histogram curve (`histtype` `bar`, `barstacked` or `stepfilled`; the default is `stepfilled`) keeps the curve colour (AD-3/13.111.DF unchanged) and is drawn with an outline: style key `fit.outline_color` (default white), `fit.outline_width` points on each side of the line (default 1.0; 0 or None: no outline). The curve colour is read from the curve's own drawn bars, so the fit of a group or of a facet cell has the colour of its own bars. Step histograms and profiles keep the plain curve colour, without outline. Fit numbers and line geometry are unchanged; the fit line has no legend entry.

**Superseded intermediate rule (S3, not committed as final):** a darker shade of the curve colour (lightness × 0.6, lighter tint below lightness 0.25). Replaced because it needed an exception to AD-3/13.111.DF and jumped at lightness 0.25.

**Also corrected (AD-1/13.111.DF):** the fit lines of a grouped histogram took the axes colour cycle in data order (a group's fit in another group's colour); the fit of a faceted histogram cell took the next cycle colour.

**Ratification:** Architect 2026-11-20 (decision 3b).

**Source:** `plots/histogram.py` (`_fit_colour_for_bars`), `plots/_fit_render.py` (`_outline_line`), `style.py` (`fit.outline_color`, `fit.outline_width`)

---

## AD-2/13.112.DF — In-panel quantile level labels when several curves draw the same level

**Phase:** 13.112.DF | **Date:** 2026-11-20 | **Original notation:** D-6 (d) with (b); findings O-4/13.108, 13.107 item 3; review C-S3-01, C-S3-02

**Decision:** A profile draws a level label (`11%`, `50%`, `90%`) on each of its quantile lines (`quantile_style='linestyle'`, the default). In a panel where two or more curves draw the same level:

- (d) if a visible legend of the panel (its Axes legend, or a Figure legend) names every level drawn there (`q=11%`, `median`, …: the grey entries of AD-8/13.111.DF), the level labels of that panel are omitted;
- (b) otherwise every label stays with its own curve, and the curves' labels are moved apart along their own lines (curve k of n at the fraction 0.2 + 0.6 k/(n − 1) of its points).

A curve is identified by the call that drew it, not by its colour (two curves in one user colour are two curves). A single curve keeps its labels. The rule is evaluated on the whole panel at the end of every public call (`draw`, `profile`, `hist`, `scatter`), so a figure drawn through several calls is judged with all its curves; an omitted label comes back if a later evaluation keeps it, but only while its own quantile line is still drawn (not after `ax.clear()`). Histogram quantile texts (drawn only on request, `quantile_text=`) are not changed.

**Ratification:** Architect 2026-11-19 (D-6 of the addendum).

**Source:** `plots/profile.py` (labels tagged with level, legend name, points, curve and line), `drawer.py` (`_resolve_level_labels`, `_with_label_post_steps`)

---

## AD-3/13.112.DF — `legend='shared'` with binned groups: one set of intervals for the Figure, decided before drawing

**Phase:** 13.112.DF | **Date:** 2026-11-20 | **Original notation:** D-4, decision 1; findings F-5, S2-C01, S2-C02, S2-C03, C-S2b-02

**Old behaviour:** with `group_by_bins` / `group_by_quantiles` and facets, the bins were computed separately in each cell; `legend='shared'` then merged per-cell legends whose colours meant different intervals in different cells, or showed the first cell's names for every cell.

**Decision (decided from the call's arguments, before any Figure is created):**

| The call asks for | Then |
|---|---|
| `legend='shared'`, bins given as a count (`group_by_bins=N` or `group_by_quantiles=N`), `group_by_scope` not given, a profile with 1 or 2 facet levels, no `top_k` | the bins are computed once for the whole Figure (`group_by_scope='global'`); the legend title says `(N global bins)` |
| `legend='shared'`, bins given as explicit edges (`group_by_bins=[e0, e1, …]`) | the intervals are the same in every cell by definition; allowed as it is (also for histograms) |
| `legend='shared'`, bins as a count, with explicit `group_by_scope='facet'`, or a histogram, or 3 facet levels, or `top_k` | refused with `ValueError` before any Figure, naming `group_by_scope='global'` and explicit edges |
| no `legend='shared'` | unchanged: bins per cell, one legend per cell |

A binned group's colour, marker and line style follow the rank of its interval among all intervals of the binning, empty intervals included (AD-7/13.112.DF). After drawing, a safety check compares the real bin edges recorded in every cell, cell by cell and layer by layer; a cell with data but no record refuses. With the rules above it cannot trigger on a public call; if it does, the Figure the call built is closed before the error is raised.

**Supersedes:** the S2 rule "refuse after drawing" (S2-C02 option a), which is no longer used for public calls.

**Ratification:** Architect 2026-11-20 (decision 1).

**Source:** `drawer.py` (`_dispatch_faceted_render` argument rule, `_group_scope_is_global`, `_refuse_shared_over_cell_intervals`), `plots/profile.py` and `plots/histogram.py` (interval order list, edge records)

---

## AD-4/13.112.DF — Placement of an automatic shared Figure legend

**Phase:** 13.112.DF | **Date:** 2026-11-20 | **Original notation:** decision 2b; findings 13.107 items 5 and 6, S2-C05, S2-C06, C-S2b-01

**Decision:** An automatic shared Figure legend (no caller `loc` or `bbox_to_anchor`) sits on top, in rows, under the Figure title, with the gap of the style key `legend.figure_title_gap_pt` between legend and title (default 6 points = 2.1 mm, the same at every Figure size; at most one text line). Surplus height above the panels is given to the panels (no empty band); missing height is taken from them. This holds for the facet composer and for the generic route (`_apply_legend_mode`, e.g. faceted scatter). Under constrained layout the legend uses Matplotlib's `loc='outside upper center'`, so the layout engine reserves its room. Explicit `figure_margins`, a caller `loc` or `bbox_to_anchor` are not changed. Legend, title and panels never overlap (tested on caller Figures with no, tight and constrained layout at 2.5 × 2 and 4 × 3 inch, and on faceted Figures down to 3 × 2 inch, Matplotlib 3.8.2 and 3.10.8).

**Ratification:** Architect 2026-11-20 (decision 2b).

**Source:** `drawer.py` (`_reserve_automatic_legend_top_room`), `plots/_legend.py` (`_apply_legend_mode`, `_place_figure_legend_on_top`), `style.py` (`legend.figure_title_gap_pt`)

---

## AD-5/13.112.DF — Group legend title names the channel, the variable and the bins

**Phase:** 13.112.DF | **Date:** 2026-11-19 | **Original notation:** D-2; findings F-6, F-8, F-12

**Decision:** Every `group_by` legend is titled `<channel>: <variable> (<bins>)`, e.g. `Colors: p (3 global bins)`, `Colors: g`. `<variable>` is the AliasDataFrame title when one exists (also on the 2-D global-scope route, F-12). A title the user gives wins, also with `legend={'mode': 'all', 'title': …}` (F-8).

**Ratification:** Architect 2026-11-19.

**Source:** `drawer.py` (`_group_legend_title`, `_with_group_legend_title`, `_title_group_legends`), `plots/_legend.py`

---

## AD-6/13.112.DF — Interval names in group legends show the closure `(a, b]`

**Phase:** 13.112.DF | **Date:** 2026-11-20 | **Original notation:** D-3, option b; finding F-7

**Decision:** Profile group legends show binned groups as `(a, b]` (right-closed, as `pd.cut` / `pd.qcut` bin). The stored group keys (`'a-b'` in `profile_data` and the statistics) and the facet titles (PHASE_13_97 default; `facet_label_format='auto'` gives `(a, b]` there) are unchanged.

**Ratification:** Architect 2026-11-20 (option b, "it is safer").

**Source:** `plots/_numeric_labels.py` (`interval_display_text`, `interval_key_text`), `plots/profile.py`, `drawer.py`

---

## AD-7/13.112.DF — A group keeps its style in every facet cell, also when another group is missing there

**Phase:** 13.112.DF | **Date:** 2026-11-20 | **Original notation:** S2-C01 (review)

**Decision:** A binned group's colour, marker and line style follow the rank of its interval among all intervals of the binning, empty intervals included; a categorical group's marker and line style follow its rank in the ordered group list of the call, like its colour (AD-1/13.111.DF). A group missing from one cell no longer shifts the style of the others. A shared legend over per-cell intervals lists each interval once, by lower edge.

**Ratification:** consolidated S2 review (GPG35, 2026-11-20), applied under the Architect's 2026-11-19 decision.

**Source:** `plots/profile.py` (`_stat_group_order` from the interval categories; markers and line styles by rank), `plots/histogram.py`, `drawer.py` (`_compose_facet_semantic_legend` interval order)

---

## AD-8/13.112.DF — An automatic Axes legend does not cover a framed text

**Phase:** 13.112.DF | **Date:** 2026-11-20 | **Original notation:** F-3; review S2-C04, S2-C07, C-S2b-03, R-1

**Decision:** An Axes legend at `loc='best'` that covers a framed text (fit-result box, level label) is moved to the first standard location inside the axes that covers no framed text, preferring the fewest drawn data points (line vertices and points sampled along line segments, scatter points, error-bar segments, bar outlines). If no such location exists, the legend stays at `'best'` and a `UserWarning` names remedies that work (a larger `figsize`, `legend='shared'`, another `fit.position`). A legend placed by the caller is never moved.

**Ratification:** Architect 2026-11-19 (proposal F-3), review corrections 2026-11-20.

**Source:** `drawer.py` (`_move_best_legends_off_text_boxes`, `_choose_legend_location`, `_drawn_data_points`)

---

## AD-9/13.112.DF — Smaller corrections

**Phase:** 13.112.DF | **Date:** 2026-11-19 | **Original notation:** F-1, F-4, O-5, F-2

**Decision:**

- **F-1:** a `same=True` chain keeps one colour and one legend name per curve when every call uses a new drawer, as AliasDataFrame.draw does; the chain state lives on the axes.
- **F-4:** a Figure group legend lists groups in the global group order, not in the order of the first cell.
- **O-5:** a user `ylabel=` wins for a vector profile.
- **F-2:** the Y title of a vector profile says `(+n more)` only when more than three names are left out; never `(+0 more)` or `(+-1 more)`.

**Ratification:** Architect 2026-11-19.

**Deferred (tracked, not in this phase):** KD-12 (selection/weights labels in the legend), KD-3, KD-5b (ADF); single-level facet titles such as `-0.0-…`; scatter group order (first cell); `legend={'mode': 'all', 'loc': …}` ignores `loc`; `draw(type='hist', color=…)` ignores `color`; F-13 (`legend=False` ignored on an unfaceted vector profile); F-14 (vector profile title without its first branch); histogram and profile legends write the same interval with different precision.

---

## Phase 13.111.DF — One identity per curve: colour and name before drawing; explicit band and `central='both'` checks; grey quantile-level legend samples (AD-1/13.111.DF to AD-8/13.111.DF)

**Phase trigger:** Architect bug report 2026-11-17 (screenshot of a faceted 3-expression profile with `quantiles=[0.11, 0.5, 0.9]`: the first expression's quantile lines and labels in the colours of the other expressions). Reports `BUG_dfdraw_20261117_…_GPT27.md` and `BUG_dfdraw_20261117_profile_quantile_colour_first_branch_v0_2.md`; proposal `PHASE_13_111_DF_BugFixQuantile_Proposal_v0_2_Fable5_1_5_20261118.md` (MD5 `a354a799d2261f01619bd76558e10113`); reviews GPG37 (consolidated GPG36/GPG37/GPT38, v0.1, approved with comments) and Opus48_3 (v0.1 with conditions, v0.2 approved).

**Mechanism (one category).** In a multi-curve plot the first curve was drawn without an identity: no colour (each child artist took the next Matplotlib cycle colour) and no name (the name was attached later to "the first unlabelled artist"). Groups in a facet cell took their colour from the drawing order inside the cell. An explicit band with the wrong number of levels was not checked.

**Architect decisions, 2026-11-18 (GP-3, quoted from the session record):**

> We can vote. I do not understand your proposal. I can accept consensus later

(D-1, legend sample; reviewer consensus: grey for two or more curves), and, on proposal v0.2 with its decision table,

> Approved. You can start

recorded here as ratification of the "Proposed" column of v0.2: D-1 (b), D-2 (a), D-3 (rules CR-1 … CR-6), D-4 (a), D-5, D-6 (include S-8). D-7 (a) (`central='both'` with discrete quantile lines refused) was recommended by Opus48_3 and the coder after v0.2 and applied from S1 on. **The Architect confirms D-7 at commit.**

---

## AD-1/13.111.DF — The colour belongs to the colour-channel owner, in palette order, in every cell

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** CR-1, D-3, D-6; symptoms S-1, S-6, S-8

**Decision:** The colour belongs to the owner chosen by the channel rules (AD-56): the group when `group_by` is active, otherwise the expression or selection/weights branch; with `quantile_style='color'` the quantile level, by explicit choice. The k-th identity gets `palette(k)` (style key `colors.palette`), in declared or existing group order. Identities that mean the same in every cell (expressions, branches, categorical groups, globally scoped group intervals) keep their colour in every facet cell and every facet mode (unfaceted, 1-, 2- and 3-level), also where they are absent from a cell. Group intervals computed per cell (AD-2/13.108.DF, 13.108 R2) keep per-cell colours and legends. `same=True` continues the index; reset per Figure (AD-16, AD-50); overflow per AD-58.

**Ratification:** Architect 2026-11-18 (above).

**Source:** `drawer.py` (`_resolve_identity_color`; `_dispatch_faceted_render`: cell colour counter starts at 0; ordered group identities passed to cells as `_stat_group_order`), `plots/profile.py` (group colour index), `plots/histogram.py` (`_draw_hist_grouped` group colour index)

---

## AD-2/13.111.DF — A curve's colour and name are fixed before its first artist is drawn

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** CR-2, D-5; symptom S-10

**Decision:** Every curve, the first one included, gets its colour before anything of it is drawn. Fresh or empty axes: `palette(k)`; with the default style `palette(0)` equals Matplotlib's C0, so default figures keep their colours. A caller's `ax=` that already holds artists: each curve takes, once and in order, the axes' next line colour (read through public API: an empty line is added and removed), so dfdraw curves never reuse a colour already drawn there. On such axes the colours come from the axes' Matplotlib cycle, not from a custom `colors.palette`. No child artist takes a colour from Matplotlib's cycle by itself.

**Ratification:** Architect 2026-11-18 (above). Implementation note on AD-16: the first curve is now given `palette(0)` explicitly instead of relying on Matplotlib's default cycle; AD-16 itself is unchanged.

**Source:** `drawer.py` (`_resolve_identity_color`, `_axes_has_data`, `_next_axes_colour`; `DFDraw.profile`, `DFDraw.hist`)

---

## AD-3/13.111.DF — Child artists inherit the curve colour; the quantile level is a line style

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** CR-3, D-2; symptoms S-1, S-2, S-3, S-4, S-9

**Decision:** Every child artist of a curve uses that curve's colour: central line, markers, error bars, histogram bars, quantile lines, band, nested band, in-panel quantile labels, the `central='both'` median line, fit lines (also the fit of a single curve, D-2 (a); no contrast style key) and histogram quantile markers. The quantile level is shown by line style only (AD-60); several fits on one curve by `fit.linestyle_cycle`. An explicit user `color=` wins.

**Ratification:** Architect 2026-11-18 (above).

**Source:** `drawer.py` (explicit colour passed to `draw_profile` / `draw_hist`)

---

## AD-4/13.111.DF — Explicit `quantile_mode='band'` needs exactly `[q, 0.5, 1-q]`

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** D-4 (a); symptoms S-7a, S-7b, S-7c

**Decision:** An explicit band draws one filled band between a symmetric pair around the median and accepts exactly three levels `[q, 0.5, 1-q]`. Any other list is refused with a `ValueError` before any Figure, on every route (`DFDraw.profile`, `draw()`, facets, `plots.profile.draw_profile`, `overlay(layers=…)`, faceted overlay); the message names `error_bars` (symmetric pair), `nested_band` (two or more symmetric pairs) and `discrete`. Before, such lists crashed (`IndexError`, with an orphan Figure on faceted routes), were drawn between q[0] and q[2] (5 % to 50 % for five levels), or were silently replaced by error bars (2-level facets). `quantile_mode='auto'` is unchanged.

**Dissent recorded:** GPG36, supported by the consolidator, proposed to accept two ordered levels as one band. Not taken in this bug-fix phase (Working Style §10.5): a symmetric pair already has a supported display (`error_bars`, also chosen automatically); a pair drawn as a band is a new display feature and can be proposed separately.

**Change rule:** `test_phase_13_108_s1_overlay_quantile_mode.py` — `test_S1_02` (explicit band with five asymmetric levels; it checked only that no lines were drawn, while the band showed 5 % to 50 %) now checks the refusal; `test_S1_03[band]` (five symmetric levels) now uses `nested_band`, the area display of several symmetric pairs.

**Ratification:** Architect 2026-11-18 (above).

**Source:** `plots/profile.py` (`validate_quantile_display`, called in `draw_profile`), `drawer.py` (`DFDraw.profile`, `overlay`, `_faceted_overlay`)

---

## AD-5/13.111.DF — Channel rules unchanged

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** CR-4

**Decision:** AD-55 (priority colour, line style, marker), AD-56 (assignments) and PHASE_13_32 option B (with `group_by`, discrete quantile lines are `--` in the group colour) stay as they are. PHASE_13_111 changes only where colours come from, not which channel owns them.

**Ratification:** Architect 2026-11-18 (above).

---

## AD-6/13.111.DF — The first call's name is attached to its own artist

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** CR-6; symptom S-5

**Decision:** In a `same=True` chain (public, or the internal vector loop), the first call records the artists it drew; the name given when the second call arrives (AD-17) is attached only to one of those artists, never to "the first unlabelled artist" on the axes, which could belong to another curve (a histogram vector with quantile markers named `y1` on the second curve's median line).

**Ratification:** Architect 2026-11-18 (above).

**Source:** `drawer.py` (`_snapshot_pre_call_artists`, `_handle_same_post`)

---

## AD-7/13.111.DF — `central='both'` with discrete quantile lines is refused

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** D-7 (a); symptom S-11

**Decision:** `central='both'` draws the median central line dashed, the line style of the first quantile level; once both are in the curve colour (AD-3) they cannot be told apart, and a 0.5 level is drawn twice. The combination with discrete quantile lines (explicit `quantile_mode='discrete'`, or `auto` resolving to discrete) is refused with a `ValueError` before any Figure, on the same routes as AD-4. With error bars, a band or a nested band it stays allowed. A distinct median style is a new display rule, for a separate proposal.

**Ratification:** recommended by Opus48_3 and the coder; applied under the Architect's "Approved. You can start"; **confirmed by the Architect at commit**.

**Source:** `plots/profile.py` (`validate_quantile_display`)

---

## AD-8/13.111.DF — A quantile level shared by curves appears once, in grey (amends the PHASE_13_99 legend rule)

**Phase:** 13.111.DF | **Date:** 2026-11-18 | **Original notation:** D-1 (b), CR-5

**Old rule (PHASE_13_99):** a shared legend shows real drawn artists only, no invented samples.

**Reason for the change:** a quantile-level sample in one curve's colour tells the reader that only that curve has the level; with AD-3 the level is a line style for every curve.

**Decision:** When two or more curves draw the same quantile level (detected as one level drawn in two or more colours), the legend shows that level once, with the real line's style, width and marker, in neutral grey, as the factored legend already draws line-style entries (AD-59). This applies to axes legends of unfaceted vector, selection-branch and `same=True` plots, and to the faceted Figure legend composer. A single curve keeps its real sample in its colour; curve and group entries stay real artists; grouped quantile samples (13.32 option B) are unchanged.

**Ratification:** Architect 2026-11-18 ("I can accept consensus later"; consensus GPG36, GPT38, Opus48_3, Fable5.1_5; GPG37 preferred the old rule).

**Source:** `drawer.py` (`_neutral_quantile_handle`, `_quantile_level_shared_by_curves`, `_neutralise_quantile_legend`, `_compose_facet_semantic_legend`, `_handle_same_post`)

---

## Phase 13.108.DF — Facet default presentation (AD-1/13.108.DF to AD-5/13.108.DF)

**Phase trigger:** bug report C6 (PHASE_13_106, 2026-11-10): on real data a faceted `hist2d+profile` repeated the same X/Y title and the same legend in every cell, and `legend="shared"` was refused. Proposal `PHASE_13_108_DF_FactDefaultStyleProposal.md` v0.1 (documentation commit `a1b988e7`, MD5 `6dc31b525726863b998ff62e1844e0c1`; the committed file name says `Fact`, not `Facet`). Consolidated proposal review `PHASE_13_108_DF_FacetDefaultStyle_Proposal_v0_1_Consolidated_Official_Review_Summary_GPT28_20261110.md` (MD5 `5f408dfadc57bdc9a60d3ac1763210e3`): APPROVE WITH CONDITIONS, recommending YES on the four decisions below.

**Architect decision, 2026-11-10 (GP-3, quoted from the coder session record):**

> D108-A - Shared is default - user can overwrite default / D108-B Yes / D108-C Yes / D108-D Yes

The four D108 identifiers of the proposal map to the registry identifiers AD-1 to AD-4/13.108.DF.

---

## AD-1/13.108.DF — Shared Figure X/Y titles by default (D108-A)

**Phase:** 13.108.DF | **Date:** 2026-11-10 | **Original notation:** D108-A

**Decision:** A faceted `profile` or `hist2d+profile` with two or more visible cells shows one Figure X title and one Figure Y title by default. This is decided separately for each axis: an axis is shared only when every visible cell renders the same label on it, so alias (AliasDataFrame) titles and multi-line titles are kept whole. Explicit `shared_xlabel` / `shared_ylabel` values (`True`, `False`, a string) always win. One-cell figures and non-profile facets are unchanged.

**Ratification:** Architect decision above; proposal review GPT28 (2026-11-10).

**Source:** `drawer.py` (`_rendered_axis_labels`, `_default_shared_axis_title`, 1-D and 2-D facet coordinators)

---

## AD-2/13.108.DF — One Figure legend instead of identical per-cell legends (D108-B)

**Phase:** 13.108.DF | **Date:** 2026-11-10 | **Original notation:** D108-B

**Decision:** When the per-cell legends of a faceted profile name the same identities, one Figure legend replaces them by default. It keeps every identity the cells named (groups, expressions, quantile levels). No legend is added where the cells draw none (band mode). Group intervals resolved separately in each cell (facet-local `group_by_bins` / `group_by_quantiles`) keep their per-cell legends, because the same colour means a different interval in each cell. An existing global group legend (PHASE_13_94 / 13_95) is kept and completed with the quantile levels the cells draw. Explicit `legend=` / `show_legend=` values always win.

**Ratification:** Architect decision above; proposal review GPT28 (2026-11-10).

**Source:** `drawer.py` (`_default_shared_legend_allowed`, `_compose_facet_semantic_legend`)

---

## AD-3/13.108.DF — Same defaults for the faceted `hist2d+profile` overlay (D108-C)

**Phase:** 13.108.DF | **Date:** 2026-11-10 | **Original notation:** D108-C

**Decision:** AD-1 and AD-2/13.108.DF also apply to the faceted `hist2d+profile` overlay. `legend=` is accepted in all its modes on this route (`'shared'` and the dict form go to the Figure composer; `'all'`, `'first'`, `'none'`, `False` to the per-cell legend handling). Each cell keeps its own density colorbar and its own axis limits. `quantile_mode` is accepted and checked before any Figure is created.

**Ratification:** Architect decision above; proposal review GPT28 (2026-11-10).

**Source:** `drawer.py` (faceted overlay route), `plots/profile.py`

---

## AD-4/13.108.DF — Quantile levels keep their identity in every label (D108-D)

**Phase:** 13.108.DF | **Date:** 2026-11-10 | **Original notation:** D108-D

**Decision:** A quantile level is named by its value, with six significant digits by default (0.05 → `q=5%`, 0.101 → `q=10.1%`); round levels keep their old text. Levels shown together never share a name: digits are added only where two different levels would otherwise print the same. `median` names exactly 0.5 and nothing else. The shared Figure legend matches quantile lines by their numeric level, not by their text. The quantile estimator is unchanged.

**Ratification:** Architect decision above; proposal review GPT28 (2026-11-10). Generalised in v0.2 after the PRECOMMIT review (GPT29 consolidated, finding P1-108-01) to every place that writes a number as a name (quantile labels, the automatic title, numeric bin names).

**Source:** `plots/_numeric_labels.py`, `plots/profile.py`, `plots/_auto_title.py`, `drawer.py`

---

## AD-5/13.108.DF — Numeric bins are never merged because their names collide

**Phase:** 13.108.DF | **Date:** 2026-11-10 | **Original notation:** category Q of the v0.2 candidate; PRECOMMIT v0.2 review GPT29 §5

**Decision:** The name of a numeric group or facet bin (`group_by_bins`, `group_by_quantiles`, `facet_by_bins`, `facet_by_quantiles`, `facet_by='group_by'`, local and global group scope) is its grouping key. Two different bins never get the same name: today's short name is kept where it is unambiguous, and where two bins (or the two edges of one bin) would print the same, all bins of that variable get more decimals. Before this decision, such bins were merged into one group or facet. In exactly those collision cases the number of groups, their membership and their statistics therefore change to the true per-interval values; the underlying rows, the bin edges, the selection and the estimators do not change. Each group or facet holds exactly the raw rows that `pd.cut` / `pd.qcut` put in its interval (oracle tests `test_phase_13_108_s4_bin_membership_oracle.py`). The former refusal of colliding names on the global scope is removed.

**Ratification:** Architect, 2026-11-10, after the PRECOMMIT v0.2 review by GPT29 asked for explicit acceptance of this extension of AD-4/13.108.DF beyond quantile labels. Implemented in commit `f2484556`; oracle evidence in the following commit.

**Source:** `plots/_numeric_labels.py` (`interval_labels`, `map_interval_labels`), `plots/profile.py`, `drawer.py` (`_scope_group_domain`, dispatch-level binning)

---

## Phase 13.107.DF — Histogram quantile markers and unit-integral normalization (AD-1/13.107.DF to AD-7/13.107.DF)

**Phase trigger:** proposal `PHASE_13_107_DF_Histogram_UnitIntegral_and_Vertical_Quantiles_Proposal_v0_4_GPT29_20261110.md` (MD5 `dd2554b0afd80e26604dfb0d77a245b0`), consolidated review GPT27 2026-11-10: APPROVED WITH COMMENTS (3/3), with the W2 formula as the open gate. Coder S0 report `PHASE_13_107_DF_S0_Inventory_and_Contract_Fable5_1coder_20261110.md` (route inventory, defects N1–N4, W1/W2 truth table, decisions D-1..D-9).

**Architect decisions, 2026-11-10 (GP-3, quoted from the coder session record):**

> OK. Linar

(answer to the W2 choice: the linear-compatible weighted interpolation), and, after the S0 decision list D-1..D-9 with the coder's recommendations,

> Distributed. You can start

recorded here as acceptance of D-1..D-9 as recommended. **The Architect confirms this reading at commit.**

---

## AD-1/13.107.DF — Histogram X-quantile markers for every drawn curve

**Phase:** 13.107.DF | **Date:** 2026-11-10 | **Original notation:** D107-2, D107-3, D107-4, D107-6, D107-7; S0 D-4, D-5, D-7

**Decision:** `hist(..., quantiles=[...])` (also `draw(type='hist')` and AliasDataFrame) draws one vertical line per requested level for every drawn histogram curve: each facet cell, group (also stacked), expression branch, selection or weights branch, and the two input distributions of `normalize=` (not the ratio panel). The quantiles of a curve use **all its selected, sampled, finite values**, independent of `range=`, bin edges or autorange. Without physical weights the estimator is NumPy `linear`. A level outside the shown X range is computed and returned but drawn without a line (`marker_visible=False`); axis limits never change. Lines carry the numeric level (`_dfdraw_quantile`) and the names of `plots/_numeric_labels.py` (distinct names, `median` only for exactly 0.5); a level requested twice is drawn once. Results: `stats['hist_quantiles']` per curve (`levels`, `x`, `marker_visible`, `method`, `weighted`, `n`, `n_positive_weight`, `weight_sum`, `population='all_finite_selected_x'`). Invalid levels are refused before any Figure.

**Ratification:** proposal v0.4 review (GPT27, 3/3); Architect 2026-11-10 (above).

**Source:** `plots/_hist_quantiles.py`, `plots/histogram.py` (`draw_hist`, `_draw_hist_grouped`), `drawer.py` (`DFDraw.hist`, normalize dispatcher, draw-level routing)

---

## AD-2/13.107.DF — Weighted histogram quantiles: W1 inverted_cdf (default) and W2 linear

**Phase:** 13.107.DF | **Date:** 2026-11-10 | **Original notation:** D107-5; S0 D-1, D-2, D-3

**Decision:** With physical `weights=` / `weights_vector=`, `weighted_quantile_method='inverted_cdf'` (default, W1: the first x whose cumulative weight reaches q·W, NumPy's weighted method) or `'linear'` (W2: h = q·(W − w₁) + w₁, linear interpolation of x over the cumulative weights; Julia StatsBase definition; equal to NumPy `linear` for equal weights; the weight of the smallest point enters only through h). Both: rows with non-finite x or weight are dropped as the histogram drops them; zero weights carry no mass; equal x are ordered by weight (row-order free); a curve without positive mass has undefined quantiles; negative weights are refused before any Figure. `weighted_quantile_method` without weights is refused. Display normalizations (`norm`, `hist_norm`) never make a quantile weighted.

**Ratification:** Architect 2026-11-10 ("OK. Linar", above); S0 truth table and invariants.

**Source:** `plots/_hist_quantiles.py`

---

## AD-3/13.107.DF — One histogram normalization owner (bars = error bars = bin data)

**Phase:** 13.107.DF | **Date:** 2026-11-10 | **Original notation:** D107-1; S0 D-6, D-9 (defects N1–N5)

**Decision:** The bars, the error bars and the returned bin data of a histogram use one rule. `norm='density'` (and per group `hist_norm='density'`) has unit area over the rows inside the shown bins, with the per-bin width. `norm='probability'` is the share of all selected finite rows (per group in grouped histograms). On the grouped path `norm=` is honoured per group (it was dropped for 'probability'); `hist_norm=` wins when both are given. This changes grouped density bars (area now 1), grouped probability bars (no longer raw counts) and the position of error bars and returned bin data for density with a range and for weighted probability.

**Ratification:** proposal v0.4 review (D107-1 verification and whole-category repair); Architect 2026-11-10 (above).

**Also (real-data review of the S2 candidate):** the Y title names the normalization the bars use. Grouped `hist_norm=` (which wins over `norm=`) and the top panel of `normalize=` say "Density" / "Probability", not "Count".

**Source:** `plots/histogram.py` (`_hist_bin_values_and_errors`, `_draw_hist_grouped`, Y title), `drawer.py` (normalize top-panel Y title)

---

## AD-4/13.107.DF — Datetime histogram without time_format

**Phase:** 13.107.DF | **Date:** 2026-11-10 | **Original notation:** S0 D-8

**Decision:** A histogram of a datetime column without `time_format` uses the existing date-coordinate route with automatic date ticks (`time_format='auto'`) instead of failing; grouped time histograms (datetime, or epoch seconds with `time_format`) bin their groups in the same date coordinates (before, the group values stayed raw and fell outside the bins). Also fixed with this phase: the shared X range of 3-D facet Figures uses finite values only (one infinite value made it infinite for hist, scatter and profile).

**Ratification:** Architect 2026-11-10 (above).

**Source:** `plots/histogram.py` (`draw_hist`), `drawer.py` (3-D shared-range helper)

---

## AD-5/13.107.DF — Faceted histogram legend: one owner, default shared quantile legend, legend modes on 3-D pages, quantile text

**Phase:** 13.107.DF | **Date:** 2026-11-10 | **Original notation:** S2 D-10, option B, `quantile_text`

**Why:** on the real-data Figures of the S2 candidate, the same quantile legend was repeated in every facet cell and covered the data. The existing `legend='shared'` for histograms was no remedy: it was added after the facet coordinator had finished, over the bottom row of cells, read only the first cell, and failed on 3-D facets.

**Decision:**

1. **One owner.** The facet coordinator owns the Figure legend of a faceted histogram, as it does for profiles (PHASE_13_99/13_108). `legend='shared'` is composed from all cells and placed above the grid. The per-cell modes `'all'`, `'none'` and `'first'` are applied after the coordinator.
2. **Default (D-10).** A faceted histogram with quantile markers gets one shared Figure legend by default, under the D108-B rules of AD-2/13.108.DF:
   - an explicit `legend=` / `show_legend=` wins;
   - cell legends that mean different things (facet-local group intervals) stay in their cells;
   - the axis titles keep the histogram presentation.

   In a grouped legend, the groups come first, then the quantile levels.

   The shared axis titles that the shared presentation needs come from AD-6/13.107.DF. In S2b, the long expression repeated as the X title of every narrower cell overlapped the neighbouring cells (real-data review).
3. **3-D pages.** A 3-D facet request returns one Figure per page. Every legend mode applies to each page, for hist, profile and scatter; before, every mode except `'all'` failed with `AttributeError`.
4. **Quantile text.** The new `hist(quantile_text=...)` option is `None` by default (no text). It writes vertical text at the top of each drawn quantile line, in the curve colour:
   - `'level'`: `10%` (`median` for 0.5);
   - `'value'`: the X position, with 4 significant digits, or the date and time on a time axis;
   - `'both'`: `10%: -1.28`.

   Several curves on one axis alternate the side of the line, then step down. A level outside the shown range gets no text.

**Ratification:** Architect 2026-11-10:

> OK. Option B + qutile_text option

The Architect chose option B: fix the faceted histogram legend inside this phase, rather than option A, which would have deferred it.

**Source:**

- `drawer.py`:
  - `DFDraw.hist` (the legend spec goes to the coordinator; `quantile_text`);
  - the 1-D and 2-D facet coordinators (D-10, hist composer);
  - the 3-D forwarding;
  - `_apply_cell_legend_mode`.
- `plots/_legend.py`: `_apply_legend_mode` per page.
- `plots/_hist_quantiles.py`: text.
- `plots/histogram.py`: grouped markers drawn after all groups.

---

## AD-6/13.107.DF — One Figure X/Y title by default for every faceted plot kind

**Phase:** 13.107.DF | **Date:** 2026-11-11 | **Original notation:** —

**Decision:** The D108-A rule of AD-1/13.108.DF is now the default for every faceted plot kind (hist, hist2d, scatter, and as before profile and the `hist2d+profile` overlay), on 1-D, 2-D and 3-D facets:

- When every cell renders the same X (or Y) title, one Figure title replaces the cell titles.
- An explicit `shared_xlabel=` / `shared_ylabel=` (True, False or a string) wins.
- On 2-D grids, the row identity (`row=value`) moves from the left Y title to the row headings.
- The default Figure legend (D108-B) is **not** extended by this decision. It stays with profiles and overlays and, by AD-5, with histograms that draw quantile markers.

**Ratification:** Architect 2026-11-11:

> In general for factd plots shared_xlabel=True,
> shared_ylabel=True shuld be dafult.

**Changed historical tests (change rule):**

- `test_phase_13_108_s0…::test_CTL_08_…`: it said non-profile facets keep cell titles; it now checks that they share titles and get no default legend.
- `test_phase_13_93_stage_a…::test_A_R13_…`: the row identity is checked in the row headings, not in the left Y title.

**Source:** `drawer.py` (the 1-D and 2-D facet coordinators; 3-D pages use the 2-D one)

---

## AD-7/13.107.DF — S2e corrections after the S2d code review: stacked normalized histograms, weighted probability, exact W1

**Phase:** 13.107.DF | **Date:** 2026-11-11 | **Original notation:** review findings F1–F4, F7b (`PHASE_13_107_DF_S2d_v0_1_Official_Code_Review_Summary_GPT27_20261111.md`, 5/5 REVISION_REQUESTED)

S2d was committed by Architect decision as `6a150638`. This decision fixes the confirmed defects in S2e.

**Decision:**

1. **Stacked, normalized histograms.** Matplotlib conventions apply, and no combination crashes.
   - `stacked=True, norm='density'`: the whole stack has unit area. This is Matplotlib's `stacked=True, density=True`; height of layer g = counts_g / (N_in · Δx), where N_in is the number of in-range rows of all groups.
   - `stacked=True, norm='probability'`: the whole stack sums to 1. Each row weighs 1/N, where N is the number of finite rows of all groups.
   - `stacked=True, hist_norm='density'|'probability'`: each group is normalized on its own and then stacked, so the stack totals the number of groups. For density, layer g = counts_g / (n_in,g · Δx); for probability, layer g = counts_g / n_g.
   - `hist_norm` wins over `norm`.
   - Before, the stacked branch drew raw counts under a Density/Probability title.
2. **Weighted `norm='probability'`.** Each bin's share of the total physical weight, Σ_bin w / Σ w, so the bars of all rows sum to 1. The error bar is √(Σ_bin w²) / Σ w. Before, the bars were divided by the row count and summed to the mean weight; historical test HSW_3 was changed under the change rule.
3. **W1 (`inverted_cdf`).** Exactly NumPy's arithmetic: the first x whose cumulative weight share `cumsum(w)/sum(w)` (float64) is ≥ q, with no tolerance. The `1 − 1e-12` margin of S2d is removed.
4. **Line styles.** The quantile line styles repeat for any number of levels.
5. **Negative-weight check.** It counts only the rows that are drawn: selected, sampled with the routes' fixed seed, with a finite X, and inside at least one `selection_vector` branch.

**Ratification:** Architect 2026-11-11:

> C. We can describe the mathematical formulation, and we should follow the same conventions as matplotlib. And do not crash. We need stacked, normalized histograms.

> I am not sure what it is. We should use a common-sense value or the matplotlib convention.

(the second answers the weighted-probability question)

**Source:**

- `plots/_hist_quantiles.py`;
- `plots/histogram.py` (stacked branch, weighted probability);
- `drawer.py` (`DFDraw.hist` preflight, `_hist_drawn_rows`).

---

## Phase TS_v6 — Technical Summary v6 governance cycle (AD-1/TS_v6.DF to AD-2/TS_v6.DF)

**Phase trigger:** Multi-session restructure of `dfdraw_Technical_Summary.md` (v6.0 → v6.3) and `dfdraw_PLOTTING_LIBRARY_COMPARISON.md` (v1.2 → v2.1) to align with the architect's December 2025 dfextensions presentation and 2026-06-05 verbal context. Cycle close formalized retroactively per GP-9.

---

## AD-1/TS_v6.DF — Executive Summary thesis-first structure with GP-3 verbatim preservation

**Phase:** TS_v6 | **Date:** 2026-06-05 | **Original notation:** `Opus1_TS_v6_3_ExecutiveSummary_FinalDraft_v3_20260605.md`

**Decision:** The dfdraw Technical Summary Executive Summary is restructured to thesis-first across 8 subsections in this order: (1) The thesis (slide-2 verbatim + 2026-06-05 causal-chain verbatim); (2) Why this stack exists (Run 1/2 downsampling layer, industry-general framing, Run 3 transition, pain triad, architect principle verbatim, O2CCDBAI + dfextensions parallel framing); (3) The measurable consequence (×2.4 only — see AD-2/TS_v6.DF); (4) The discovery goal (slide-7 verbatim with collective-voice adaptation); (5) What dfdraw is; (6) The stack; (7) Core characteristics; (8) Comparison + Cross-references. GP-3 verbatim preservation: 4 character-exact blocks + 1 documented collective-voice adaptation with `(collective voice adaptation)` disclosure in attribution line.

**Motivation:** Through v6.2, 5 of 6 internal reviewers convergently flagged that the Executive Summary was solution-first and missing motivation framing. The thesis-first restructure imports architect-authored framing (slide-2 thesis, slide-7 discovery goal, 2026-06-05 verbal context) so motivation is the spine, not a paragraph the reader can skim past. Political reformulation (analyst-bandwidth vs developer-bandwidth; no verdict language) lives in document text; sharper verdict framing carries via separate architect cover note to cross-team audiences.

**Ratification:** `dfdraw_Technical_Summary.md` v6.3 (commit `5c9284c5`); 4 panel rounds across v6.0 → v6.1 → v6.2 → v6.3 (Sonnet54-59 + Opus1 Main Reviewer); commit decision `Sonnet54_TS_v6_3_CommitSummary_20260606.md` 4/4 approved.

**Source:** `docs/dfdraw_Technical_Summary.md` (Executive Summary section); `~/dfdraw_governance/phase_TS_v6/`

**Cross-references:** GP-3, GP-9, AD-2/TS_v6.DF, AD-57 (channel framework grammar referenced from §"What dfdraw is")

---

## AD-2/TS_v6.DF — Quantification deferral policy for technical documents

**Phase:** TS_v6 | **Date:** 2026-06-05 (TS v6.3) + 2026-06-06 (Comparison v2.0 F1) | **Original notation:** TS v6 panel summaries; `Sonnet54_PLOTTING_LIBRARY_COMPARISON_v2_MainReview_20260606.md` F1

**Decision:** Technical documents (Technical Summaries, comparison documents, papers, external presentations) cite only architect-officially-confirmed quantifications. As of 2026-06-06, **×2.4 σ(pT)/pT regression at 10 GeV** is the only officially-confirmed quantification cleared for citation. All other quantifications from the December 2025 presentation (498→132 μm, ×3.8, 4.1 μm, 10,000×, 70 min, 1452→722 s, 25M+ fits, 100K+ groups) are deferred pending architect official confirmation. Default-deferred, not permanently deferred — quantifications may be added in subsequent revisions once officially confirmed.

**Motivation:** Numbers in technical documents become citable; once published, they propagate. Walking them back later costs more than holding them initially. Conservative phrasing ("Production-validated convergence across calibration cycles") communicates substance without committing to specific values that may shift. Cross-document consistency requirement: a reader holding both TS v6.3 and Comparison v2.x must see the same conservative quantification stance in both — this was the substance of the comparison v2.0 F1 panel finding (4/7 convergent reviewers).

**Ratification:** TS v6.3 §"The measurable consequence" (commit `5c9284c5`) cites ×2.4 only. PLOTTING_LIBRARY_COMPARISON v2.1 §13 cites no specific numbers (commit `e926eae3`). v6.4 backlog includes identifying and adding an external citable source for the ×2.4 quantification — the measurement exists but no public citable reference has been designated yet.

**Source:** `docs/dfdraw_Technical_Summary.md` §"The measurable consequence"; `docs/dfdraw_PLOTTING_LIBRARY_COMPARISON.md` §13

**Cross-references:** GP-3 (verbatim preservation for quotes; this AD is the numbers-side complement), GP-9 (archived under "decisions" routing), AD-1/TS_v6.DF (Executive Summary structure where ×2.4 lives)

---

*dfdraw ARCHITECT_DECISIONS.md v1.4.0 — 2026-12-15*
*v1.4.0 — 2026-12-16 (PHASE_13_119_DF STYLE-1a: AD-1/13.119.DF, ratified 2026-12-16)*
*v1.3.0 — 2026-11-10/11 (PHASE_13_107_DF: AD-1/13.107.DF to AD-7/13.107.DF)*
*v1.2.1 — 2026-11-10 (PHASE_13_108_DF: AD-5/13.108.DF, numeric bins never merged by their names)*
*v1.2.0 — 2026-11-10 (PHASE_13_108_DF: AD-1/13.108.DF to AD-4/13.108.DF, Architect decision D108-A–D)*
*v1.0 / v1.0.1 — 2026-06-04 (Org panel convergent touch-ups: header, AD-37/50 supersession, GP transitional authority, GP Date fields, About additions)*
*v1.1.0 — 2026-06-06 (TS v6 governance cycle: GP-9 added, AD-1/TS_v6.DF + AD-2/TS_v6.DF added; panel: Sonnet56 [!] + Sonnet57 [!] + Opus1 [Main Reviewer] + architect direct intervention on GP-9 substantive-threshold definition)*
*Legacy AD-1..AD-82: Sonnet56 (verbatim text) + Sonnet57 (source refs at HEAD 07606c02)*
*AD-N/PHASE entries: Sonnet57 final candidate table, Sonnet56 additive corrections, naming convention per 2026-06-04*
