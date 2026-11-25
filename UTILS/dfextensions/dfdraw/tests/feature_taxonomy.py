"""
Feature Taxonomy — dfdraw

Maps feature IDs to their test references.
Used by generate_capability_matrix.py to build the capability matrix.

Format follows GroupByRegression reference implementation.

Phase 13.15.DF — DRAFT for team vote
"""

FEATURES = [
    # PHASE_13_103_DF B5-B: histogram expression vectors in ordinary 1-D facets.
    {
        'id': 'HIST.expression_vector_ordinary_facets',
        'name': 'Histogram expression-vector × one ordinary facet column',
        'category': 'HIST',
        'description': (
            'Shared physical bin edges within each facet, using existing '
            'facet-local scalar autorange applied to the pooled finite branch '
            'values; explicit bins/range override it. Reuses per-branch scalar '
            'histogram rendering and vector-major facet statistics. '
            'Includes weighted NumPy and scalar invariance, alias/ADF parity, '
            'unsupported-neighbor refusals and empty cells.'
        ),
        'tests': [
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_01_02_facet_local_autorange_and_numpy_counts',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_02_explicit_bins_and_range_authoritative[explicit_bins0-None]',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_02_explicit_bins_and_range_authoritative[8-range_arg1]',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_03_scalar_weights_and_selection_are_numerically_correct',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_04_generic_draw_and_histo_alias_parity',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_05_06_old_nonfaceted_and_vector_facet_hist_preserved',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_07_08_scalar_hist_facets_and_profile_scatter_unmodified',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_09_empty_nan_and_range_filtered_cells',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_10_quantiles_drawn_per_branch_and_cell',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_duplicate_expression_identity_refused_preallocation',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_unsupported_vector_cross_products_refuse_preallocation',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_11_adf_public_path_matches_scalar_numpy_reference',
            'test_phase_13_103_b5b_hist_vector_ordinary_facet_red.py::test_B5_computed_expression_vectors_and_facet_binning',
        ],
    },

    # PHASE_13_103_DF B3: renderer-measured factored Figure legend wrapping.
    {
        'id': 'PRESENTATION.shared_legend_adaptive_layout',
        'name': 'Shared Figure legend auto-wrap with exact factored identities',
        'category': 'PRESENTATION',
        'description': (
            'Renderer-measured legend columns and automatic top-room budgeting '
            'for 1-D/2-D facets; user ncol/loc/anchor/margins remain authoritative, '
            'with unchanged numerical plot payloads.'
        ),
        'tests': [
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[2-1d-figsize0]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[5-1d-figsize1]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[7-1d-figsize2]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[10-1d-figsize3]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[2-2d-figsize4]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[5-2d-figsize5]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[7-2d-figsize6]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_01_02_04_05_06_auto_wrapping_and_semantic_completeness[10-2d-figsize7]',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_03_two_dimensional_outer_headings_title_and_shared_labels',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_07_explicit_columns_location_anchor_and_title_remain_authoritative',
            'test_phase_13_103_b3_shared_legend_wrap_red.py::test_B3_08_numerical_lines_unchanged_by_auto_wrapping',
        ],
    },
    # PHASE_13_103_DF B2: one labelled fit annotation for all vector branches.
    {
        'id': 'PRESENTATION.vector_fit_annotation_layout',
        'name': 'Vector profile fit annotation consolidation',
        'category': 'PRESENTATION',
        'description': (
            'One readable, branch-labelled textbox per ordinary vector-profile '
            'axes; existing numerical fit payloads, overlays and scalar fits retained.'
        ),
        'tests': [
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_01_four_branch_fit_annotation_is_consolidated[generic-draw]',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_01_four_branch_fit_annotation_is_consolidated[typed-profile]',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_02_consolidated_annotations_in_each_facet[ordinary-1d]',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_02_consolidated_annotations_in_each_facet[ordinary-2d]',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_03_paired_fit_specs_keep_distinct_branch_text',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_04_consolidation_respects_textbox_format_and_fontsize',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_05_scalar_profile_fit_textbox_remains_unchanged',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_06_vector_profile_without_fit_adds_no_fit_annotation',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_07_four_numerical_fit_payloads_equal_scalar_fits',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_08_fit_overlays_preserve_branch_colors_and_title',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_09_rendered_fit_textboxes_fit_within_axes[ordinary-1d]',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_09_rendered_fit_textboxes_fit_within_axes[ordinary-2d]',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_10_adf_public_path_fit_annotations_match_direct[ordinary-1d]',
            'test_phase_13_103_b2_vector_fit_textbox_red.py::test_B2_10_adf_public_path_fit_annotations_match_direct[ordinary-2d]',
            # B2b reviewer findings: default layout, routing, and same=True.
            'test_phase_13_103_b2b_review_findings_red.py::test_B2B_01_four_fit_labels_stay_within_each_2d_facet[default]',
            'test_phase_13_103_b2b_review_findings_red.py::test_B2B_01_four_fit_labels_stay_within_each_2d_facet[small]',
            'test_phase_13_103_b2b_review_findings_red.py::test_B2B_02_generic_draw_forwards_fit_textbox_options',
            'test_phase_13_103_b2b_review_findings_red.py::test_B2B_03_generic_draw_rejects_unknown_textbox_options',
            'test_phase_13_103_b2b_review_findings_red.py::test_B2B_04_same_true_new_object_preserves_earlier_fit_box',
        ],
    },

    {
        "id": "PROFILE.stat_vector_nd_facet_composition",
        "name": "PHASE_13_103_DF B1: existing per-bin std for expression vectors within 1-D and 2-D ordinary facet cells; preserve raw/scalar truth and visual-channel refusals",
        "category": "PROFILE",
        "tests": [
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_01_actual_banked_reproducer_no_group_2d',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_02_noncommissioned_facet_counts_are_legal[2d-2x3]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_02_noncommissioned_facet_counts_are_legal[2d-3x5]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_02_noncommissioned_facet_counts_are_legal[2d-4x2]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_02_noncommissioned_facet_counts_are_legal[1d-2]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_03_scalar_decomposition_and_independent_numpy_std[1d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_03_scalar_decomposition_and_independent_numpy_std[2d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_04_shared_legend_has_actual_expression_identity[1d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_04_shared_legend_has_actual_expression_identity[2d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_05_typed_and_generic_public_surfaces_are_equivalent[1d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_05_typed_and_generic_public_surfaces_are_equivalent[2d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[median]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[multiple-statistics]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[multi-selection]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[multi-weights]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[normalize]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[fit]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[grouped-uncommissioned]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[third-facet]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[explicit-color]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_06_unsupported_neighbors_refuse_before_figure[forced-marker]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_07_legacy_vector_without_stat_list_still_renders[1d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_07_legacy_vector_without_stat_list_still_renders[2d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_08_adf_public_path_matches_direct[1d]',
            'test_phase_13_103_b1_stat_vector_facet_red.py::test_B1_08_adf_public_path_matches_direct[2d]',
        ],
    },

    {
        "id": "INTEGRATION.histo_vector_alias_dispatch",
        "name": "PHASE_13_103_DF B5-A: ROOT histo alias resolved before expression-vector dispatch; preserves histogram vector owners and supports B5-B extension",
        "category": "INTEGRATION",
        "tests": [
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_01_vector_alias_matches_hist_dispatch_and_numerics[overlay]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_01_vector_alias_matches_hist_dispatch_and_numerics[ratio]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_01_vector_alias_matches_hist_dispatch_and_numerics[vector-facet]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_02_scalar_alias_parity_remains_unchanged[scalar]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_02_scalar_alias_parity_remains_unchanged[ordinary-facet]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_03_hist_vector_ordinary_facet_alias_and_refusals[ordinary-facet]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_03_hist_vector_ordinary_facet_alias_and_refusals[quantiles]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_03_hist_vector_ordinary_facet_alias_and_refusals[normalize]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_04_draw_batch_histo_alias_matches_hist[scalar]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_04_draw_batch_histo_alias_matches_hist[vector]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_05_canonical_hist_vector_routes_stay_supported[overlay]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_05_canonical_hist_vector_routes_stay_supported[ratio]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_05_canonical_hist_vector_routes_stay_supported[vector-facet]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_06_other_vector_plot_types_remain_unchanged[profile]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_06_other_vector_plot_types_remain_unchanged[scatter]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_08_adf_histo_alias_matches_dfdraw[overlay]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_08_adf_histo_alias_matches_dfdraw[ordinary-facet]',
        ],
    },

    {
        "id": "INTEGRATION.explicit_facet_figure_geometry",
        "name": "PHASE_13_103_DF B4: explicit figsize flows from generic draw() to scalar "
                "profile, histogram and scatter ordinary facets; defaults, "
                "legacy facet=True, grouped profiles, vector profiles, margins and ADF parity remain stable",
        "category": "INTEGRATION",
        "tests": [
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_01_explicit_figsize_through_generic_scalar_dispatch[1d-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_01_explicit_figsize_through_generic_scalar_dispatch[1d-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_01_explicit_figsize_through_generic_scalar_dispatch[1d-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_01_explicit_figsize_through_generic_scalar_dispatch[2d-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_01_explicit_figsize_through_generic_scalar_dispatch[2d-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_01_explicit_figsize_through_generic_scalar_dispatch[2d-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_02_omitted_figsize_matches_typed_existing_defaults[1d-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_02_omitted_figsize_matches_typed_existing_defaults[1d-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_02_omitted_figsize_matches_typed_existing_defaults[1d-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_02_omitted_figsize_matches_typed_existing_defaults[2d-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_02_omitted_figsize_matches_typed_existing_defaults[2d-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_02_omitted_figsize_matches_typed_existing_defaults[2d-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_03_grouped_profile_explicit_figsize[1d]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_03_grouped_profile_explicit_figsize[2d]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_04_typed_facet_owner_remains_correct[1d-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_04_typed_facet_owner_remains_correct[1d-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_04_typed_facet_owner_remains_correct[1d-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_04_typed_facet_owner_remains_correct[2d-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_04_typed_facet_owner_remains_correct[2d-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_04_typed_facet_owner_remains_correct[2d-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_05_vector_profile_facets_remain_correct[1d]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_05_vector_profile_facets_remain_correct[2d]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_06_margins_and_spacing_survive_generic_forwarding[1d]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_06_margins_and_spacing_survive_generic_forwarding[2d]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_07_adf_public_path_matches_direct_dfdraw[1d]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_07_adf_public_path_matches_direct_dfdraw[2d]',
            'test_phase_13_103_b5a_histo_alias_red.py::test_B5A_07_B4_three_dimensional_facet_figsize_refusal_before_figure',

            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_08_legacy_explicit_figsize_matches_typed_and_statistics[requested0-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_08_legacy_explicit_figsize_matches_typed_and_statistics[requested0-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_08_legacy_explicit_figsize_matches_typed_and_statistics[requested0-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_08_legacy_explicit_figsize_matches_typed_and_statistics[requested1-profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_08_legacy_explicit_figsize_matches_typed_and_statistics[requested1-hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_08_legacy_explicit_figsize_matches_typed_and_statistics[requested1-scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_09_legacy_omitted_figsize_keeps_typed_default[profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_09_legacy_omitted_figsize_keeps_typed_default[hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_09_legacy_omitted_figsize_keeps_typed_default[scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_10_legacy_figsize_preserves_explicit_margins[profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_10_legacy_figsize_preserves_explicit_margins[hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_10_legacy_figsize_preserves_explicit_margins[scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_11_unfaceted_figsize_remains_unchanged[profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_11_unfaceted_figsize_remains_unchanged[hist]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_11_unfaceted_figsize_remains_unchanged[scatter]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_12_adf_legacy_facet_matches_direct_public_path[profile]',
            'test_phase_13_103_b4_figsize_forwarding_red.py::test_B4_12_adf_legacy_facet_matches_direct_public_path[hist]',
        ],
    },

    {
        "id": "PROFILE.range_invariance",
        "name": "Profile per-bin statistics are range-invariant; out-of-range "
                "rows excluded, not folded into edge bins (overflow-fold fix). "
                "Covers mean, std, median, quantile band, and the grouped path.",
        "category": "PROFILE",
        "tests": [
            "test_profile_overflow.py::test_profile_mean_range_invariance",
            "test_profile_overflow.py::test_profile_std_range_invariance",
            "test_profile_overflow.py::test_profile_median_range_invariance",
            "test_profile_overflow.py::test_profile_quantile_range_invariance",
            "test_profile_overflow.py::test_profile_grouped_range_invariance",
            "test_profile_overflow.py::test_profile_mean_no_edge_pileup",
        ],
    },

    # ── Core Drawing ──

    {
        "id": "CORE.constructor",
        "name": "DFDraw constructor and data normalization",
        "category": "CORE",
        "tests": [
            "test_drawer.py::TestDrawDispatch::test_draw_1d_dispatches_to_hist",
        ],
    },
    {
        "id": "CORE.sampling",
        "name": "Random sampling (reproducible)",
        "category": "CORE",
        "tests": [
            "test_drawer.py::TestSampling::test_sampling_is_reproducible",
        ],
    },

    # ── Plot Types ──

    {
        "id": "PLOT.histogram",
        "name": "1D histogram",
        "category": "PLOT",
        "tests": [
            "test_histogram.py::TestBasicHistogram::test_hist_returns_tuple",
            "test_histogram.py::TestHistogramNormalization::test_hist_norm_count",
        ],
    },
    {
        "id": "PLOT.scatter",
        "name": "Scatter plot",
        "category": "PLOT",
        "tests": [
            "test_scatter.py::TestBasicScatter::test_scatter_returns_tuple",
        ],
    },
    {
        "id": "PLOT.profile",
        "name": "Profile plot (mean per bin)",
        "category": "PLOT",
        "tests": [
            "test_profile.py::TestBasicProfile::test_profile_returns_tuple",
        ],
    },
    {
        "id": "PLOT.hist2d",
        "name": "2D histogram (density heatmap)",
        "category": "PLOT",
        "tests": [
            "test_hist2d.py::TestBasicHist2D::test_hist2d_returns_tuple",
        ],
    },
    {
        "id": "PLOT.hexbin",
        "name": "Hexbin plot (hexagonal binning)",
        "category": "PLOT",
        "tests": [
            "test_hexbin.py::TestBasicHexbin::test_hexbin_returns_tuple",
        ],
    },

    # ── Profile Enhancements (Phase 13.12.DF) ──

    {
        "id": "PROFILE.return_data",
        "name": "Profile data export (return_data=True)",
        "category": "PROFILE",
        "tests": [
            "test_profile_phase13_12.py::TestReturnData::test_profile_return_data_structure",
            "test_profile_phase13_12.py::TestReturnData::test_profile_return_data_grouped",
            "test_profile_phase13_12.py::TestReturnData::test_profile_return_data_false",
        ],
    },
    {
        "id": "PROFILE.min_entries",
        "name": "Minimum entries filter (min_entries=3)",
        "category": "PROFILE",
        "tests": [
            "test_profile_phase13_12.py::TestMinEntries::test_profile_min_entries_filter",
            "test_profile_phase13_12.py::TestMinEntries::test_profile_min_entries_in_data",
            "test_profile_phase13_12.py::TestMinEntries::test_profile_min_entries_default",
        ],
    },
    {
        "id": "PROFILE.group_by_bins",
        "name": "Auto-bin float group_by (bins/quantiles)",
        "category": "PROFILE",
        "tests": [
            "test_profile_phase13_12.py::TestGroupByBins::test_group_by_bins",
            "test_profile_phase13_12.py::TestGroupByBins::test_group_by_quantiles",
            "test_profile_phase13_12.py::TestGroupByBins::test_group_by_bins_label_format",
            "test_profile_phase13_12.py::TestGroupByBins::test_group_by_mutual_exclusion",
            # Phase 13.37 FIX1: Phase 13.36 backward-compat invariance lock
            "test_phase_13_37_df_hist_robustness.py::TestPhase1336BackwardCompat::test_SO_COMPAT_1_group_by_bins_default_cycle_byte_identical",
        ],
    },
    {
        "id": "PROFILE.sort_groups",
        "name": "Sorted group order (negative-safe intervals)",
        "category": "PROFILE",
        "tests": [
            "test_profile_phase13_12.py::TestSortGroups::test_sort_groups_numeric",
            "test_profile_phase13_12.py::TestSortGroups::test_sort_groups_string",
            "test_profile_phase13_12.py::TestSortGroups::test_sort_groups_false",
        ],
    },
    {
        "id": "PROFILE.weights",
        "name": "Weighted profile (column or expression)",
        "category": "PROFILE",
        "tests": [
            "test_profile_phase13_12.py::TestWeightExpressions::test_weight_column_name",
            "test_profile_phase13_12.py::TestWeightExpressions::test_weight_expression",
            "test_profile_phase13_12.py::TestWeightExpressions::test_weight_expression_grouped",
            "test_profile_phase13_12.py::TestWeightExpressions::test_weight_invalid_raises",
            "test_profile_phase13_12.py::TestWeightExpressions::test_weight_none_unchanged",
        ],
    },

    # ── Auto Title (Phase 13.12.DF v1.2) ──

    {
        "id": "TITLE.auto_title",
        "name": "Automatic title from plot parameters",
        "category": "TITLE",
        "tests": [
            "test_auto_title.py::TestBuildAutoTitle::test_all_parts",
            "test_auto_title.py::TestBuildAutoTitle::test_basic_2d",
            "test_auto_title.py::TestBuildAutoTitle::test_basic_1d",
            "test_auto_title.py::TestAutoTitleProfile::test_auto_title_true",
            "test_auto_title.py::TestAutoTitleProfile::test_explicit_title_overrides",
            "test_auto_title.py::TestAutoTitleHist::test_auto_title_hist",
            "test_auto_title.py::TestAutoTitleHist2d::test_auto_title_hist2d",
            "test_auto_title.py::TestAutoTitleStyle::test_per_call_overrides_style",
            "test_auto_title.py::TestParseAutoTitleParts::test_true",
            "test_auto_title.py::TestParseAutoTitleParts::test_expr",
        ],
    },

    # ── Superposition — same=True (Phase 13.13.DF) ──

    {
        "id": "SAME.axes_reuse",
        "name": "same=True reuses last axes",
        "category": "SAME",
        "tests": [
            "test_same.py::TestSameBasic::test_same_reuses_axes_profile",
            "test_same.py::TestSameBasic::test_same_reuses_axes_hist",
            "test_same.py::TestSameBasic::test_same_false_creates_new",
            "test_same.py::TestSameBasic::test_same_stores_last_ax",
            "test_same.py::TestSameBasic::test_same_three_overlays",
            "test_same.py::TestSameFallback::test_fallback_to_gca",
            "test_same.py::TestSameFallback::test_fallback_no_axes_creates_new",
        ],
    },
    {
        "id": "SAME.auto_features",
        "name": "same=True auto-color, auto-label, legend",
        "category": "SAME",
        "tests": [
            "test_same.py::TestColorCycleReset::test_new_figure_resets_cycle",
            "test_same.py::TestColorCycleReset::test_colors_differ",
            "test_same.py::TestSameLegend::test_legend_auto_shown",
            "test_same.py::TestSameLegend::test_auto_label_content",
            # Phase 13.37 FIX1: Phase 13.36 same=True + group_by auto-color guard
            "test_phase_13_37_df_hist_robustness.py::TestPhase1336BackwardCompat::test_SO_COMPAT_2_same_true_group_by_no_auto_color_injection",
        ],
    },
    {
        "id": "SAME.title_append",
        "name": "same=True title append + subtitle merge",
        "category": "SAME",
        "tests": [
            "test_same.py::TestSameWithAutoTitle::test_title_append",
            "test_same.py::TestSameWithAutoTitle::test_title_multiline",
            "test_same.py::TestSameWithAutoTitle::test_explicit_title_overrides",
            "test_same.py::TestSameWithAutoTitle::test_subtitle_merge",
        ],
    },
    {
        "id": "SAME.override",
        "name": "same=True precedence (ax= wins, explicit overrides)",
        "category": "SAME",
        "tests": [
            "test_same.py::TestSameOverride::test_ax_precedence",
            "test_same.py::TestSameOverride::test_explicit_color",
            "test_same.py::TestSameOverride::test_explicit_label",
        ],
    },
    {
        "id": "SAME.cross_method",
        "name": "same=True across plot types (profile on hist2d)",
        "category": "SAME",
        "tests": [
            "test_same.py::TestSameAcrossMethods::test_profile_on_hist2d",
            "test_same.py::TestSameAcrossMethods::test_profile_on_hexbin",
            "test_same.py::TestSameAcrossMethods::test_hist_overlay",
            "test_same.py::TestSameAcrossMethods::test_draw_dispatch_same",
        ],
    },

    # ── Batch Processing (Phase 6.9 + 13.14.DF) ──

    {
        "id": "BATCH.dict_format",
        "name": "draw_batch dict format (original)",
        "category": "BATCH",
        "tests": [
            "test_batch.py::TestDrawBatchBasic::test_summary_keys_present",
            "test_batch.py::TestDrawBatchBasic::test_success_count_correct",
            "test_batch.py::TestDrawBatchDefaults::test_spec_overrides_defaults",
            "test_batch.py::TestDrawBatchPlotTypes::test_all_plot_types",
            "test_batch_groups.py::test_old_dict_format_unchanged",
        ],
    },
    {
        "id": "BATCH.group_format",
        "name": "draw_batch group format with defaults hierarchy",
        "category": "BATCH",
        "tests": [
            "test_batch_groups.py::test_list_format_single_group",
            "test_batch_groups.py::test_defaults_cascade",
            "test_batch_groups.py::test_defaults_override",
            "test_batch_groups.py::test_multiple_groups",
            "test_batch_groups.py::test_value_correctness",
            "test_batch_groups.py::test_mixed_old_new_format",
        ],
    },
    {
        "id": "BATCH.subplot_grid",
        "name": "Subplot grid (ncols, layout, figsize, suptitle)",
        "category": "BATCH",
        "tests": [
            "test_batch_groups.py::test_ncols_layout",
            "test_batch_groups.py::test_layout_explicit",
            "test_batch_groups.py::test_layout_overrides_ncols",
            "test_batch_groups.py::test_empty_subplot_hidden",
            "test_batch_groups.py::test_suptitle_applied",
            "test_batch_groups.py::test_figsize_applied",
            "test_batch_groups.py::test_savefig_output",
        ],
    },
    {
        "id": "BATCH.same_in_group",
        "name": "same=True within batch groups",
        "category": "BATCH",
        "tests": [
            "test_batch_groups.py::test_same_true_within_group",
            "test_batch_groups.py::test_same_true_first_plot_raises",
        ],
    },
    {
        "id": "BATCH.verbose",
        "name": "Verbose levels (0/1/2)",
        "category": "BATCH",
        "tests": [
            "test_batch_groups.py::test_verbose_false_silent",
            "test_batch_groups.py::test_verbose_true_progress",
            "test_batch_groups.py::test_verbose_2_debug",
        ],
    },
    {
        "id": "BATCH.save",
        "name": "Batch save and close figures",
        "category": "BATCH",
        "tests": [
            "test_batch.py::TestDrawBatchSaveDir::test_creates_directory",
            "test_batch.py::TestDrawBatchCloseFigures::test_close_figures_true_clears_fig",
        ],
    },
    # ── Phase 13.55.DF — draw_batch audit + Phase 13.51/13.52 type-gap fix ──
    # Triggered by architect's question "Did we audit draw_batch?" after
    # closing Phase 13.54.DF. 7-reviewer panel [OK] APPROVED. Architect
    # ratified Option B (route draw_batch through draw()) + on_error
    # default 'skip'->'raise' (BREAKING). Implementation discovered
    # architectural asymmetry between profile2d (delegates to self.profile)
    # and scatter3d (routes through self.draw) — closed via B-fix-draw
    # (architect-ratified amendment): profile2d early-dispatch added to
    # draw() mirroring scatter3d, plus _suppress_layout whitelist in
    # draw() kwarg validator and overlay-engine exemption.
    {
        "id": "BATCH.engine_routing",
        "name": "draw_batch routes through draw() — profile2d/scatter3d/aliases/overlay strings accepted; central=/time_format=/auto_title=/fit= regression-locked (D-1, D-3, D-4 closure)",
        "category": "BATCH",
        "tests": [
            "test_phase_13_55_df_draw_batch_audit.py::test_T1_dict_profile2d",
            "test_phase_13_55_df_draw_batch_audit.py::test_T2_dict_scatter3d",
            "test_phase_13_55_df_draw_batch_audit.py::test_T3_dict_histo_alias",
            "test_phase_13_55_df_draw_batch_audit.py::test_T4_dict_overlay_string",
            "test_phase_13_55_df_draw_batch_audit.py::test_T5_list_profile2d_in_group",
            "test_phase_13_55_df_draw_batch_audit.py::test_T6_list_overlay_in_group",
            "test_phase_13_55_df_draw_batch_audit.py::test_T7_central_median_via_batch_with_outlier_fixture",
            "test_phase_13_55_df_draw_batch_audit.py::test_T8_time_format_via_batch",
            "test_phase_13_55_df_draw_batch_audit.py::test_T9_auto_title_scatter_via_batch",
            "test_phase_13_55_df_draw_batch_audit.py::test_T10_fit_gauss_profile_via_batch",
            "test_phase_13_55_df_draw_batch_audit.py::test_T11_selection_vector_hist_via_batch",
            "test_phase_13_55_df_draw_batch_audit.py::test_T15_same_overlay_within_group_reuses_axis",
            "test_phase_13_55_df_draw_batch_audit.py::test_T16_suppress_layout_flows_to_typed_method",
            "test_phase_13_55_df_draw_batch_audit.py::test_T17_group_keys_stripped_before_draw_positive_test",
        ],
    },
    {
        "id": "BATCH.error_visibility",
        "name": "draw_batch on_error default changed 'skip'->'raise' (BREAKING); invalid types now surface as exceptions instead of silent-skip into _errors dict (D-2 closure)",
        "category": "BATCH",
        "tests": [
            "test_phase_13_55_df_draw_batch_audit.py::test_T12_invalid_type_raises_under_new_default",
            "test_phase_13_55_df_draw_batch_audit.py::test_T13_invalid_type_with_explicit_skip_is_counted_not_raised",
            "test_phase_13_55_df_draw_batch_audit.py::test_T14_valid_type_under_new_default_raise_succeeds",
        ],
    },

    # ── Style System ──

    {
        "id": "STYLE.predefined",
        "name": "Predefined styles (default, publication, presentation)",
        "category": "STYLE",
        "tests": [
            "test_style.py::TestSetStyle::test_set_style_predefined",
            "test_style.py::TestSetStyle::test_set_style_none_resets",
            "test_style.py::TestListStyles::test_list_styles_returns_list",
        ],
    },
    {
        "id": "STYLE.custom",
        "name": "Custom style dict and JSON persistence",
        "category": "STYLE",
        "tests": [
            "test_style.py::TestSetStyle::test_set_style_custom_dict",
            "test_style.py::TestSaveLoadStyle::test_save_and_load_style",
            "test_style.py::TestSaveLoadStyle::test_saved_style_is_valid_json",
            "test_style.py::TestDefaultStyle::test_get_style_returns_copy",
        ],
    },

    # ── Statistics (Phase 13.6.G.DF) ──

    {
        "id": "STATS.default_fields",
        "name": "Auto-detect default stats fields by plot type",
        "category": "STATS",
        "tests": [
            "test_stats_enhancements.py::TestIssue1_DefaultFieldsAdapt::test_format_stats_box_fallback_1d_detection",
        ],
    },
    {
        "id": "STATS.range_aware",
        "name": "Range-aware statistics (range_x, range_y)",
        "category": "STATS",
        "tests": [
            "test_stats_enhancements.py::TestIssue2_RangeAwareStats::test_range_y_only_for_2d",
            "test_stats_enhancements.py::TestIssue2_RangeAwareStats::test_empty_range_2d",
            "test_stats_enhancements.py::TestIssue2_2D_n_Semantics::test_2d_n_counts_both_valid",
        ],
    },
    {
        "id": "STATS.robust",
        "name": "Robust statistics (median, MAD)",
        "category": "STATS",
        "tests": [
            "test_stats_enhancements.py::TestIssue3_RobustStats::test_robust_empty_range",
            "test_stats_enhancements.py::TestIssue3_RobustStats::test_robust_2d_applies_to_y_only",
        ],
    },

    # ── Annotations (Phase 12.4b5) ──

    {
        "id": "ANNOT.statistics_box",
        "name": "Statistics annotation box",
        "category": "ANNOT",
        "tests": [
            "test_validation_display.py::TestStatisticsBox::test_statistics_box_created",
            "test_validation_display.py::TestStatisticsBox::test_statistics_box_with_expected",
            "test_validation_display.py::TestStatisticsBox::test_statistics_box_positions",
        ],
    },
    {
        "id": "ANNOT.reference_overlay",
        "name": "Reference function overlay (Gaussian, callable)",
        "category": "ANNOT",
        "tests": [
            "test_validation_display.py::TestReferenceOverlay::test_gaussian_overlay_created",
            "test_validation_display.py::TestReferenceOverlay::test_custom_callable_overlay",
            "test_validation_display.py::TestReferenceOverlay::test_overlay_has_label",
            "test_validation_display.py::TestCombinedUsage::test_pull_distribution_workflow",
        ],
    },

    # ── ADF Integration (Phase 6.8) ──

    {
        "id": "ADF.axis_titles",
        "name": "Duck-typed axis titles from AliasDataFrame, including per-component labels in vector profile facets",
        "category": "ADF",
        "tests": [
            "test_adf_integration.py::TestDuckTypedAxisTitles::test_hist_uses_axis_title",
            "test_adf_integration.py::TestDuckTypedAxisTitles::test_scatter_uses_axis_titles",
            "test_adf_integration.py::TestGetLabelMethod::test_get_label_with_title",
            "test_adf_integration.py::TestGetLabelMethod::test_get_label_without_title",
            "test_adf_integration.py::TestDFDrawDataSourceStorage::test_data_source_stored",
            # PHASE_13_86_DF Stage B-d: vector-facet axis metadata parity
            "test_phase_13_86_stage_bd.py::test_BD1_vector_facets_use_per_component_axis_title_metadata[draw]",
            "test_phase_13_86_stage_bd.py::test_BD1_vector_facets_use_per_component_axis_title_metadata[typed]",
            "test_phase_13_86_stage_bd.py::test_BD2_explicit_ylabel_still_wins_over_metadata",
            "test_phase_13_86_stage_bd.py::test_BD3_scalar_reference_behavior_unchanged",
        ],
    },

    # ── PyArrow (Phase 13.1.DF) ──

    {
        "id": "PYARROW.input",
        "name": "PyArrow Table input support",
        "category": "PYARROW",
        "tests": [
            "test_pyarrow_input.py::TestPyArrowInputAcceptance::test_init_pyarrow_table",
            "test_pyarrow_input.py::TestBackendProperty::test_backend_pyarrow",
            "test_pyarrow_input.py::TestResultsParity::test_hist_parity",
            "test_pyarrow_input.py::TestResultsParity::test_scatter_parity",
            "test_pyarrow_input.py::TestResultsParity::test_profile_parity",
            "test_pyarrow_input.py::TestResultsParity::test_hist2d_parity",
            "test_pyarrow_input.py::TestResultsParity::test_hexbin_parity",
        ],
    },

    # ── Faceting (Phase 6.4) ──

    {
        "id": "FACET.grid",
        "name": "Facet subplot grids (group_by + facet=True)",
        "category": "FACET",
        "tests": [
            "test_profile_phase13_12.py::TestFacetMode::test_facet_profile_with_new_params",
        ],
    },

    # ── Backward Compatibility ──

    {
        "id": "COMPAT.profile",
        "name": "Profile backward compatibility",
        "category": "COMPAT",
        "tests": [
            "test_profile_phase13_12.py::TestBackwardCompatibility::test_existing_call_unchanged",
            "test_profile_phase13_12.py::TestBackwardCompatibility::test_all_original_parameters_work",
        ],
    },

    # ── Vector Expression Interface (Phase 13.16.DF) ──

    {
        "id": "VECTOR.parse",
        "name": "Bracket syntax parsing with paren-aware split",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestParserScalar::test_parse_scalar_2d_unchanged",
            "test_vector.py::TestParserScalar::test_parse_scalar_with_paren_y",
            "test_vector.py::TestParserScalar::test_parse_three_colons_still_raises",
            "test_vector.py::TestParserVectorBroadcast::test_N1",
            "test_vector.py::TestParserVectorBroadcast::test_1N",
            "test_vector.py::TestParserVectorBroadcast::test_NN_equal",
            "test_vector.py::TestParserVectorBroadcast::test_NM_broadcast_mismatch_raises",
            "test_vector.py::TestParserParenInsideBracket::test_paren_comma_inside_bracket",
        ],
    },
    {
        "id": "VECTOR.dispatch",
        "name": "Vector dispatch across profile/hist/scatter/draw",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorDispatch::test_profile_N1",
            "test_vector.py::TestVectorDispatch::test_hist_1d_vector",
            "test_vector.py::TestVectorDispatch::test_scatter_NN",
            "test_vector.py::TestVectorDispatch::test_draw_dispatches_profile",
            "test_vector.py::TestVectorDispatch::test_draw_1d_auto_dispatches_hist",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R7_nonfaceted_hist_expression_vector_overlay_remains_supported",
        ],
    },
    {
        "id": "VECTOR.fail_fast",
        "name": "Fail-fast guards on hist2d/hexbin; per-pair for stats",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorFailFast::test_hist2d_vector_raises",
            "test_vector.py::TestVectorFailFast::test_hexbin_vector_raises",
            "test_vector.py::TestVectorFailFast::test_stats_vector_returns_list",
        ],
    },
    {
        "id": "VECTOR.style_channels",
        "name": "Vector + group_by style channel decomposition (P1-2)",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorChannels::test_default_vector_only_uses_color",
            "test_vector.py::TestVectorChannels::test_vector_style_linestyle_explicit",
            "test_vector.py::TestVectorChannels::test_same_channel_collision_raises",
            "test_vector.py::TestVectorChannels::test_vector_style_invalid_raises",
        ],
    },
    {
        "id": "VECTOR.contract",
        "name": "Return contract: stats_list, ylabel, auto_title",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorContract::test_stats_list_length",
            "test_vector.py::TestVectorContract::test_ylabel_common_prefix",
            "test_vector.py::TestVectorContract::test_auto_title_default_on_for_vector",
        ],
    },
    {
        "id": "VECTOR.color_cycle",
        "name": "Color cycle continuity with outer same=True (GPT5 fix)",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorColorCycle::test_fresh_vector_draw_resets_cycle",
            "test_vector.py::TestVectorColorCycle::test_vector_same_chain_continues_color_cycle",
            "test_vector.py::TestVectorColorCycle::test_outer_same_true_not_swallowed",
            # Phase 13.37 FIX1: vector+group_by rendering matrix invariance lock
            "test_phase_13_37_df_hist_robustness.py::TestPhase1336BackwardCompat::test_SO_COMPAT_3_vector_group_by_palette_and_channels_preserved",
        ],
    },
    {
        "id": "VECTOR.adf_integration",
        "name": "Vector through AliasDataFrame entry point (P0-3)",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorThroughADF::test_vector_through_adf_draw",
        ],
    },
    {
        "id": "VECTOR.invariance",
        "name": "Vector ≡ scalar same-loop semantic invariance (strong A≡B)",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorInvariance::test_vector_N1_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorInvariance::test_vector_1N_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorInvariance::test_vector_NN_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorInvariance::test_vector_hist_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorInvariance::test_vector_through_adf_equivalent_to_direct",
            "test_vector.py::TestVectorInvariance::test_vector_chain_continuity_equivalent_to_full_scalar_loop",
            "test_vector.py::TestVectorInvariance::test_vector_determinism",
        ],
    },

    # ── Phase 13.16.DF FIX1 (2026-04-14) — Vector kwarg propagation bug fix ──
    # Permanent capability matrix entries. Pre-fix (d662c0a5): all tests FAIL.
    # Post-fix (PHASE_13_16_DF_FIX1_END): all tests PASS.
    # Diagnostic role: localizes bugs to dfdraw vs ADF subproject.

    {
        "id": "VECTOR.kwarg_propagation",
        "name": "Vector path forwards all scalar-mode kwargs (FIX1)",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorKwargPropagation::test_vector_group_by_bins_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorKwargPropagation::test_vector_group_by_quantiles_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorKwargPropagation::test_vector_min_entries_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorKwargPropagation::test_vector_sort_groups_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorKwargPropagation::test_vector_linestyle_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorKwargPropagation::test_vector_weights_equivalent_to_scalar_loop",
            "test_vector.py::TestVectorKwargPropagation::test_vector_return_data_equivalent_to_scalar_loop",
        ],
    },
    {
        "id": "VECTOR.groupby_polish",
        "name": "Vector + group_by deduplicated legend, title, layout (FIX1)",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorGroupBy::test_vector_groupby_main_legend_dedup_count",
            "test_vector.py::TestVectorGroupBy::test_vector_groupby_secondary_legend_count",
            "test_vector.py::TestVectorGroupBy::test_vector_groupby_title_one_line",
            "test_vector.py::TestVectorGroupBy::test_vector_groupby_no_layout_warnings",
            "test_vector.py::TestVectorGroupBy::test_vector_groupby_real_world_reproducer",
        ],
    },
    {
        "id": "VECTOR.kwarg_surface",
        "name": "Vector dispatch forwards named-parameter surface + facet guard (FIX1)",
        "category": "VECTOR",
        "tests": [
            "test_vector.py::TestVectorKwargSurface::test_vector_profile_kwarg_surface_enumeration",
            "test_vector.py::TestVectorKwargSurface::test_vector_hist_kwarg_surface_enumeration",
            "test_vector.py::TestVectorKwargSurface::test_vector_scatter_kwarg_surface_enumeration",
            "test_vector.py::TestVectorKwargSurface::test_vector_draw_kwarg_surface_enumeration",
            "test_vector.py::TestVectorKwargSurface::test_vector_facet_with_vector_raises",
            "test_vector.py::TestVectorKwargSurface::test_all_forwarded_names_are_valid_signature_params",
        ],
    },
    # =========================================================================
    # Phase 13.25.DF FIX1: Quantile rendering on profile() (Phase A)
    # =========================================================================
    {
        "id": "QUANTILE.error_bars",
        "name": "Quantile error_bars mode (asymmetric bars from symmetric pair)",
        "category": "QUANTILE",
        "tests": [
            "test_quantiles_profile.py::TestQuantilePerBinCorrectness::test_q16_q84_per_bin_matches_nanpercentile",
            "test_quantiles_profile.py::TestQuantilePerBinCorrectness::test_q25_q75_per_bin_matches_nanpercentile",
            "test_quantiles_profile.py::TestQuantilePerBinCorrectness::test_q05_q95_per_bin_matches_nanpercentile",
            "test_quantiles_profile.py::TestQuantileErrorBarsRendering::test_error_bars_yerr_is_asymmetric",
            "test_quantiles_profile.py::TestQuantileErrorBarsRendering::test_error_bars_q_lower_below_mean",
            "test_quantiles_profile.py::TestQuantileErrorBarsRendering::test_error_bars_q_upper_above_mean",
            "test_quantiles_profile.py::TestQuantileErrorBarsRendering::test_error_bars_with_central_mean",
            "test_quantiles_profile.py::TestQuantileErrorBarsRendering::test_error_bars_with_central_median",
        ],
    },
    {
        "id": "QUANTILE.band",
        "name": "Quantile band mode (fill_between from symmetric triple)",
        "category": "QUANTILE",
        "tests": [
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_renders_polycollection",
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_alpha_default_is_025",
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_color_matches_central_line",
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_y_lower_equals_q_lower",
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_y_upper_equals_q_upper",
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_with_central_none",
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_alpha_from_style",
            "test_quantiles_profile.py::TestQuantileBandRendering::test_band_hatch_from_style",
        ],
    },
    {
        "id": "QUANTILE.central",
        "name": "Quantile central= parameter (mean/median/both/none)",
        "category": "QUANTILE",
        "tests": [
            "test_quantiles_profile.py::TestQuantileCentralLine::test_central_mean_matches_existing_gb_mean",
            "test_quantiles_profile.py::TestQuantileCentralLine::test_central_median_matches_nanmedian",
            "test_quantiles_profile.py::TestQuantileCentralLine::test_central_median_computed_when_0_5_not_in_quantiles",
            "test_quantiles_profile.py::TestQuantileCentralLine::test_central_both_renders_two_lines",
            "test_quantiles_profile.py::TestQuantileCentralLine::test_central_none_with_band_omits_central_line",
            "test_quantiles_profile.py::TestQuantileCentralLine::test_central_none_with_error_bars_raises_valueerror",
            "test_quantiles_profile.py::TestQuantileCentralLine::test_central_None_resolves_to_style_key",
        ],
    },
    {
        "id": "QUANTILE.auto_detection",
        "name": "Quantile mode auto-detection from list shape",
        "category": "QUANTILE",
        "tests": [
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_symmetric_pair_no_05_returns_error_bars",
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_symmetric_triple_with_05_returns_band",
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_symmetric_pair_p25_p75_returns_error_bars",
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_asymmetric_returns_discrete",
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_multi_pair_returns_nested_band",
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_single_value_returns_discrete",
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_out_of_range_raises_valueerror",
            "test_quantiles_profile.py::TestQuantileAutoDetection::test_empty_list_raises_valueerror",
        ],
    },
    {
        "id": "QUANTILE.style_keys",
        "name": "Quantile style keys (band.alpha, band.hatch, error_bars.capsize, central_default)",
        "category": "QUANTILE",
        "tests": [
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_band_alpha_default",
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_band_hatch_default",
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_capsize_default",
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_central_default",
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_override_band",
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_override_capsize",
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_save_load_roundtrip",
            "test_quantiles_profile.py::TestQuantileStyleKeyDefaults::test_namespace_integrity",
        ],
    },
    {
        "id": "QUANTILE.parity",
        "name": "Quantile determinism + backward-compat regression-lock",
        "category": "QUANTILE",
        "tests": [
            "test_quantiles_profile.py::TestQuantileDeterminism::test_det_error_bars_mean",
            "test_quantiles_profile.py::TestQuantileDeterminism::test_det_band_mean",
            "test_quantiles_profile.py::TestQuantileDeterminism::test_det_quantile_arrays",
            "test_quantiles_profile.py::TestQuantileBackwardCompat::test_no_quantiles_produces_one_errorbar_container",
            "test_quantiles_profile.py::TestQuantileBackwardCompat::test_no_quantiles_stats_match_reference",
            "test_quantiles_profile.py::TestQuantileBackwardCompat::test_production_pattern_unchanged",
        ],
    },
    # =========================================================================
    # BUG_dfdraw_20260505: Boolean expression crash fix
    # =========================================================================
    # =========================================================================
    # BUG_dfdraw_20260505: Boolean expression crash fix (Phase 13.25.DF FIX1)
    # =========================================================================
    {
        "id": "COMPAT.bool_expression",
        "name": "Boolean expression input (==, !=, >, <, &, |, ~) on all plot functions",
        "category": "COMPAT",
        "tests": [
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_equality_bool_histogram",
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_inequality_bool",
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_greater_than_bool",
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_logical_and_bool",
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_logical_or_bool",
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_logical_not_bool",
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_bool_group_by",
            "test_quantiles_profile.py::TestBoolExpressionHistogram::test_bool_values_correct",
            "test_quantiles_profile.py::TestBoolExpressionProfile::test_bool_y_profile",
            "test_quantiles_profile.py::TestBoolExpressionProfile::test_bool_x_profile",
            "test_quantiles_profile.py::TestBoolExpressionProfile::test_bool_y_with_quantiles",
        ],
    },
    # =========================================================================
    # Phase 13.26.DF (Phase B): N-Channel Framework — CHANNEL.* features
    # =========================================================================
    # Status: Planned (Commit 1 scaffolding; tests are pytest-skip stubs).
    # Will flip to Verified after Commit 2 implementation lands.
    {
        "id": "CHANNEL.assignment",
        "name": "Algorithm A: automatic visual-channel assignment for N data channels",
        "category": "CHANNEL",
        "tests": [
            "test_channel_assignment.py::TestChannelAssignment1Active::test_1ch_vector_alone_gets_color",
            "test_channel_assignment.py::TestChannelAssignment1Active::test_1ch_groupby_alone_gets_color",
            "test_channel_assignment.py::TestChannelAssignment1Active::test_1ch_quantiles_discrete_alone_gets_linestyle",
            "test_channel_assignment.py::TestChannelAssignment1Active::test_1ch_quantiles_band_no_channel",
            "test_channel_assignment.py::TestChannelAssignment2Active::test_2ch_vector_groupby",
            "test_channel_assignment.py::TestChannelAssignment2Active::test_2ch_vector_groupby_unconditional_on_cardinality",
            "test_channel_assignment.py::TestChannelAssignment2Active::test_2ch_groupby_quantiles_discrete",
            "test_channel_assignment.py::TestChannelAssignment2Active::test_2ch_vector_quantiles_discrete",
            "test_channel_assignment.py::TestChannelAssignment2Active::test_2ch_groupby_quantiles_band",
            "test_channel_assignment.py::TestChannelAssignment2Active::test_2ch_vector_quantiles_band",
            "test_channel_assignment.py::TestChannelAssignment3Active::test_3ch_default",
            "test_channel_assignment.py::TestChannelAssignment3Active::test_3ch_with_band_is_2ch",
            "test_channel_assignment.py::TestChannelAssignment3Active::test_3ch_unconditional_on_cardinality",
            "test_channel_assignment.py::TestChannelAssignment3Active::test_3ch_renders_correctly",
            "test_channel_assignment.py::TestChannelAssignment3Active::test_3ch_with_central_mean",
            "test_channel_assignment.py::TestChannelAssignment3Active::test_3ch_with_central_none",
            "test_channel_assignment.py::TestChannelCollision::test_collision_vector_group_same_channel",
            "test_channel_assignment.py::TestChannelCollision::test_collision_vector_quantile_same_channel",
            "test_channel_assignment.py::TestChannelCollision::test_collision_group_quantile_same_channel",
            "test_channel_assignment.py::TestChannelCollision::test_no_collision_when_zero_cost",
            "test_channel_assignment.py::TestChannelCapacity::test_overflow_color_gt_10",
            "test_channel_assignment.py::TestChannelCapacity::test_overflow_linestyle_gt_4",
            "test_channel_assignment.py::TestChannelCapacity::test_overflow_marker_gt_8",
            "test_channel_assignment.py::TestChannelCapacity::test_overflow_warn_mode",
            "test_channel_assignment.py::TestChannelUserOverride::test_percall_wins_over_style_default",
            "test_channel_assignment.py::TestChannelUserOverride::test_style_default_wins_over_explicit_rule",
            "test_channel_assignment.py::TestChannelUserOverride::test_quantile_style_override",
            "test_channel_assignment.py::TestChannelUserOverride::test_all_three_overridden",
            "test_channel_assignment.py::TestChannelStyleOverride::test_set_priority_changes_assignment",
            "test_channel_assignment.py::TestChannelStyleOverride::test_set_cycles_changes_capacity",
            "test_channel_assignment.py::TestChannelStyleOverride::test_save_load_round_trips_channels_keys",
            "test_channel_assignment.py::TestChannelStyleOverride::test_set_style_validates_list_values",
            "test_channel_assignment.py::TestChannelStyleOverride::test_default_style_has_all_channels_keys",
            "test_channel_assignment.py::TestChannelStyleOverride::test_namespace_integrity",
            "test_channel_assignment.py::TestProductionPatternBackwardCompat::test_groupby_quantiles8_structurally_equal",
            "test_channel_assignment.py::TestProductionPatternBackwardCompat::test_groupby_quantiles8_stats_rtol_1e_12",
            "test_channel_assignment.py::TestProductionPatternBackwardCompat::test_simple_profile_with_auto_title_unchanged",
            "test_channel_assignment.py::TestProductionPatternBackwardCompat::test_quantiles_016_084_error_bars_unchanged",
            "test_channel_assignment.py::TestProductionPatternBackwardCompat::test_makeSmoothMaps_kwargs_signature_unchanged",
            "test_channel_assignment.py::TestIdempotency::test_vector_path_calls_assign_once",
            "test_channel_assignment.py::TestIdempotency::test_scalar_path_calls_assign_once",
        ],
    },
    {
        "id": "CHANNEL.nested_band",
        "name": "Nested-band detection (>=2 symmetric pairs, central optional) and rendering",
        "category": "CHANNEL",
        "tests": [
            "test_channel_assignment.py::TestNestedBand::test_nested_band_detection_5_entry",
            "test_channel_assignment.py::TestNestedBand::test_nested_band_detection_no_central",
            "test_channel_assignment.py::TestNestedBand::test_nested_band_renders_polycollections",
            "test_channel_assignment.py::TestNestedBand::test_nested_band_outer_alpha_lt_inner",
            "test_channel_assignment.py::TestNestedBand::test_nested_band_max_3",
        ],
    },
    {
        "id": "CHANNEL.factored_legend",
        "name": "Factored legend with section headers (sum-not-product entry count)",
        "category": "CHANNEL",
        "tests": [
            "test_channel_assignment.py::TestFactoredLegend::test_factored_legend_entry_count_is_sum_not_product",
            "test_channel_assignment.py::TestFactoredLegend::test_factored_legend_has_section_headers",
            "test_channel_assignment.py::TestFactoredLegend::test_factored_false_uses_flat_dedup",
            "test_channel_assignment.py::TestFactoredLegend::test_2ch_legend_also_factored",
        ],
    },

    # ── Phase 13.27.DF Commit 2 (Phase D): Selection/Weights Vectors + delta_facet ──

    {
        "id": "CHANNEL.selection_delta",
        "name": "selection_delta channel (per-curve selection_vector) — AD-61, AD-66, AD-67",
        "category": "CHANNEL",
        "tests": [
            "test_phase_13_27_commit2_selection_weights.py::TestSelectionDelta_Profile::test_SDP_1_1ch_selection_alone_gets_color",
            "test_phase_13_27_commit2_selection_weights.py::TestSelectionDelta_Profile::test_SDP_2_2ch_selection_vector_inner",
            "test_phase_13_27_commit2_selection_weights.py::TestSelectionDelta_Profile::test_SDP_3_selection_vector_with_global_selection",
            "test_phase_13_27_commit2_selection_weights.py::TestSelectionDelta_Hist::test_SDH_3_hist2d_with_selection_vector_typeerror",
        ],
    },
    {
        "id": "CHANNEL.weights_delta",
        "name": "weights_delta channel (per-curve weights_vector) — AD-61, AD-66, AD-67",
        "category": "CHANNEL",
        "tests": [
            "test_phase_13_27_commit2_selection_weights.py::TestWeightsDelta_Profile::test_WDP_1_1ch_weights_alone_gets_color",
            "test_phase_13_27_commit2_selection_weights.py::TestWeightsDelta_Profile::test_WDP_3_weights_vector_with_global_weights",
            "test_phase_13_27_commit2_selection_weights.py::TestWeightsDelta_Scatter::test_WDS_1_scatter_weights_vector_warns_once",
            "test_phase_13_27_commit2_selection_weights.py::TestWeightsDelta_Hist::test_WDH_3_hist2d_with_weights_vector_typeerror",
        ],
    },
    {
        "id": "CHANNEL.compose_inner",
        "name": "vector_compose='inner' — element-wise pairing (AD-62)",
        "category": "CHANNEL",
        "tests": [
            "test_phase_13_27_commit2_selection_weights.py::TestComposeInnerOuter::test_CIO_1_2axis_inner_matched_lengths",
            "test_phase_13_27_commit2_selection_weights.py::TestComposeInnerOuter::test_CIO_2_2axis_inner_mismatched_raises",
            "test_phase_13_27_commit2_selection_weights.py::TestComposeInnerOuter::test_CIO_4_3axis_inner_all_equal",
            "test_phase_13_27_commit2_selection_weights.py::TestComposeInnerOuter::test_CIO_5_3axis_inner_mismatched_raises",
        ],
    },
    {
        "id": "CHANNEL.compose_outer",
        "name": "vector_compose='outer' — cross-product (AD-62)",
        "category": "CHANNEL",
        "tests": [
            "test_phase_13_27_commit2_selection_weights.py::TestComposeInnerOuter::test_CIO_3_2axis_outer_creates_mxn",
            "test_phase_13_27_commit2_selection_weights.py::TestComposeInnerOuter::test_CIO_6_3axis_outer_creates_mxnxp",
        ],
    },
    {
        "id": "CHANNEL.delta_facet_label",
        "name": "Per-curve label management for selection_delta/weights_delta channels",
        "category": "CHANNEL",
        "tests": [
            "test_phase_13_27_commit2_selection_weights.py::TestSelectionDelta_Profile::test_SDP_4_selection_labels_override_accepted",
            "test_phase_13_27_commit2_selection_weights.py::TestSelectionDelta_Profile::test_SDP_5_selection_truncate_style_key_registered",
            "test_phase_13_27_commit2_selection_weights.py::TestWeightsDelta_Profile::test_WDP_4_weights_labels_kwarg_plumbed",
        ],
    },

    # ── Phase 13.28.DF: Robust Data Handling (NaN/Inf + Hybrid Autorange) ──

    {
        "id": "DATA.nan_policy",
        "name": "Optional NaN/inf filter with nan_policy parameter",
        "category": "DATA",
        "tests": [
            "test_data_sanitize_autorange.py::TestNaNInfFilter::test_inf_filtered_silently_with_default_policy",
            "test_data_sanitize_autorange.py::TestNaNInfFilter::test_nan_filtered_silently_with_default_policy",
            "test_data_sanitize_autorange.py::TestNanPolicy::test_nan_policy_raise",
            "test_data_sanitize_autorange.py::TestNanPolicy::test_nan_policy_warn_emits_warning_then_filters",
            "test_data_sanitize_autorange.py::TestNanPolicy::test_nan_policy_filter_preserves_pre_phase_behavior",
            "test_data_sanitize_autorange.py::TestNanPolicy::test_nan_policy_invalid_value_raises",
        ],
    },
    {
        "id": "DATA.counters",
        "name": "Stats dict counters: n_input, n_filtered, n_inf_*, n_nan_*",
        "category": "DATA",
        "tests": [
            "test_data_sanitize_autorange.py::TestNaNInfFilter::test_inf_y_only_counted_correctly",
            "test_data_sanitize_autorange.py::TestNaNInfFilter::test_no_finite_data_warns_with_filter_policy",
            "test_data_sanitize_autorange.py::TestNaNInfFilter::test_clean_data_no_counters_change",
            "test_data_sanitize_autorange.py::TestStatsDictAdditive::test_sanitize_stats_keys_present_and_well_typed",
            "test_data_sanitize_autorange.py::TestStatsDictAdditive::test_sanitize_counters_arithmetic_consistent",
        ],
    },
    {
        "id": "AUTORANGE.hybrid",
        "name": "Hybrid autorange (outlier-aware: robust + minmax combined)",
        "category": "AUTORANGE",
        "tests": [
            "test_data_sanitize_autorange.py::TestHybridAutorange::test_clean_gaussian_uses_minmax",
            "test_data_sanitize_autorange.py::TestHybridAutorange::test_outlier_high_clips_to_robust",
            "test_data_sanitize_autorange.py::TestHybridAutorange::test_outlier_low_clips_to_robust",
            "test_data_sanitize_autorange.py::TestHybridAutorange::test_asymmetric_distribution_one_sided_clip",
            "test_data_sanitize_autorange.py::TestHybridAutorange::test_constant_data_returns_unit_range",
        ],
    },
    {
        "id": "AUTORANGE.minmax",
        "name": "Minmax autorange strategy (backward compat preset)",
        "category": "AUTORANGE",
        "tests": [
            "test_data_sanitize_autorange.py::TestAutorangeStrategies::test_minmax_strategy_equals_data_min_max",
            "test_data_sanitize_autorange.py::TestAutorangeStrategies::test_invalid_strategy_raises",
        ],
    },
    {
        "id": "AUTORANGE.percentile",
        "name": "Percentile autorange strategies (percentile_99, percentile_95)",
        "category": "AUTORANGE",
        "tests": [
            "test_data_sanitize_autorange.py::TestAutorangeStrategies::test_percentile_99_clips_to_quantiles",
        ],
    },
    {
        "id": "AUTORANGE.diagnostics",
        "name": "Stats keys autorange_used + autorange_strategy (AD-77)",
        "category": "AUTORANGE",
        "tests": [
            "test_data_sanitize_autorange.py::TestStatsDictAdditive::test_compute_autorange_returns_finite_tuple",
        ],
    },

    # ── Phase 13.27.DF Commit 2 FIX1 — Histogram weights (HSW) ──

    {
        "id": "HIST.weights",
        "name": "hist() weights= column or expression — Phase 13.27 Commit 2 FIX1",
        "category": "DATA",
        "tests": [
            "test_phase_13_27_commit2_selection_weights.py::TestPhase_13_27_Commit2_FIX1::test_HSW_1_hist_weights_column_renders_weighted",
            "test_phase_13_27_commit2_selection_weights.py::TestPhase_13_27_Commit2_FIX1::test_HSW_2_hist_weights_expression_renders_weighted",
            "test_phase_13_27_commit2_selection_weights.py::TestPhase_13_27_Commit2_FIX1::test_HSW_3_hist_weights_with_norm_probability",
            "test_phase_13_27_commit2_selection_weights.py::TestPhase_13_27_Commit2_FIX1::test_HSW_4_hist_weights_with_group_by_raises",
            "test_phase_13_27_commit2_selection_weights.py::TestPhase_13_27_Commit2_FIX1::test_HSW_5_hist_no_weights_backward_compat",
        ],
    },

    # ── Phase 13.30.DF — Column reference parameter validation (Class-2) ──

    {
        "id": "COLUMN_REF.validation",
        "name": "Column-reference parameter validation (Class-2 actionable errors) — Phase 13.30",
        "category": "COLUMN_REF",
        "tests": [
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Profile::test_groupby_missing_column_raises_clear_error",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Profile::test_groupby_existing_column_unchanged",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Profile::test_groupby_none_unchanged",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Profile::test_weights_expression_still_works",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Hist::test_hist_groupby_missing_raises",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Hist::test_hist_groupby_existing_unchanged",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Hist::test_hist2d_no_groupby_param_unchanged",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Scatter::test_scatter_groupby_missing_raises",
            "test_phase_13_30_column_reference_validation.py::TestColumnReferenceValidation_Scatter::test_scatter_groupby_existing_unchanged",
            "test_phase_13_30_column_reference_validation.py::TestR6ColumnReferenceValidator::test_r6_catches_invented_param_in_tuple",
            "test_phase_13_30_column_reference_validation.py::TestR6ColumnReferenceValidator::test_r6_tuples_are_subset_of_forwarded",
            "test_phase_13_30_column_reference_validation.py::TestProductionReproducer::test_production_reproducer_now_raises_not_silent",
        ],
    },

    # ── Phase 13.31.DF — facet_by column-name mode (AD-78) ──

    {
        "id": "FACET.column_mode",
        "name": "facet_by accepts DataFrame column name (AD-78) — Phase 13.31",
        "category": "FACET",
        "tests": [
            "test_phase_13_31_facet_by_column.py::TestPhase1330Safe::test_channel_facet_by_group_by_does_not_raise_p1330",
            "test_phase_13_31_facet_by_column.py::TestPhase1330Safe::test_channel_facet_by_quantiles_does_not_raise_p1330",
            "test_phase_13_31_facet_by_column.py::TestPhase1330Safe::test_channel_facet_by_vector_does_not_raise_p1330",
            "test_phase_13_31_facet_by_column.py::TestColumnNameMode_Numeric::test_int_column_facet_produces_n_subplots",
            "test_phase_13_31_facet_by_column.py::TestColumnNameMode_Numeric::test_float_column_facet_works",
            "test_phase_13_31_facet_by_column.py::TestColumnNameMode_Numeric::test_subplot_titles_show_facet_value",
            "test_phase_13_31_facet_by_column.py::TestColumnNameMode_String::test_string_column_facet_works_without_quoting_issue",
            "test_phase_13_31_facet_by_column.py::TestOrthogonalComposition::test_facet_by_column_AND_group_by_compose",
            "test_phase_13_31_facet_by_column.py::TestAmbiguityError::test_typo_facet_by_raises_with_both_alternatives",
            "test_phase_13_31_facet_by_column.py::TestAmbiguityError::test_error_message_lists_available_columns",
            "test_phase_13_31_facet_by_column.py::TestCardinalityCap::test_column_facet_too_many_unique_values_triggers_cap",
            "test_phase_13_31_facet_by_column.py::TestRegressionCommit1::test_channel_group_by_mode_suppresses_inner_group_by",
        ],
    },

    # ── Phase 13.32.DF — group_by × quantiles × facet_by binning (AD-79) ──

    {
        "id": "FACET.column_mode_binning",
        "name": "facet_by_bins / facet_by_quantiles auto-binning of float column facets (AD-79) — Phase 13.32 Sub-fix 3",
        "category": "FACET",
        "tests": [
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3Profile::test_facet_by_bins_on_column_facet",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3Profile::test_facet_by_quantiles_on_column_facet",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3Profile::test_facet_by_bins_on_channel_facet_raises",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3Profile::test_facet_by_bins_quantiles_mutual_exclusion",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3Profile::test_facet_by_bins_without_facet_by_raises",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3AllPlots::test_facet_by_bins_for_hist",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3AllPlots::test_facet_by_bins_for_hist2d",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix3AllPlots::test_facet_by_bins_for_scatter",
        ],
    },
    {
        "id": "PROFILE.quantiles_grouped",
        "name": "Per-group quantile band/discrete rendering on profile() — Phase 13.32 Sub-fix 2",
        "category": "QUANTILE",
        "tests": [
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix2::test_quantile_band_per_group_color",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix2::test_quantile_discrete_per_group",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix2::test_stats_dict_quantile_keys_present",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix2::test_weights_compose_with_groupby_quantiles",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix2::test_nested_band_with_groupby_raises",
            "test_phase_13_32_groupby_quantiles_facet.py::TestSubfix2::test_discrete_grouped_uses_group_color_dashed",
        ],
    },

    # ── Phase 13.32.DF FIX1 — Faceted rendering bug fixes (BUG-001/002/003) ──

    {
        "id": "FACET.title_display_name",
        "name": "Subplot titles show original facet_by name, never internal __dfdraw_facet_bin__ (BUG-001) — Phase 13.32 FIX1",
        "category": "FACET",
        "tests": [
            "test_phase_13_32_df_fix1.py::TestBUG001FacetBinNameLeak::test_BUG001_facet_bin_col_name_not_in_subplot_titles",
        ],
    },
    {
        "id": "FACET.auto_title",
        "name": "auto_title=True produces fig.suptitle in faceted mode (BUG-002) — Phase 13.32 FIX1",
        "category": "FACET",
        "tests": [
            "test_phase_13_32_df_fix1.py::TestBUG002AutoTitleInFacetedMode::test_BUG002_auto_title_sets_suptitle_in_faceted_mode",
            "test_phase_13_32_df_fix1.py::TestBUG002AutoTitleInFacetedMode::test_BUG002_auto_title_channel_mode_facet_no_NameError",
        ],
    },
    {
        "id": "FACET.numeric_bin_sort",
        "name": "Facet bin panels in numeric order, not lexicographic (BUG-003) — Phase 13.32 FIX1",
        "category": "FACET",
        "tests": [
            "test_phase_13_32_df_fix1.py::TestBUG003FacetBinNumericSort::test_BUG003_facet_bins_sorted_numerically_not_lexicographically",
        ],
    },

    # ── Phase 13.33.DF — Normalized Differential Profiles (AD-80/81/82) ──

    {
        "id": "NORMALIZE.delta",
        "name": "normalize='delta': v[0]-v[1] per bin with SEM error propagation — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeDelta::test_ND_1_basic_delta",
            "test_normalize.py::TestNormalizeDelta::test_ND_2_delta_error_formula",
            "test_normalize.py::TestNormalizeDelta::test_ND_3_stats_dict_structure",
        ],
    },
    {
        "id": "NORMALIZE.ratio",
        "name": "normalize='ratio': v[0]/v[1] with delta-method error, zero-denom mask — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeRatio::test_NR_1_basic_ratio",
            "test_normalize.py::TestNormalizeRatio::test_NR_2_zero_denominator_masked",
            "test_normalize.py::TestNormalizeRatio::test_NR_3_ratio_error_formula",
        ],
    },
    {
        "id": "NORMALIZE.log_ratio",
        "name": "normalize='log_ratio': ln(v[0]/v[1]) with non-positive mean mask — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeLogRatio::test_NL_1_basic_log_ratio",
            "test_normalize.py::TestNormalizeLogRatio::test_NL_2_non_positive_mean_masked",
        ],
    },
    {
        "id": "NORMALIZE.pull",
        "name": "normalize='pull': (v[0]-v[1])/sigma with +/-1sigma/+/-2sigma bands (AD-82) — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizePull::test_NP_1_basic_pull_dimensionless",
            "test_normalize.py::TestNormalizePull::test_NP_2_pull_bands_rendered",
        ],
    },
    {
        "id": "NORMALIZE.callable",
        "name": "normalize=callable: user-supplied f(stats_0, stats_1) -> (values, errors) — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeCallable::test_NC_1_callable_with_errors",
            "test_normalize.py::TestNormalizeCallable::test_NC_2_callable_values_only",
        ],
    },
    {
        "id": "NORMALIZE.layout",
        "name": "normalize_layout: overlay+diff (2-panel) vs diff_only (single panel) — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeLayout::test_NLY_1_overlay_diff_creates_two_panels",
            "test_normalize.py::TestNormalizeLayout::test_NLY_2_diff_only_single_panel",
            "test_normalize.py::TestNormalizeLayout::test_NLY_3_height_ratio_style_respected",
        ],
    },
    {
        "id": "NORMALIZE.sign_convention",
        "name": "AD-80 sign convention: vector[0]=signal, vector[1]=reference; delta=signal-reference — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeSignConvention::test_NSC_1_signal_above_reference_delta_positive",
        ],
    },
    {
        "id": "NORMALIZE.single_y_convention",
        "name": "Single-Y + selection_vector + normalize forces vector_compose='outer' internally (§6 directive) — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeSingleYConvention::test_NSY_1_single_y_default_inner_works",
            "test_normalize.py::TestNormalizeSingleYConvention::test_NSY_2_single_y_explicit_outer_equivalent",
        ],
    },
    {
        "id": "NORMALIZE.backward_compat",
        "name": "normalize=None preserves pre-Phase-13.33 behavior bit-identical — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeBackwardCompat::test_NBC_1_default_normalize_none_unchanged",
        ],
    },
    {
        "id": "NORMALIZE.validation",
        "name": "normalize input validation: wrong vector count, invalid mode, same=True conflict — Phase 13.33 M1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeValidation::test_NV_1_wrong_vector_count_raises",
            "test_normalize.py::TestNormalizeValidation::test_NV_2_invalid_mode_string_raises",
            "test_normalize.py::TestNormalizeValidation::test_NV_3_same_true_with_normalize_raises",
        ],
    },
    {
        "id": "NORMALIZE.group_by_compose",
        "name": "group_by + normalize: per-group differential rendering — Phase 13.33 M2",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeGroupBy::test_NG_1_basic_group_by_3_fills",
            "test_normalize.py::TestNormalizeGroupBy::test_NG_2_per_group_delta_recovers_offset",
            "test_normalize.py::TestNormalizeGroupBy::test_NG_3_stats_dict_grouped_structure",
        ],
    },
    {
        "id": "NORMALIZE.facet_by_compose",
        "name": "facet_by + normalize: K x 2 grid with per-facet independent differential; facet_by_bins/_quantiles raises (NF.3 workaround-hint lock) — Phase 13.33 M2 + FIX1",
        "category": "NORMALIZE",
        "tests": [
            "test_normalize.py::TestNormalizeFacetBy::test_NF_1_k_by_2_grid",
            "test_normalize.py::TestNormalizeFacetBy::test_NF_2_per_facet_independent_computation",
            "test_normalize.py::TestNormalizeFacetBy::test_NF_3_facet_by_bins_with_normalize_raises_with_workaround_hint",
        ],
    },

    # ── Phase 13.34.DF M2 — Robustness gap invariance tests ──

    {
        "id": "ROBUSTNESS.median_mad_sigma",
        "name": "central='median' must use MAD-sigma error bars (Phase 13.33 CRR §11 pre-existing inconsistency lock; xfail until source-side fix) — Phase 13.34 M2",
        "category": "ROBUSTNESS",
        "tests": [
            "test_phase_13_34_df_m2_robustness.py::TestMedianMADSigma::test_MED_1_median_uses_mad_sigma_for_errors",
        ],
    },
    {
        "id": "ROBUSTNESS.stats_schema",
        "name": "Stats dict key contract per plot kind — locks against silent renames breaking ADF/RootInteractive — Phase 13.34 M2",
        "category": "ROBUSTNESS",
        "tests": [
            "test_phase_13_34_df_m2_robustness.py::TestStatsDictSchema::test_STATS_profile_keys_present",
            "test_phase_13_34_df_m2_robustness.py::TestStatsDictSchema::test_STATS_normalize_keys_single_curve",
            "test_phase_13_34_df_m2_robustness.py::TestStatsDictSchema::test_STATS_normalize_keys_grouped",
        ],
    },
    {
        "id": "ROBUSTNESS.kwarg_composition",
        "name": "Feature interaction tests — would have caught BUG-001/002/003 at delivery; locks 5 known kwarg interaction pairs — Phase 13.34 M2",
        "category": "ROBUSTNESS",
        "tests": [
            "test_phase_13_34_df_m2_robustness.py::TestKwargComposition::test_X_facet_bins_with_auto_title",
            "test_phase_13_34_df_m2_robustness.py::TestKwargComposition::test_X_facet_bins_with_subplot_titles",
            "test_phase_13_34_df_m2_robustness.py::TestKwargComposition::test_X_facet_bins_with_group_by_composition",
            "test_phase_13_34_df_m2_robustness.py::TestKwargComposition::test_X_normalize_with_facet_by_column_mode",
            "test_phase_13_34_df_m2_robustness.py::TestKwargComposition::test_X_channel_mode_facet_with_auto_title",
        ],
    },

    # ── Phase 13.37.DF — Histogram Robustness (BUG-014/015/016 + hist_errors + linestyle_cycle) ──

    {
        "id": "HIST.step_per_group_color",
        "name": "histtype='step' renders distinct per-group edgecolors (BUG-014 closed; extends Phase 13.36 sentinel to edgecolor) — Phase 13.37.DF",
        "category": "HIST",
        "tests": [
            "test_phase_13_37_df_hist_robustness.py::TestBUG014StepColor::test_STEP1_default_per_group_step_colors",
            "test_phase_13_37_df_hist_robustness.py::TestBUG014StepColor::test_STEP2_bar_histtype_unchanged",
            "test_phase_13_37_df_hist_robustness.py::TestBUG014StepColor::test_STEP3_user_edgecolor_wins_over_step_cycle",
            "test_phase_13_37_df_hist_robustness.py::TestBUG014StepColor::test_STEP4_stepfilled_edgecolor_untouched",
        ],
    },
    {
        "id": "PROFILE.float_group_by_guard",
        "name": "profile() float group_by with no bins + nunique>20 raises ValueError with group_by_bins=N guidance (BUG-015; mirrors Phase 13.35 hist BUG-012) — Phase 13.37.DF",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_37_df_hist_robustness.py::TestBUG015ProfileGuard::test_GUARD1_float_no_bins_raises",
            "test_phase_13_37_df_hist_robustness.py::TestBUG015ProfileGuard::test_GUARD2_with_bins_no_error",
        ],
    },
    {
        "id": "HIST.interval_sort_numeric",
        "name": "pd.Interval group legend sorted by numeric .left (BUG-016; hasattr-guard extension of _interval_sort_key) — Phase 13.37.DF",
        "category": "HIST",
        "tests": [
            "test_phase_13_37_df_hist_robustness.py::TestBUG016IntervalSort::test_SORT1_bins_crossing_10_numeric_order",
            "test_phase_13_37_df_hist_robustness.py::TestBUG016IntervalSort::test_SORT2_positive_control_lexicographic_would_fail",
            "test_phase_13_37_df_hist_robustness.py::TestBUG016IntervalSort::test_SORT3_categorical_string_groups_unaffected",
        ],
    },
    {
        "id": "HIST.hist_errors",
        "name": "Poisson error bar overlay (hist_errors=True): √n raw / √n/N probability / √n/(N·bw_i) density (per-bin); weighted Poisson via Σw²; zero-bin masking; ungrouped+bins=int safe; Phase 13.36 color sentinel preserved — Phase 13.37.DF",
        "category": "HIST",
        "tests": [
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE1_unnormalized_sqrt_n",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE2_probability_norm",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE3_density_equal_width",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE4_default_no_errorbars",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE5_zero_count_bins_skipped",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE6_color_override_phase_13_36",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE7_min_entries_filters_errorbars",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE8_density_variable_bin_widths",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HE9_ungrouped_bins_int_no_crash",
            "test_phase_13_37_df_hist_robustness.py::TestHistErrors::test_HEstyle_keys_registered",
        ],
    },
    {
        "id": "PROFILE_HIST.linestyle_cycle",
        "name": "linestyle_cycle=True cycles per-group linestyles from channels.cycles.linestyle on profile() and hist(); user-explicit linestyle= wins via _ud_user_linestyle sentinel (extends Phase 13.36 Edit 17 pattern) — Phase 13.37.DF",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_37_df_hist_robustness.py::TestLinestyleCycle::test_LC1_profile_distinct_linestyles",
            "test_phase_13_37_df_hist_robustness.py::TestLinestyleCycle::test_LC2_default_unchanged",
            "test_phase_13_37_df_hist_robustness.py::TestLinestyleCycle::test_LC3_user_linestyle_wins_over_cycle",
            "test_phase_13_37_df_hist_robustness.py::TestLinestyleCycle::test_LC4_same_true_overlay_distinct_linestyles",
            "test_phase_13_37_df_hist_robustness.py::TestLinestyleCycle::test_LC5_hist_step_per_group_linestyle",
        ],
    },
    # ====================================================================== #
    # Phase 13.38.DF — Scatter enhancements: BUG-017 + xerr/yerr + expression #
    # ====================================================================== #
    {
        "id": "FACET.float_facet_by_guard",
        "name": "_dispatch_faceted_render() float facet_by + no bins + nunique>20 raises ValueError with facet_by_bins=N / facet_by_quantiles=N guidance (BUG-017; third instance of BUG-012/BUG-015 float-guard class) — Phase 13.38.DF",
        "category": "FACET",
        "tests": [
            "test_phase_13_38_df_scatter_enhancements.py::TestFacetByFloatGuard::test_FBGUARD_1_float_facet_by_no_bins_raises",
            "test_phase_13_38_df_scatter_enhancements.py::TestFacetByFloatGuard::test_FBGUARD_2_float_facet_by_with_bins_no_error",
        ],
    },
    {
        "id": "SCATTER.xerr_yerr",
        "name": "scatter() xerr/yerr from column name or df.eval() expression. Render via ax.errorbar() when either provided; ax.scatter() otherwise (dispatch invariance). Three-tier NaN policy: raise on 100%, warn at >50%, silent zeroing at ≤50%. nanfrac in stats dict. Style keys: scatter.error_capsize=2, scatter.error_elinewidth=1.0, scatter.error_ecolor=None — Phase 13.38.DF",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_1_yerr_column_extents_match",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_2_xerr_column_extents_match",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_3_both_xerr_yerr_simultaneously",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_4_yerr_dfeval_expression",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_5_default_dispatch_invariance",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_6_nan_policy_three_tiers",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_7_style_keys_registered",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_8_group_by_plus_yerr",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterErrorBars::test_SE_9_xerr_plus_facet_by",
        ],
    },
    {
        "id": "SCATTER.expression_color",
        "name": "scatter() color= accepts df.eval() expression (e.g. color='abs(tgl)'). _process_color() dispatch reordered (CP0-1): None → array → column → fixed-color (to_rgba) → df.eval → terminal. Column-name check precedes to_rgba() to preserve backward compat for columns named after matplotlib colors ('b', 'r', 'k') — Phase 13.38.DF",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionColor::test_ECM_1_expression_color_colormap_applied",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionColor::test_ECM_2_column_color_byte_identical_backward_compat",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionColor::test_ECM_3_invalid_expression_actionable_error",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionColor::test_ECM_6_column_name_collision_with_named_color",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionColor::test_ECM_7_expression_color_plus_group_by_behavior_locked",
        ],
    },
    {
        "id": "SCATTER.expression_marker",
        "name": "scatter() marker= accepts boolean df.eval() expression (e.g. marker='ncl > 100'); True → 's', False → 'o'. Per-point rendering via np.unique loop with label='_nolegend_' (no spurious legend entries) — Phase 13.38.DF",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionMarker::test_ECM_4_boolean_marker_two_marker_encoding",
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionMarker::test_ECM_8_per_point_marker_legend_no_duplicates",
        ],
    },
    {
        "id": "SCATTER.expr_compose",
        "name": "scatter() expression color + expression marker composition: both encodings simultaneously on single-path scatter. Each marker subgroup carries its own colormap array — Phase 13.38.DF",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_38_df_scatter_enhancements.py::TestScatterExpressionMarker::test_ECM_5_expression_color_plus_expression_marker_compose",
        ],
    },
    # ── Phase 13.39.DF: 2D Profile + Time Axis + Scatter3D ──
    {
        "id": "PROFILE.profile2d",
        "name": "profile('z:y:x') → 2D mean heatmap via scipy.stats.binned_statistic_2d + ax.pcolormesh. Supports bins=[nx,ny] or bins=nx+bins2=ny, min_entries_2d=N masking, norm='log', colorbar+clabel. Dispatch in DFDraw.profile() at colon_count==2 (CP1-5: after _apply_selection/_apply_sampling, before _parse_expr). z/y/x accept column names or df.eval() expressions. Backward compat: 'y:x' (colon_count==1) unchanged — Phase 13.39.DF",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_1_quadmesh_rendered",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_2_per_cell_mean_correctness",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_3_min_entries_masks_low_count_cells",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_4_dfeval_expression_for_z",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_5_bins_list_vs_bins2_shape_invariance",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_6_colorbar_labeled_single_key",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_7_selection_applied_before_binning",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_8_backward_compat_1d_profile",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestProfile2D::test_P2D_10_group_by_raises_value_error",
        ],
    },
    {
        "id": "PROFILE.time_axis",
        "name": "profile() time_format= pre-conversion: x_data converted to matplotlib date numbers via mdates.date2num() before binning. CP1-4 auto-detect: datetime64 column dtype detected BEFORE astype(float) (else int64-nanosecond cast becomes ~1.7e15 → pd.to_datetime crashes 'year out of range'). DateFormatter / AutoDateFormatter applied post-render — Phase 13.39.DF",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_39_df_profile2d_timeaxis.py::TestTimeAxis::test_TA_1_profile_time_format_pct_HM",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestTimeAxis::test_TA_2_profile_time_format_auto",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestTimeAxis::test_TA_3_default_no_time_format_backward_compat",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestTimeAxis::test_TA_6_profile2d_x_axis_date_formatter",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestTimeAxis::test_TA_7_datetime64_column_no_crash",
        ],
    },
    {
        "id": "HIST.time_axis",
        "name": "hist() time_format= pre-conversion: x_data → matplotlib date numbers BEFORE ax.hist(). Post-hoc rewrite would be no-op for Patches (lesson from Phase 13.39 v1.0 P1). CP1-1 regression-lock: §9.TA.5 uses realistic timestamps (~1.7e9), as epoch-0 made both pre-conv (0.0) and raw (0) paths pass — Phase 13.39.DF",
        "category": "HIST",
        "tests": [
            "test_phase_13_39_df_profile2d_timeaxis.py::TestTimeAxis::test_TA_5_hist_time_format_realistic_timestamps",
        ],
    },
    {
        "id": "SCATTER.time_axis",
        "name": "scatter() time_format= pre-conversion: x_data → matplotlib date numbers BEFORE ax.scatter/ax.errorbar — Phase 13.39.DF",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_39_df_profile2d_timeaxis.py::TestTimeAxis::test_TA_4_scatter_time_format",
        ],
    },
    {
        "id": "SCATTER.scatter3d",
        "name": "draw('z:y:x', type='scatter3d') → 3D point cloud via mpl_toolkits.mplot3d. Reuses Phase 13.38 _process_color() + _process_size() unchanged. color=/size= accept column names or df.eval() expressions. elev=/azim= for ax.view_init(). Stats dict locks mean_x AND mean_y AND mean_z to 1e-9 (CP1-3). Scope boundaries: group_by + scatter3d raises (CP2-1); same=True onto non-3D axes raises (CP2-2). 'y:x' (colon!=2) with type='scatter3d' raises with actionable message — Phase 13.39.DF",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_1_basic_render",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_2_color_expression",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_3_size_column",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_4_selection_reduces_count",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_5_two_variable_expr_raises",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_6_stats_dict_locks_all_three_means",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_7_group_by_raises_value_error",
            "test_phase_13_39_df_profile2d_timeaxis.py::TestScatter3D::test_SC3D_8_same_true_non_3d_axes_raises",
        ],
    },
    # ── Phase 13.40.DF: Cumulative Histogram ──
    {
        "id": "HIST.cumulative",
        "name": "hist() cumulative=True/-1/False — ROOT TH1::Draw('cumulative') equivalent. Three values: True (ascending CDF/ECDF), False (default, byte-identical backward compat), -1 (descending/survival, ROOT convention). matplotlib native cumulative= forwarded explicitly at 4 internal call sites (Phase 13.39 §2.2 lesson applied recursively: DFDraw.hist → draw_hist → _draw_hist_grouped → ax.hist; ALSO through _dispatch_faceted_render for facet_by composition). Composes with: norm='probability' (→ ECDF 0-1), group_by overlaid (per-group ECDFs), group_by stacked (CP2-1 regression lock for 3rd call site), facet_by (per-facet cumulative), histtype='step' (HEP-standard step ECDF). Correctness guard (M5): hist_errors+cumulative → NotImplementedError (Poisson per-bin errors are independent; cumulative counts are correlated). Vector dispatch [x,y] propagates cumulative correctly (Phase 13.16.DF FIX1 bug class lock) — Phase 13.40.DF",
        "category": "HIST",
        "tests": [
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_1_monotone_and_total_N_lock",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_2_ECDF_last_value_is_one",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_3_survival_starts_at_one",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_4_cumulative_false_backward_compat",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_5_group_by_per_group_ecdf",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_6_hist_errors_plus_cumulative_raises",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_7_vector_dispatch_propagates_cumulative",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_8_facet_by_per_facet_ecdf",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_9_histtype_step_plus_cumulative_polygon_safe",
            "test_phase_13_40_df_cumulative_hist.py::TestCumulativeHist::test_CH_10_group_by_stacked_cumulative_regression_lock",
        ],
    },
    # ── Phase 13.41.DF: N-D Faceting via facet_by=List[str] ──
    {
        "id": "FACET.list_grid",
        "name": "facet_by accepts Union[str, List[str]] for 1D/2D/3D faceting. Convention LOCKED matching numpy/pandas (n_rows, n_cols, ...) shape: facet_by[0]=ROW (vertical within figure), facet_by[1]=COLUMN (horizontal within figure), facet_by[2]=FIGID (separate figures, one per value). facet_by[3+] raises NotImplementedError. 3D returns (List[Figure], List[axes_2d], List[stats_dict]) — DEVIATES from standard (fig, ax, stats) contract; documented prominently in inline help. New params: share_x/share_y ∈ {'all','row','col','none'} (within-figure axis sharing), share_across_figures: bool (3D global range lock). Per-plot-kind lock for share_across_figures (CP1-2): scatter locks x AND y; hist/profile locks x only (y auto-scales per figure to handle sparse-figID variance). New helpers: _normalize_facet_args, _to_mpl_share (symmetric {'all':True,'row':'row','col':'col','none':False} — v1.2 CP0-1 fix for Hard Constraint #3), _validate_share_axis_value, _resolve_facet_values (discrete or pd.cut/qcut Interval), _filter_facet_value (CP1-3 discrete vs binned), _compute_global_ranges. dfdraw is FIRST major plotting library with unified API where Nth faceting dimension generates separate figures (seaborn/ggplot2/plotly/altair all require manual loops). _validate_facet_by_binning guard for list input (v1.3 P1-A). Per-plot-kind dispatch: hist uses range= (matplotlib convention); profile uses range= which DFDraw.profile remaps to draw_profile's x_range= internally; scatter uses ax.set_xlim/set_ylim post-draw (no native range params); hist also locks ax.set_xlim post-draw (range= only locks bins, not axis xlim). Empty cell handling: '(no data)' diagnostic + stats={'n':0,'empty':True} — Phase 13.41.DF",
        "category": "FACET",
        "tests": [
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_1_string_equals_list_of_one",
            # PHASE_13_76_DF (v1.1): float16 crash (Bug A) + 2D cell-integrity (Bug B)
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_B1_dispatch_cell_counts_match_oracle_bins",
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_B2_dispatch_cell_counts_match_oracle_quantiles",
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_A1_float16_public_dispatch_bins",
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_A2_float16_public_dispatch_quantiles",
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_S1_float16_upcast_preserves_binning",
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_S2_qcut_duplicates_drop_preserved",
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_S3_discrete_facet_unaffected",
            "test_phase_13_76_facet2d_bugfix.py::test_FBY16_S4_correlated_fixture_is_nonvacuous",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_2_2d_grid_rows_by_cols",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_3_2d_bins_per_dim",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_4_2d_quantiles_per_dim",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_5_mixed_bins_None_and_int",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_6_convention_lock_2d_row_col",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_7_length_mismatch_raises",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_8_group_by_inside_cells",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_9_cumulative_per_cell",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_10_four_dimensions_raises",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_11_convention_lock_3d_list_of_figures",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_12_share_x_row_regression_lock",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_13_share_across_figures_3d_scatter",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_14_share_none_data_divergence",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_15_empty_cell_no_crash",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_16_3d_share_across_hist_dispatch",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_17_3d_share_across_profile_dispatch",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_18_share_across_figures_false_independence",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_19_share_x_col_symmetry",
            # Phase 13.41.DF FIX1 (3 additional regression locks)
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_20_share_y_row_symmetry",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_21_share_x_invalid_raises",
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_22_auto_title_suptitle_lock",
            # Phase 13.41.DF FIX2 (1 additional regression lock)
            "test_phase_13_41_df_2d_faceting.py::TestFacetByListGrid::test_FBY_23_3d_auto_title_combined_suptitle",
        ],
    },

    # ── Phase 13.42.DF: Inline fits ──

    {
        "id": "FIT.inline",
        "name": "Inline fits (fit= parameter on hist/profile/scatter/draw)",
        "category": "FIT",
        "tests": [
            # Numerical correctness (TestFitsNumericalCorrectness — includes f23)
            "test_phase_13_42_df_inline_fits.py::TestFitsNumericalCorrectness::test_f1_gauss_recovers_center_sigma",
            "test_phase_13_42_df_inline_fits.py::TestFitsNumericalCorrectness::test_f2_pol2_recovers_coefficients",
            "test_phase_13_42_df_inline_fits.py::TestFitsNumericalCorrectness::test_f3_user_callable_with_initial",
            "test_phase_13_42_df_inline_fits.py::TestFitsNumericalCorrectness::test_f4_pol1_alias_equals_linear",
            "test_phase_13_42_df_inline_fits.py::TestFitsNumericalCorrectness::test_f5_gauss_registry_heuristic_converges",
            "test_phase_13_42_df_inline_fits.py::TestFitsNumericalCorrectness::test_f23_user_guess_callable",
            # Spec normalization (actual implemented names per source)
            "test_phase_13_42_df_inline_fits.py::TestFitsSpecNormalization::test_f6_str_shorthand_equiv_to_dict",
            "test_phase_13_42_df_inline_fits.py::TestFitsSpecNormalization::test_f7_callable_shorthand_equiv_to_dict",
            "test_phase_13_42_df_inline_fits.py::TestFitsSpecNormalization::test_f8_length1_list_broadcasts",
            "test_phase_13_42_df_inline_fits.py::TestFitsSpecNormalization::test_f9_length_match_pair_per_channel",
            "test_phase_13_42_df_inline_fits.py::TestFitsSpecNormalization::test_f10_length_mismatch_raises",
            # Composition (vector / group_by / facet_by)
            "test_phase_13_42_df_inline_fits.py::TestFitsComposition::test_f11_vector_expr_scalar_fit_broadcast",
            "test_phase_13_42_df_inline_fits.py::TestFitsComposition::test_f12_vector_expr_vector_fit_pair",
            "test_phase_13_42_df_inline_fits.py::TestFitsComposition::test_f13_compound_on_single_curve",
            "test_phase_13_42_df_inline_fits.py::TestFitsComposition::test_f14_group_by_list_of_lists_per_group",
            "test_phase_13_42_df_inline_fits.py::TestFitsComposition::test_f15_facet_by_2d_tuple_keys",
            # Dict-key parsing
            "test_phase_13_42_df_inline_fits.py::TestFitsDictKeyParsing::test_f16_range_restricts_fit_domain",
            "test_phase_13_42_df_inline_fits.py::TestFitsDictKeyParsing::test_f17_bounds_constrain_params",
            "test_phase_13_42_df_inline_fits.py::TestFitsDictKeyParsing::test_f18_unknown_dict_key_raises",
            # Display rendering
            "test_phase_13_42_df_inline_fits.py::TestFitsDisplayRendering::test_f19_show_params_false_hides_one_block",
            "test_phase_13_42_df_inline_fits.py::TestFitsDisplayRendering::test_f20_multi_fit_distinct_linestyles",
            # Failure handling (only f21, f22; f23 lives in NumericalCorrectness)
            "test_phase_13_42_df_inline_fits.py::TestFitsFailureHandling::test_f21_default_failure_does_not_raise",
            "test_phase_13_42_df_inline_fits.py::TestFitsFailureHandling::test_f22_raise_on_failure_true_raises",
            # Panel closures
            "test_phase_13_42_df_inline_fits.py::TestFitsPanelClosures::test_f24_register_fit_public_export",
            "test_phase_13_42_df_inline_fits.py::TestFitsPanelClosures::test_f25_groupby_facet_fit_deep_composition",
            "test_phase_13_42_df_inline_fits.py::TestFitsPanelClosures::test_f26_normalize_plus_fit_silent_consume",
            # Phase 13.42.DF P1-B regression (Sonnet54 finding, CRR §2 D7)
            "test_phase_13_42_df_inline_fits.py::TestFitsP1BProfileGroupedRegression::test_f27_profile_group_by_fit_returns_dict_keyed_by_group",
            # Phase 13.42.DF FIX1 production-gate regressions (B1-B7, D5/D8/D9)
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f28_grouped_fit_quantile_binning",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f28b_skipped_empty_does_not_crash",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f29_hist_fit_redchi_physically_correct",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f30_set_style_fit_textbox_fontsize_facet",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f31_vector_fit_pairing",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f32_stacked_hist_per_group_fits",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f33_fit_textbox_kwargs_fontsize_override",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX1Regressions::test_f33_fit_textbox_kwargs_precedence_over_style",
            # Phase 13.42.DF FIX2 regressions (close items deferred at FIX1 close)
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX2Regressions::test_f59_suptitle_top_for_title_helper",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX2Regressions::test_f60_facet_fit_no_crash",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX2Regressions::test_f61_weighted_hist_fit_userwarning",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX2Regressions::test_f61_unweighted_hist_fit_no_warning",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX2Regressions::test_f62_stacked_selection_vector_fit_raises",
            "test_phase_13_42_df_inline_fits.py::TestPhase1342FIX2Regressions::test_f63_fit_textbox_kwargs_signature_and_forwarded_names",
        ],
    },
    # ========================================================================
    # Phase 13.43.DF — Summary Fit (standalone figures for fit results)
    # ========================================================================
    {
        "id": "FIT.summary",
        "name": "Summary fit — standalone table + params figure",
        "category": "FIT",
        "tests": [
            # Basic scenarios A/B/C/D
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f34_summary_fit_table",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f35_summary_fit_figure",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f36_summary_fit_both",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f37_summary_fit_omitted_is_scenario_a",
            # Row count + composition
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f38_table_row_count",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f38a_selection_vector_composition",
            # Params figure layout
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f39_params_figure_auto_layout",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f40_overlay_mode",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f41_annotate_mode",
            # Scenario E edge cases
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f42_no_group_no_facet_figure_is_scenario_e",
            # Precision
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f43_precision_in_table_cells",
            # Faceted composition
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f44_2d_facet_composition",
            # Composition with other modes
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f45_normalize_plus_summary_fit_is_scenario_e",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f46_quantile_band_profile_is_scenario_e",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f47_cumulative_hist",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f47b_stacked_grouped_fit",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f48_summary_fit_without_fit",
            # Title
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f49_auto_title_content",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f50_title_overflow_truncate",
            # Data format
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f51_default_data_format_is_list_dict",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f52_pandas_via_style_key",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f53_per_call_data_format",
            # same=True Replace mode
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f54_same_true_replace_mode",
            # Placement invariants
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f55_placement_invariants",
            # Faceted aggregation §4.2.0
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f56_faceted_aggregation_shape3",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f56b_faceted_no_group_by",
            "test_phase_13_43.py::TestPhase1343SummaryFit::test_f56c_draw_scalar_forwards_fit_and_summary_fit",
        ],
    },
    {
        "id": "FIT.root_aliases",
        "name": "ROOT-convention aliases (fit='gaus', type='histo')",
        "category": "FIT",
        "tests": [
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f64_gaus_root_alias",
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f65_histo_type_alias",
        ],
    },
    {
        # Phase 13.50.DF — Display-name map (render-only): canonical names in
        # plots/fits.py (slope, intercept, amplitude, center, sigma, decay) are
        # unchanged; renderer consults _DISPLAY_NAMES in plots/_fit_render.py
        # to produce short (p0/p1/A) or Greek-mathtext ($\mu$/$\sigma$/$\tau$)
        # display strings. Layer: visual_primitive (F1-F3 added in step 1;
        # full set F1-F6 will land by step 3 once fit_textbox_kwargs is
        # extended with the rename_params override sub-key).
        "id": "FIT.display_names",
        "name": "Display-name map for fit parameters (render-only short/Greek names)",
        "category": "FIT",
        "tests": [
            "test_phase_13_50_df_fit_visual.py::TestPhase1350FitDisplayNames::test_F1_linear_short_names",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350FitDisplayNames::test_F2_gauss_mu_mathtext",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350FitDisplayNames::test_F3_exponential_tau_mathtext",
        ],
    },
    {
        # Phase 13.50.DF step 2 — Precision keys replace single fit.text_format
        # ([BREACH] under Coder QRC R14; architect approval in v2.5 §3.3).
        # New style keys: fit.value_format='.2g', fit.error_format='.1g',
        # fit.precision_mode=None|'physics'|'uniform'. _format_value_error_pair
        # helper in plots/_fit_render.py performs the physics-mode alignment.
        # Layer: visual_primitive. F16 (per-call override via
        # fit_textbox_kwargs={'value_format': ...}) will be added in step 3
        # and will live on FIT.textbox_kwargs_extensions per panel decision.
        "id": "FIT.precision_modes",
        "name": "Separate value/error precision keys + physics alignment mode",
        "category": "FIT",
        "tests": [
            "test_phase_13_50_df_fit_visual.py::TestPhase1350FitPrecision::test_F4_default_precision",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350FitPrecision::test_F5_precision_mode_physics",
        ],
    },
    {
        # Phase 13.50.DF step 3 — fit_textbox_kwargs gets four new sub-keys:
        # rename_params (dict per-call override of _DISPLAY_NAMES),
        # value_format / error_format (per-call format-spec overrides of the
        # style defaults), precision_mode (per-call physics/uniform/None).
        # _allowed_sub_keys in plots/_fit_render.py extended; per-call values
        # take precedence over style defaults (same precedence as the existing
        # 'fontsize' sub-key from Phase 13.42 FIX1). Layer: visual_primitive.
        # F16 (value_format override) lives here per panel P2-6 decision in v2.4
        # review — per-call override tests belong with the kwarg surface they
        # test, not with the underlying style key.
        "id": "FIT.textbox_kwargs_extensions",
        "name": "fit_textbox_kwargs extensions: rename_params / value_format / error_format / precision_mode",
        "category": "FIT",
        "tests": [
            "test_phase_13_50_df_fit_visual.py::TestPhase1350FitTextboxKwargsExtensions::test_F6_rename_params_overrides_display_map",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350FitTextboxKwargsExtensions::test_F16_value_format_per_call_override",
        ],
    },
    {
        # Phase 13.50.DF step 4 — legend= polymorphic kwarg + show_legend= bool
        # parallel kwarg. Both Pattern A (popped at top-level dispatcher entry
        # in plots/_legend.py:_normalize_legend_spec, never in
        # _*_FORWARDED_NAMES). The applier (_apply_legend_mode) is hooked at
        # the main return of hist/scatter/profile in drawer.py.
        #
        # show_legend= is technically NEW at the public dispatcher level
        # (R16 verified: previously only on add_reference_overlay helper);
        # the v2.5 proposal's "back-compat parallel" framing meant
        # "alongside legend=", not "preserves existing surface".
        #
        # Mixed-layer feature row per v2.4 P2-NEW-1 panel decision:
        # F7/F8/F9/F10 are visual_primitive (renderer-free fig.legends /
        # ax.get_legend() inspection); F18 + normalizer idempotency are
        # invariance (no fig needed for the normalizer; F18 compares two
        # legend_topology 4-tuples).
        "id": "LEGEND.modes",
        "name": "legend= polymorphic kwarg (bool|str|dict) + show_legend= bool parallel + four modes (all|none|shared|first)",
        "category": "LEGEND",
        "tests": [
            "test_phase_13_50_df_fit_visual.py::TestPhase1350LegendModes::test_F7_shared_one_fig_zero_per_axes",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350LegendModes::test_F8_first_only_axes_0_kept",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350LegendModes::test_F9_false_no_legends",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350LegendModes::test_F10_dict_forwards_loc_and_ncol",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350LegendModes::test_F18_show_legend_legend_behavioral_equivalence",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350LegendNormalizerInvariance::test_normalize_legend_spec_idempotent",
        ],
    },
    {
        # Phase 13.50.DF step 5 — summary_fit.placement axis: where the
        # summary_fit content is rendered.
        #   'figure'    → separate matplotlib Figure (default; Phase 13.43
        #                 behavior preserved exactly)
        #   'subfigure' → SubFigure inside the main fig
        #   'pad'       → extra GridSpec row inside the main fig (single axes)
        #
        # GridSpec is immutable post-creation (v2.3 panel P1-A), so the
        # dispatcher MUST pre-plan the slot before plt.subplots(). The
        # pre-planning intercept is at the top of _dispatch_faceted_render;
        # the slot SubplotSpec is stashed on fig._dfdraw_summary_fit_slot
        # for _maybe_attach_summary_fit to consume.
        #
        # Mixed-layer feature row: F11/F12/F13 are visual_primitive
        # (renderer-free placement_topology inspection); F17 is invariance
        # (keyed-dict comparison across all 3 placements per v2.4 P2-NEW-1
        # — count-tuple insufficient because 'pad' and 'subfigure' both
        # produce one host axes; keyed dict catches the mode-swap bug).
        #
        # Non-faceted callers: placement='pad'/'subfigure' currently
        # requires a faceted dispatch path (group_by or facet_by). Calls
        # without faceting raise ValueError with a clear fix message at
        # _maybe_attach_summary_fit time. Broader N-D faceting + non-
        # faceted support is deferred to Phase 13.50 FIX1 if requested.
        "id": "SUMMARY_FIT.placement",
        "name": "summary_fit.placement axis: figure (default) / subfigure / pad with GridSpec pre-planning",
        "category": "SUMMARY_FIT",
        "tests": [
            "test_phase_13_50_df_fit_visual.py::TestPhase1350SummaryFitPlacement::test_F11_placement_figure_default_unchanged",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350SummaryFitPlacement::test_F12_placement_subfigure_per_panel_inset_table",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350SummaryFitPlacement::test_F13_placement_pad_uses_extra_row_axes",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350SummaryFitPlacement::test_F17_placement_variants_produce_equivalent_tables",
        ],
    },
    {
        # Phase 13.50.DF step 6 — summary_fit.orientation axis: table layout
        # direction. Default 'row' (one row per fit, columns = id keys + params)
        # preserves the Phase 13.43 table shape; 'column' transposes (one row
        # per id key + param, columns = fits). Honored by BOTH the in-slot
        # renderer (_render_table_in_axes — placements 'pad' and 'subfigure')
        # AND the Phase 13.43 'figure' placement renderer (_render_table_figure).
        # Phase 13.50.DF step 7b spec-conformance: token rename
        # ('horizontal'/'vertical' → 'row'/'column') per v2.5 §3.4(b) canonical
        # naming. Step 7b R1: orientation extended to the 'figure' placement
        # path; v2.5 §3.4(b) put no placement restriction on orientation, the
        # original step-6 limitation to slot-renderer was an undisclosed partial.
        # Layer: visual_primitive — F14/F15 inspect the matplotlib Table
        # object's cell shape via table.get_celld(), no rasterization needed.
        "id": "SUMMARY_FIT.orientation",
        "name": "summary_fit.orientation axis: row (default) / column (transpose) — honored by all placements (figure, pad, subfigure)",
        "category": "SUMMARY_FIT",
        "tests": [
            "test_phase_13_50_df_fit_visual.py::TestPhase1350SummaryFitOrientation::test_F14_orientation_row_default_unchanged",
            "test_phase_13_50_df_fit_visual.py::TestPhase1350SummaryFitOrientation::test_F15_orientation_column_transposes_shape",
        ],
    },
    {
        "id": "API.kwarg_typo_guard",
        "name": "Kwarg-typo guard (difflib did-you-mean at draw() entry)",
        "category": "API",
        "tests": [
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f66_kwarg_typo_guard",
        ],
    },
    {
        "id": "RANGE.scatter",
        "name": "range= on scatter via shared 2D resolver",
        "category": "RANGE",
        "tests": [
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f67_scatter_range_minmax_nonfaceted",
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f68_scatter_range_minmax_faceted",
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f69a_scatter_range_strategy_parity",
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f69b_profile_hist_range_minmax_no_unpack_error",
        ],
    },
    {
        "id": "RANGE.scatter_filter",
        "name": "range= on scatter removes out-of-range points (FIX1 semantic)",
        "category": "RANGE",
        "tests": [
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f71_scatter_range_removes_out_of_range_points",
        ],
    },
    {
        "id": "TITLE.get_suptitle",
        "name": "_get_suptitle public-API helper (mpl >= 3.8 + fallback)",
        "category": "TITLE",
        "tests": [
            "test_phase_13_46_df_audit_fixes.py::TestPhase1346AuditFixes::test_f70_get_suptitle_live_path",
        ],
    },
    # ── Phase 13.48.DF — Tier-1 automated visual checks (visual_primitive) ──
    {
        "id": "VISUAL.data_bounds",
        "name": "plotted points lie within axes limits (C-9 regression lock)",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v1_scatter_points_in_bounds",
        ],
    },
    {
        "id": "VISUAL.cell_population",
        "name": "every visible facet cell drew data; ragged-grid padding excluded",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v2_every_visible_cell_nonempty",
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v2_padding_safe_on_ragged_grid",
        ],
    },
    {
        "id": "VISUAL.artist_count",
        "name": "per-cell data-series / legend count matches per-cell filtered groups",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v3_artist_count_matches_groups",
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v7_legend_entries_match_groups",
        ],
    },
    {
        "id": "VISUAL.color_distinct",
        "name": "per-group colors distinct — color-cycle not reset (AD-37 class)",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v4_per_group_colors_distinct",
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v8_color_cycle_distinct",
        ],
    },
    {
        "id": "VISUAL.facet_grid",
        "name": "facet grid shape + shared-axis consistency (figure-derived)",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v5_facet_grid_shape",
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v6_shared_axis_consistency",
        ],
    },
    {
        "id": "VISUAL.title",
        "name": "suptitle populated, not duplicated per-cell (C-3); content (I-4)",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v9_auto_title_not_duplicated",
            "test_phase_13_48_df_visual_testing.py::TestPhase1348VisualPrimitive::test_v10_title_content",
        ],
    },
    # ── Phase 13.51.DF — Audit fix feature registrations ──
    # The 23 tests in tests/test_phase_13_51_post_audit.py landed in-tree at
    # `b1db4740` (v1.5) + `2235caef` (FIX1). They cover post-audit fixes:
    # R-2 explicit forwarding at all 4 draw() dispatch branches, central=
    # median routing, datetime64 guard at compute_autorange entry, and
    # hist2d time_format= symmetry. This block registers them as feature
    # claims so CAPABILITY_MATRIX gates 4 (Verified ≥64) and 7
    # (VISUAL.* ≥9) close ahead of distribution to the 5 audiences.
    # No new tests — registration-only pass.
    {
        "id": "DRAW.R2_forwarding",
        "name": "draw() scalar dispatch forwards Phase 13.27–13.41 named params (selection_vector, weights_vector, share_*, facet_by, etc.) to all 4 typed methods — A≡B with direct calls",
        "category": "DRAW",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T3_draw_type_profile_selection_vector_matches_direct",
            "test_phase_13_51_post_audit.py::test_T5_draw_type_hist_selection_vector_matches_direct",
        ],
    },
    {
        "id": "PROFILE.central_median_1d",
        "name": "profile() central='median' renders the median line on the 1D non-grouped path (Phase 13.51 V-3 fix at profile.py:879; bin_means → _central_values)",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T9b_profile_1d_central_median_line_differs_from_mean",
        ],
    },
    {
        "id": "PROFILE2D.central_median_mesh",
        "name": "profile2d() central='median' produces a mesh that differs from mean (Phase 13.51 R-2: conditional central= forward into draw_profile2d)",
        "category": "PROFILE2D",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T9a_profile2d_central_median_mesh_differs_from_mean",
        ],
    },
    {
        "id": "PROFILE.central_median_fit",
        "name": "profile() central='median', fit=… — fit center reflects median data, not mean (Phase 13.51 P1-B fix at profile.py:907 fit curve _central_values)",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T9c_profile_fit_central_median_fit_center_differs",
        ],
    },
    {
        "id": "AUTORANGE.datetime64_guard",
        "name": "compute_autorange() handles datetime64 input across robust_3mad / percentile_99 (and by symmetry all 5) strategies without crashing (Phase 13.51 V-2 guard at _autorange.py entry)",
        "category": "AUTORANGE",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T10b_compute_autorange_datetime64_robust_3mad",
            "test_phase_13_51_post_audit.py::test_T10c_compute_autorange_datetime64_percentile_99",
        ],
    },
    {
        "id": "VISUAL.facet_r2_profile",
        "name": "draw(type='profile', facet_by=) populates every panel — R-2 forwarding visual check",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T2_draw_type_profile_facet_by_sec_populated_panels",
        ],
    },
    {
        "id": "VISUAL.facet_r2_hist",
        "name": "draw(type='hist', facet_by=) populates every panel — R-2 forwarding visual check",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T4_draw_type_hist_facet_by_sec_populated_panels",
        ],
    },
    {
        "id": "VISUAL.facet_r2_scatter",
        "name": "draw(type='scatter', facet_by=) populates every panel — R-2 forwarding visual check",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T6_draw_type_scatter_facet_by_sec_populated_panels",
        ],
    },
    {
        "id": "VISUAL.facet_r2_hist2d",
        "name": "draw(type='hist2d', facet_by=) populates every panel — R-2 forwarding visual check (Phase 13.51 S-3 closure)",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T8_draw_type_hist2d_facet_by_sec_populated_panels",
        ],
    },
    {
        "id": "VISUAL.hist2d_datetime_labels",
        "name": "hist2d() time_format='auto' renders readable date tick labels on the appropriate axis (Phase 13.51 S-8 symmetry with hist/scatter/profile)",
        "category": "VISUAL",
        "tests": [
            "test_phase_13_51_post_audit.py::test_T14_hist2d_time_format_auto_date_tick_labels",
        ],
    },
    # ── Phase 13.52.DF — Declarative Overlay Capability ──
    {
        "id": "OVERLAY.engine_layers_form",
        "name": "overlay() engine with explicit layers=[...] (density base + overlays on one shared axes)",
        "category": "OVERLAY",
        "tests": [
            "test_phase_13_52_df_overlay.py::test_T1_overlay_hist2d_profile_layers_form",
            "test_phase_13_52_df_overlay.py::test_T1h_overlay_hexbin_profile_alternative_density_base",
            "test_phase_13_52_df_overlay.py::test_T2_overlay_quantiles_kwarg_on_profile_layer",
            "test_phase_13_52_df_overlay.py::test_T3_overlay_scatter_overlay_onto_hist2d",
        ],
    },
    {
        "id": "OVERLAY.engine_guards",
        "name": "engine ValueError guards (empty, non-method type, non-allowed type, >1 density, non-density base, 3D) raise BEFORE any draw",
        "category": "OVERLAY",
        "tests": [
            "test_phase_13_52_df_overlay.py::test_T_D1_overlay_two_density_layers_raises",
            "test_phase_13_52_df_overlay.py::test_T_D2_overlay_3d_scatter3d_layer_raises",
            "test_phase_13_52_df_overlay.py::test_T_D3_overlay_empty_layers_raises",
            "test_phase_13_52_df_overlay.py::test_T_D4_overlay_non_method_type_token_raises",
            "test_phase_13_52_df_overlay.py::test_T_D5_overlay_disallowed_type_outside_whitelist_raises",
            "test_phase_13_52_df_overlay.py::test_T_S5b_string_non_density_base_raises",
            "test_phase_13_52_df_overlay.py::test_T_S4_string_routing_unroutable_kwarg_raises",
        ],
    },
    {
        "id": "OVERLAY.string_sugar_desugar",
        "name": "draw(type='A+B') string sugar desugars to overlay engine with §1.4 routing policy (named-param splice complete per v1.5.1 P1-B)",
        "category": "OVERLAY",
        "tests": [
            "test_phase_13_52_df_overlay.py::test_T_S1_string_sugar_equals_layers_form",
            "test_phase_13_52_df_overlay.py::test_T_S2_string_routing_bins_to_base_fit_to_profile_negative_control",
            "test_phase_13_52_df_overlay.py::test_T_S2b_string_routing_color_to_scatter_overlay",
            "test_phase_13_52_df_overlay.py::test_T_S3_string_routing_selection_replicates_to_all_layers",
            "test_phase_13_52_df_overlay.py::test_T_S3b_string_routing_selection_vector_replicates_to_accepting_layers",
        ],
    },
    {
        "id": "OVERLAY.faceting_rejected",
        "name": "faceting/share_* params rejected inside a layer (engine level)",
        "category": "OVERLAY",
        "tests": [
            "test_phase_13_52_df_overlay.py::test_T_F_overlay_facet_by_on_layer_raises",
        ],
    },
    {
        "id": "OVERLAY.faceted_column_overlay",
        "name": "draw(type='hist2d+profile', facet_by=<column>): one overlay per facet cell (PHASE_13_106 C1)",
        "category": "OVERLAY",
        "tests": [
            "test_phase_13_106_s0_red.py::test_C1_01_string_form_returns_one_cell_per_facet",
            "test_phase_13_106_s0_red.py::test_C1_02_each_cell_equals_unfaceted_overlay_on_its_rows",
            "test_phase_13_106_s0_red.py::test_C1_03_cell_counts_and_moments_match_raw_rows",
            "test_phase_13_106_s0_red.py::test_C1_04_selection_is_applied_inside_every_cell",
            "test_phase_13_106_s0_red.py::test_C1_05_one_colorbar_per_cell_like_faceted_hist2d",
            "test_phase_13_106_s0_red.py::test_C1_06_weighted_quantiles_refused_early_as_in_profile",
            "test_phase_13_106_s0_red.py::test_C1_07_unfaceted_overlay_unchanged",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_01_cells_have_independent_axes_equal_to_unfaceted_overlay",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_02_entry_counts_follow_the_selected_rows",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_03_sampling_happens_once_before_the_split",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_04_binned_facet_reuses_existing_facet_groups",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_05_auto_title_names_the_quantiles",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_06_unsupported_forms_refused_before_any_figure[two-columns]",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_06_unsupported_forms_refused_before_any_figure[channel-facet]",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_06_unsupported_forms_refused_before_any_figure[share_x]",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_07_explicit_layers_form_with_facet_refused",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_08_expression_vector_refused",
            "test_phase_13_106_s2_faceted_overlay.py::test_S2_09_weighted_quantiles_refused_before_any_figure",
            "test_phase_13_52_df_overlay.py::test_T_S5c_string_facet_by_column_routes_to_faceted_overlay",
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_01_counts_are_the_finite_selected_rows',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_02_density_counts_equal_numpy_histogram2d',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_03_profile_quantiles_per_bin_equal_numpy',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_04_drawn_mean_and_quantile_lines_equal_numpy',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_05_fixture_exercises_edge_and_empty_bins',
        ],
    },
    {
        "id": "OVERLAY.faceted_overlay_accepted_surface",
        "name": "faceted overlay accepts only type='hist2d+profile' and a closed keyword list; everything else refused before any Figure; unfaceted overlays unchanged (PHASE_13_106 v0.2)",
        "category": "OVERLAY",
        "tests": [
            'test_phase_13_106_s7_c1_bounds.py::test_S7_01_other_type_pairs_refused_with_facet[hexbin+profile]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_01_other_type_pairs_refused_with_facet[hist2d+scatter]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_01_other_type_pairs_refused_with_facet[profile2d+profile]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_01_other_type_pairs_refused_with_facet[hexbin+scatter]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_02_other_type_pairs_unfaceted_unchanged[hexbin+profile]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_02_other_type_pairs_unfaceted_unchanged[hist2d+scatter]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_02_other_type_pairs_unfaceted_unchanged[profile2d+profile]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_02_other_type_pairs_unfaceted_unchanged[hexbin+scatter]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_03_weights_without_quantiles_refused',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[selection_vector]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[weights_vector]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[selection_labels]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[weights_labels]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[selection_categorical]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[weights_categorical]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[vector_compose]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[group_by]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[same]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[normalize]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[normalize_layout]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[delta_facet]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[fit]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[fit_textbox_kwargs]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[summary_fit]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[range]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[nan_policy]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[norm]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[stats]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[color]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[min_entries]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04_keyword_refused_before_any_figure[xlabel]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04b_keyword_refused_by_existing_draw_guard[stat_list]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04b_keyword_refused_by_existing_draw_guard[group_by_scope]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_04b_keyword_refused_by_existing_draw_guard[facet_label_format]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_05_same_keyword_unfaceted_unchanged[weights-w]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_05_same_keyword_unfaceted_unchanged[range-value1]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_05_same_keyword_unfaceted_unchanged[nan_policy-warn]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_05_same_keyword_unfaceted_unchanged[stats-True]',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_06_bins_set_the_density_only_profile_keeps_default',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_07_density_style_keywords_reach_every_cell',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_08_colorbar_false_removes_every_cell_colorbar',
            'test_phase_13_106_s7_c1_bounds.py::test_S7_09_adf_public_path_same_cells_and_same_refusal',
            'test_phase_13_108_s1_overlay_quantile_mode.py::test_S1_01_discrete_draws_lines_for_symmetric_levels',
            'test_phase_13_108_s1_overlay_quantile_mode.py::test_S1_02_band_with_five_levels_refused_before_any_figure',
            'test_phase_13_108_s1_overlay_quantile_mode.py::test_S1_03_cells_equal_unfaceted_overlay_with_same_switch[discrete]',
            'test_phase_13_108_s1_overlay_quantile_mode.py::test_S1_03_cells_equal_unfaceted_overlay_with_same_switch[nested_band]',
            'test_phase_13_108_s1_overlay_quantile_mode.py::test_S1_04_unknown_value_refused_before_any_figure',
        ],
    },
    {
        "id": "OVERLAY.range_lock_zorder",
        "name": "post-draw range lock holds after plt.draw(); base-before-overlay z-order",
        "category": "OVERLAY",
        "tests": [
            "test_phase_13_52_df_overlay.py::test_T4_overlay_range_lock_after_plt_draw",
            "test_phase_13_52_df_overlay.py::test_T5_overlay_z_order_base_before_overlay",
        ],
    },
    {
        "id": "OVERLAY.summary_fit_profile_layer",
        "name": "summary_fit on profile overlay layer renders (Phase 13.51 + 13.52 interaction)",
        "category": "OVERLAY",
        "tests": [
            "test_phase_13_52_df_overlay.py::test_T_S6_overlay_summary_fit_on_profile_layer_renders",
        ],
    },
    # ── Phase 13.54.DF — Gallery-found bug fixes (BUG_dfdraw 20260609/20260610) ──
    # Surfaced by the ADF time_series_draw.py real-data visual gallery per
    # AD-TS-DRAW-001 (gallery as mandatory pre-tag validation). The two bugs
    # were not caught by the existing unit-test suite because the test
    # fixtures used synthetic data shapes (gaussian floats, small datetime64
    # ranges) instead of realistic float64 epoch-seconds.
    {
        "id": "SCATTER.auto_title",
        "name": "DFDraw.scatter() / draw(type='scatter') honors auto_title= without crashing PathCollection.set() — symmetry with hist/profile/scatter3d (BUG_dfdraw_20260609 close)",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_54_df_gallery_fixes.py::test_T1_scatter_direct_auto_title_sets_title",
            "test_phase_13_54_df_gallery_fixes.py::test_T2_draw_type_scatter_auto_title_routes_through_dispatch",
            "test_phase_13_54_df_gallery_fixes.py::test_T3_scatter_no_auto_title_regression_baseline",
        ],
    },
    {
        "id": "HIST2D.time_format_epoch",
        "name": "hist2d() time_format= handles float64 epoch-second timestamps (~1.776e9) without OverflowError; mirrors draw_hist() epoch-second branch (BUG_dfdraw_20260610 close)",
        "category": "HIST2D",
        "tests": [
            "test_phase_13_54_df_gallery_fixes.py::test_T4_hist2d_float_epoch_time_format_no_overflow",
            "test_phase_13_54_df_gallery_fixes.py::test_T5_hist2d_datetime64_time_format_phase_13_51_regression",
            "test_phase_13_54_df_gallery_fixes.py::test_T6_hist2d_non_time_float_no_time_format_else_else_branch",
        ],
    },
    # ── Phase 13.57.DF — kwarg grammar audit fix phase ──
    # AF-2'/K-3 guard machinery, D4/DR-5 aliases, AF-1/AF-3/FX-4 guards,
    # K-4 forwarding parity (E-3 fix), F-E promotion, E-2 y_central,
    # AF-4 live-registry message, K-5 zero-warning corpus gate.
    {
        "id": "DISPATCH.kwarg_validation",
        "name": "C-7 typo guard on all surfaces: close-match raises naming the proper parameter (K-2 Option A); inapplicable dfdraw-semantic kwargs raise cleanly on typed methods (crash paths) and warn on draw() named-param silent drops (FB-1); P-5 matplotlib vocabulary silent; live-introspected known set",
        "category": "DISPATCH",
        "tests": [
            "test_phase_13_57_df_fixes.py::TestTypedSurfaceTypoGuard::test_typed_close_match_names_proper_parameter",
            "test_phase_13_57_df_fixes.py::TestTypedSurfaceTypoGuard::test_typed_inapplicable_semantic_kwarg_raises_clean",
            "test_phase_13_57_df_fixes.py::TestTypedSurfaceTypoGuard::test_typed_negative_control_no_matplotlib_frames",
            "test_phase_13_57_df_fixes.py::TestTypedSurfaceTypoGuard::test_typed_unknown_kwarg_warns_not_silent",
            "test_phase_13_57_df_fixes.py::TestTypedSurfaceTypoGuard::test_typed_style_passthrough_stays_silent",
            "test_phase_13_57_df_fixes.py::TestDrawSurfaceSilentDropWarns::test_fb1_bins_on_scatter_warns",
            "test_phase_13_57_df_fixes.py::TestDrawSurfaceSilentDropWarns::test_draw_close_match_still_raises_with_proper_name",
            "test_phase_13_57_df_fixes.py::TestDrawSurfaceSilentDropWarns::test_draw_applicable_params_do_not_warn",
            "test_phase_13_57_df_fixes.py::TestAF4Message::test_unknown_type_message_includes_profile2d",
            "test_phase_13_57_df_fixes.py::TestK5ZeroWarningGate::test_corpus_form_calls_emit_zero_warnings",
        ],
    },
    {
        "id": "DISPATCH.kwarg_aliases",
        "name": "Kept-forever aliases (D4 quantiles_mode->quantile_mode both surfaces, scope-limited per FX-4; DR-5 fit p0->initial, guess untouched); equivalence-tested incl. old-key forms",
        "category": "DISPATCH",
        "tests": [
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_alias_equivalence_typed_surface",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_alias_equivalence_draw_surface",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_alias_no_longer_rejected_where_typo_guard_fired",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_fx4_alias_scope_per_method[profile-True]",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_fx4_alias_scope_per_method[hist-False]",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_fx4_alias_scope_per_method[hist2d-False]",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_fx4_alias_scope_per_method[hexbin-False]",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_fx4_alias_scope_per_method[scatter-False]",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_fx4_draw_surface_alias_clean_raise_on_inapplicable_type",
            "test_phase_13_57_df_fixes.py::TestQuantilesModeAlias::test_alias_conflict_raises",
            "test_phase_13_57_df_fixes.py::TestDR5P0Alias::test_p0_equivalent_to_initial",
            "test_phase_13_57_df_fixes.py::TestDR5P0Alias::test_p0_initial_conflict_raises",
            "test_phase_13_57_df_fixes.py::TestDR5P0Alias::test_guess_untouched",
            "test_phase_13_57_df_fixes.py::TestDR5P0Alias::test_old_key_equivalence_regression",
        ],
    },
    {
        "id": "DISPATCH.input_guards",
        "name": "Clean input guards: time_format/quantiles dict rejection (AF-1), non-numeric binning subjects (AF-3, profile + dispatch twins) — negative controls assert dfdraw raises, never the backend",
        "category": "DISPATCH",
        "tests": [
            "test_phase_13_57_df_fixes.py::TestAF1Guards::test_time_format_dict_clean_error",
            "test_phase_13_57_df_fixes.py::TestAF1Guards::test_time_format_dict_negative_control_not_strftime",
            "test_phase_13_57_df_fixes.py::TestAF1Guards::test_quantiles_dict_clean_error",
            "test_phase_13_57_df_fixes.py::TestAF1Guards::test_quantiles_string_elements_clean_error",
            "test_phase_13_57_df_fixes.py::TestAF1Guards::test_valid_forms_unaffected",
            "test_phase_13_57_df_fixes.py::TestAF3Guard::test_string_group_by_bins_clean_error",
            "test_phase_13_57_df_fixes.py::TestAF3Guard::test_negative_control_not_dtype_promotion_error",
            "test_phase_13_57_df_fixes.py::TestAF3Guard::test_string_discrete_grouping_still_works",
            "test_phase_13_57_df_fixes.py::TestAF3Guard::test_string_facet_by_bins_clean_error",
        ],
    },
    {
        "id": "DISPATCH.E3_parity",
        "name": "draw() entry-form parity with typed methods on the profile2d/scatter3d early-dispatch: named params (ax/selection/bins/save/...) forwarded (K-4, E-3/E3-D fix); F-E native 3-var profile promotion on draw()+draw_batch",
        "category": "DISPATCH",
        "tests": [
            "test_phase_13_57_df_fixes.py::TestE3Matrix::test_e3a_draw_direct_honors_ax",
            "test_phase_13_57_df_fixes.py::TestE3Matrix::test_e3b_typed_direct_honors_ax_regression_lock",
            "test_phase_13_57_df_fixes.py::TestE3Matrix::test_e3d_draw_faceted_no_orphan_blank_figure",
            "test_phase_13_57_df_fixes.py::TestE3Matrix::test_k4_named_params_reach_profile2d",
            "test_phase_13_57_df_fixes.py::TestE3Matrix::test_k4_selection_effect_assertion",
            "test_phase_13_57_df_fixes.py::TestE3Matrix::test_scatter3d_save_forwarded",
            "test_phase_13_57_df_fixes.py::TestFEPromotion::test_draw_profile_3var_promotes",
            "test_phase_13_57_df_fixes.py::TestFEPromotion::test_draw_batch_profile_3var_promotes",
            "test_phase_13_57_df_fixes.py::TestFEPromotion::test_profile_2var_unchanged",
        ],
    },
    {
        "id": "STATS.y_central",
        "name": "profile_data y_central column = rendered central values (E-2/D5 additive fix; y_mean unchanged forever; grouped path mirrors render, FX-1 documented)",
        "category": "STATS",
        "tests": [
            "test_phase_13_57_df_fixes.py::TestE2YCentral::test_y_central_present_and_is_median",
            "test_phase_13_57_df_fixes.py::TestE2YCentral::test_y_central_equals_mean_when_central_default",
            "test_phase_13_57_df_fixes.py::TestE2YCentral::test_grouped_export_has_y_central",
            "test_phase_13_57_df_fixes.py::TestE2YCentral::test_pre_existing_columns_unchanged",
        ],
    },

    # ── PHASE_13_86_DF — facet/vector correctness and bounded title repair ──

    {
        "id": "DISPATCH.facet_owner_contract",
        "name": "Explicit draw→typed→facet ownership contract: forwarded/consumed/refused parameters preserve semantics or fail loudly (Stage A)",
        "category": "DISPATCH",
        "tests": [
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A1_scatter_facet_preserves_real_errorbars[xerr-has_xerr]",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A1_scatter_facet_preserves_real_errorbars[yerr-has_yerr]",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A2_faceted_time_format_reaches_each_cell[hist-time_s-extra2]",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A2_faceted_time_format_reaches_each_cell[profile-y:time_s-extra1]",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A2_faceted_time_format_reaches_each_cell[scatter-y:time_s-extra0]",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A3_hist_facet_preserves_hist_errors",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A4_profile_group_facet_preserves_explicit_color",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A5_scatter_selection_vector_facet_is_exact_or_refuses",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A6_scatter_weights_vector_facet_refuses_until_semantics_exist",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A7_scatter_errorbar_plus_expression_color_is_exact_or_refuses",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A7s_single_panel_errorbar_plus_expression_color_is_exact_or_refuses",
            "test_phase_13_86_stage_a_red.py::TestStageAPropertyReds::test_A8_internal_suppress_color_cycle_never_warns_as_user_kwarg",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10a_draw_to_typed_plain_expression_green_guard[hist-x-required0]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10a_draw_to_typed_plain_expression_green_guard[hist2d-y:x-required3]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10a_draw_to_typed_plain_expression_green_guard[profile-y:x-required2]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10a_draw_to_typed_plain_expression_green_guard[scatter-y:x-required1]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10b_draw_profile_normalize_vector_special_delegation_preserves_request",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10d_draw_to_typed_disposition_is_complete_and_exclusive[hist2d]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10d_draw_to_typed_disposition_is_complete_and_exclusive[hist]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10d_draw_to_typed_disposition_is_complete_and_exclusive[profile2d]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10d_draw_to_typed_disposition_is_complete_and_exclusive[profile]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10d_draw_to_typed_disposition_is_complete_and_exclusive[scatter]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10e_draw_signature_has_no_unclassified_global_parameter",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10f_draw_to_typed_forwarded_names_reach_owner[hist-x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10f_draw_to_typed_forwarded_names_reach_owner[hist2d-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10f_draw_to_typed_forwarded_names_reach_owner[profile-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10f_draw_to_typed_forwarded_names_reach_owner[profile2d-z:y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10f_draw_to_typed_forwarded_names_reach_owner[scatter-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10g_draw_to_typed_refused_names_fail_loudly[hist2d-fit-gauss]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10g_draw_to_typed_refused_names_fail_loudly[profile2d-color-magenta]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10g_draw_to_typed_refused_names_fail_loudly[profile2d-marker-s]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A11_internal_vector_control_is_registered_with_typo_guard",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[hist-x-draw]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[hist-x-typed]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[hist2d-y:x-draw]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[hist2d-y:x-typed]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[profile-y:x-draw]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[profile-y:x-typed]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[scatter-y:x-draw]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A12_legacy_facet_true_does_not_leak_facet_layout_controls[scatter-y:x-typed]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9a_typed_to_facet_disposition_is_complete_and_exclusive[hist2d]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9a_typed_to_facet_disposition_is_complete_and_exclusive[hist]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9a_typed_to_facet_disposition_is_complete_and_exclusive[profile]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9a_typed_to_facet_disposition_is_complete_and_exclusive[scatter]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9b_typed_to_facet_forwarded_names_reach_dispatch[hist-x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9b_typed_to_facet_forwarded_names_reach_dispatch[hist2d-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9b_typed_to_facet_forwarded_names_reach_dispatch[profile-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9b_typed_to_facet_forwarded_names_reach_dispatch[scatter-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9c_consumed_names_do_not_leak_to_facet_dispatch[hist-x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9c_consumed_names_do_not_leak_to_facet_dispatch[hist2d-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9c_consumed_names_do_not_leak_to_facet_dispatch[profile-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9c_consumed_names_do_not_leak_to_facet_dispatch[scatter-y:x]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9d_scatter_refused_multi_branch_vector_semantics_are_loud[selection_vector]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9d_scatter_refused_multi_branch_vector_semantics_are_loud[weights_vector]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9e_profile_refused_same_plus_facet_is_loud",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9f2_hist_refused_normalize_plus_facet_is_loud",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9f_hist2d_refused_fit_is_loud",
        ],
    },

    {
        "id": "FACET.known_silent_gap",
        "name": "PLANNED gap: facet_by with ax=/same=True must fail loudly instead of being silently ignored; strict XFAIL inventory, not supported behavior",
        "category": "FACET",
        "tests": [
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9g_known_silent_gap_is_loud[hist-x-ax]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9g_known_silent_gap_is_loud[hist-x-same]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9g_known_silent_gap_is_loud[hist2d-y:x-ax]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9g_known_silent_gap_is_loud[hist2d-y:x-same]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9g_known_silent_gap_is_loud[profile-y:x-ax]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9g_known_silent_gap_is_loud[scatter-y:x-ax]",
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A9g_known_silent_gap_is_loud[scatter-y:x-same]",
        ],
    },

    {
        "id": "VECTOR.facet_routing",
        "name": "Profile expression-vector facet_by=\"vector\" routing preserves intact expression and draw()≡typed-owner semantics (Stage B-a)",
        "category": "VECTOR",
        "tests": [
            "test_phase_13_86_stage_a_red.py::TestStageAStructuralBoundaryInventory::test_A10c_draw_profile_facet_vector_preserves_intact_expression_for_typed_owner",
            "test_phase_13_86_stage_ba.py::test_Ba1_draw_profile_facet_vector_matches_typed_owner",
            "test_phase_13_86_stage_ba.py::test_Ba2_vector_facets_keep_expression_components_distinct",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R8_profile_expression_vector_facets_remain_supported",
        ],
    },

    {
        "id": "VECTOR.ordinary_facet_compose",
        "name": "Profile expression vectors compose inside ordinary facets with group/selection/weights channels; unsupported neighboring compositions refuse loudly (Stage B-b)",
        "category": "VECTOR",
        "tests": [
            "test_phase_13_86_stage_bb.py::test_BB1_typed_profile_vector_ordinary_facet_matches_independent_oracle",
            "test_phase_13_86_stage_bb.py::test_BB2_draw_group_vector_ordinary_facet_matches_oracle_and_typed_owner",
            "test_phase_13_86_stage_bb.py::test_BB3_realistic_group_quantiles_and_facet_bins_compose_inside_panels",
            "test_phase_13_86_stage_bb.py::test_BB4_expression_vector_selection_vector_composes_within_each_facet[inner-2]",
            "test_phase_13_86_stage_bb.py::test_BB4_expression_vector_selection_vector_composes_within_each_facet[outer-4]",
            "test_phase_13_86_stage_bb.py::test_BB5_expression_vector_weights_vector_composes_within_each_facet[inner-2]",
            "test_phase_13_86_stage_bb.py::test_BB5_expression_vector_weights_vector_composes_within_each_facet[outer-4]",
            "test_phase_13_86_stage_bb.py::test_BB6_neighbor_hist_expression_vector_facet_matches_numpy[draw]",
            "test_phase_13_86_stage_bb.py::test_BB6_neighbor_hist_expression_vector_facet_matches_numpy[typed]",
            "test_phase_13_86_stage_bb.py::test_BB6_neighbor_scatter_expression_vector_facet_refuse_loudly[draw]",
            "test_phase_13_86_stage_bb.py::test_BB6_neighbor_scatter_expression_vector_facet_refuse_loudly[typed]",
            "test_phase_13_86_stage_bb.py::test_BB7_profile_expression_vector_nd_facet_positive_contract[draw]",
            "test_phase_13_86_stage_bb.py::test_BB7_profile_expression_vector_nd_facet_positive_contract[typed]",
            "test_phase_13_86_stage_bb.py::test_BB8_public_same_true_neighbor_remains_invalid",
            "test_phase_13_86_stage_bb.py::test_BB9_expression_vector_channel_identity_is_stable_across_facets",
        ],
    },

    {
        "id": "VECTOR.expression_components",
        "name": "Computed y components and shared x expressions are materialized correctly in vector and ordinary profile facets through typed/draw doors (Stage B-c)",
        "category": "VECTOR",
        "tests": [
            "test_phase_13_86_stage_bc.py::test_BC1_computed_y_component_works_with_vector_facets[draw]",
            "test_phase_13_86_stage_bc.py::test_BC1_computed_y_component_works_with_vector_facets[typed]",
            "test_phase_13_86_stage_bc.py::test_BC2_computed_y_component_works_inside_ordinary_facets[draw]",
            "test_phase_13_86_stage_bc.py::test_BC2_computed_y_component_works_inside_ordinary_facets[typed]",
            "test_phase_13_86_stage_bc.py::test_BC3_computed_shared_x_expression_is_materialized[draw-facet]",
            "test_phase_13_86_stage_bc.py::test_BC3_computed_shared_x_expression_is_materialized[draw-vector]",
            "test_phase_13_86_stage_bc.py::test_BC3_computed_shared_x_expression_is_materialized[typed-facet]",
            "test_phase_13_86_stage_bc.py::test_BC3_computed_shared_x_expression_is_materialized[typed-vector]",
        ],
    },

    {
        "id": "TITLE.width_aware_selection",
        "name": "Automatic-title selection text is preserved semantically and fitted at render time to physical figure width; no fixed 72-character cutoff (Stage C-a)",
        "category": "TITLE",
        "tests": [
            "test_auto_title.py::TestAutoTitleParts::test_long_selection_preserved_until_render",
            "test_phase_13_86_stage_ca.py::test_CA1_wide_figure_keeps_full_selection_but_narrow_figure_elides",
            "test_phase_13_86_stage_ca.py::test_CA2_build_auto_title_preserves_selection_until_render_width_is_known",
            "test_phase_13_86_stage_ca.py::test_CA3_faceted_wide_figure_keeps_full_selection_in_figure_title",
        ],
    },

    # ── PHASE_13_88_DF — normalization correctness repairs ──

    {
        "id": "NORMALIZE.hist_shared_autorange",
        "name": "Histogram ratio normalization resolves one canonical pooled range before branch rendering; explicit ranges remain exact and edge compatibility stays guarded (PHASE_13_88 Bug A)",
        "category": "NORMALIZE",
        "tests": [
            "test_phase_13_88_bug_a_hist_autorange.py::test_A1_hist_selection_vector_uses_one_canonical_pooled_range[None]",
            "test_phase_13_88_bug_a_hist_autorange.py::test_A1_hist_selection_vector_uses_one_canonical_pooled_range[hybrid]",
            "test_phase_13_88_bug_a_hist_autorange.py::test_A1_hist_selection_vector_uses_one_canonical_pooled_range[robust_4mad]",
            "test_phase_13_88_bug_a_hist_autorange.py::test_A2_explicit_numeric_range_remains_exact_green_control",
            "test_phase_13_88_bug_a_hist_autorange.py::test_A3_weights_vector_same_rows_remains_green_control",
            "test_phase_13_88_bug_a_hist_autorange.py::test_A4_two_expression_vector_uses_union_domain",
        ],
    },
    {
        "id": "NORMALIZE.profile_expression_materialization",
        "name": "Normalized profiles materialize supported computed x/y positional expressions on the active plain/grouped/faceted curve frame before low-level rendering (PHASE_13_88 Bug B)",
        "category": "NORMALIZE",
        "tests": [
            "test_phase_13_88_bug_b_profile_expressions.py::test_B1_profile_normalize_materializes_computed_positional_expressions[plain-[y,2*y]:x]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_B1_profile_normalize_materializes_computed_positional_expressions[plain-[y,2*y]:2*x]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_B1_profile_normalize_materializes_computed_positional_expressions[grouped-[y,2*y]:x]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_B1_profile_normalize_materializes_computed_positional_expressions[grouped-[y,2*y]:2*x]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_B1_profile_normalize_materializes_computed_positional_expressions[faceted-[y,2*y]:x]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_B1_profile_normalize_materializes_computed_positional_expressions[faceted-[y,2*y]:2*x]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_B2_single_y_computed_x_supported_with_selection_vector",
        ],
    },
    {
        "id": "NORMALIZE.profile_shared_autorange",
        "name": "Plain, grouped and faceted normalized-profile owners share the canonical configured 1-D autorange instead of local raw min/max (PHASE_13_88 F7)",
        "category": "NORMALIZE",
        "tests": [
            "test_phase_13_88_bug_b_profile_expressions.py::test_F7_profile_normalize_uses_canonical_shared_autorange_not_raw_minmax[plain]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_F7_profile_normalize_uses_canonical_shared_autorange_not_raw_minmax[grouped]",
            "test_phase_13_88_bug_b_profile_expressions.py::test_F7_profile_normalize_uses_canonical_shared_autorange_not_raw_minmax[faceted]",
        ],
    },
    {
        "id": "NORMALIZE.hist_draw_parity",
        "name": "Public draw() preserves atomic two-expression histogram normalize semantics and computed branch expressions exactly as the typed hist() owner (PHASE_13_88 Bug C/follow-up)",
        "category": "NORMALIZE",
        "tests": [
            "test_phase_13_88_bug_c_draw_hist_normalize.py::test_C1_draw_hist_vector_normalize_matches_typed_owner",
            "test_phase_13_88_bug_c_draw_hist_normalize.py::test_C2_draw_hist_computed_vector_element_is_materialized",
        ],
    },

    # ── PHASE_13_89_DF — explicit-axis normalize ownership ──

    {
        "id": "NORMALIZE.profile_explicit_ax_embedding",
        "name": "Plain normalized profiles embed into caller-owned subplot Axes without changing numerical normalization or unrelated Figure ownership (PHASE_13_89)",
        "category": "NORMALIZE",
        "tests": [
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R1_R3_plain_overlay_diff_embeds_in_caller_slot_and_preserves_numbers[delta-typed]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R1_R3_plain_overlay_diff_embeds_in_caller_slot_and_preserves_numbers[delta-draw]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R1_R3_plain_overlay_diff_embeds_in_caller_slot_and_preserves_numbers[ratio-typed]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R1_R3_plain_overlay_diff_embeds_in_caller_slot_and_preserves_numbers[ratio-draw]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R2_draw_selection_vector_production_shape_embeds_and_preserves_numbers",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R4_diff_only_uses_exact_supplied_axis[delta]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R4_diff_only_uses_exact_supplied_axis[ratio]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R5_multisubplot_embedding_changes_only_target_slot",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R10_profile_and_hist_standalone_controls_remain_supported",
        ],
    },
    {
        "id": "NORMALIZE.explicit_ax_refusal_guards",
        "name": "Unsupported normalize + explicit-Axes ownership combinations refuse before caller mutation or persistent Figure leakage (PHASE_13_89)",
        "category": "NORMALIZE",
        "tests": [
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R6_custom_add_axes_refuses_before_mutation_or_leak",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R7_nonempty_placeholder_refuses_before_mutation_or_leak",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R8_grouped_or_faceted_normalize_with_ax_refuses_without_leak[grouped]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R8_grouped_or_faceted_normalize_with_ax_refuses_without_leak[faceted]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R9_hist_normalize_ax_preserves_existing_loud_refusal[typed]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R9_hist_normalize_ax_preserves_existing_loud_refusal[draw]",
            "test_phase_13_89_explicit_ax_normalize_red.py::test_R11_ax_plus_save_refuses_without_mutating_caller",
        ],
    },

    # ── PHASE_13_91_DF — histogram expression-vector facets ──

    {
        "id": "HIST.expression_vector_facets",
        "name": "Histogram bracket-expression vectors render one facet per component through typed/draw doors, with independent counts, stable expression identity, and per-component x-axis metadata (PHASE_13_91)",
        "category": "HIST",
        "tests": [
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R1_R2_computed_expression_vector_facets_match_numpy_truth[typed]",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R1_R2_computed_expression_vector_facets_match_numpy_truth[draw]",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R3_typed_and_draw_doors_have_identical_panel_values",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R4_physical_column_vector_facets_preserve_component_x_metadata[typed]",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R4_physical_column_vector_facets_preserve_component_x_metadata[draw]",
        ],
    },
    {
        "id": "HIST.expression_vector_facet_guards",
        "name": "Histogram expression-vector facet composition rejects duplicate identities and deferred vector/normalize cross-products before Figure allocation (PHASE_13_91)",
        "category": "HIST",
        "tests": [
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R5_duplicate_expression_identity_refuses_before_figure_allocation[typed]",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R5_duplicate_expression_identity_refuses_before_figure_allocation[draw]",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R6_deferred_cross_products_refuse_before_figure_allocation[selection-vector]",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R6_deferred_cross_products_refuse_before_figure_allocation[weights-vector]",
            "test_phase_13_91_hist_expression_vector_facets_red.py::test_R6_deferred_cross_products_refuse_before_figure_allocation[normalize]",
        ],
    },


    # ── PHASE_13_92_DF — mapped scatter color + error-bar composition ──
    {
        "id": "SCATTER.mapped_color_errorbars",
        "name": "Numeric mapped scatter color composes with x/y error bars while preserving one common row domain, scatter-owned colorbar/marker semantics, lower-zorder marker-free uncertainty geometry, per-point marker composition, full-domain shared color normalization, categorical fail-loud behavior, and legacy neighboring owners (PHASE_13_92)",
        "category": "SCATTER",
        "tests": [
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R1_numeric_mapped_color_plus_yerr_two_layer",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R2_numeric_mapped_color_plus_xerr_two_layer",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R3_numeric_mapped_color_plus_both_errors_preserves_both_geometries",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R4_R5_faceted_numeric_mapped_color_preserves_points_and_errors[yerr]",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R4_R5_faceted_numeric_mapped_color_preserves_points_and_errors[xerr]",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R6_computed_color_expression_plus_errorbar_and_colorbar",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R7_colorbar_mappable_is_exact_point_collection_object",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R8_asymmetric_row_alignment_after_selection_nan_and_range_filter",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R9_errorbars_have_explicitly_lower_zorder_than_points",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R10_per_point_marker_expression_plus_yerr_keeps_marker_owner",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_G1_string_categorical_color_plus_errors_remains_fail_loud",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_C1_fixed_scalar_color_plus_errors_keeps_legacy_errorbar_owner",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_C2_numeric_color_only_keeps_ordinary_scatter_path",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R11_caller_dataframe_not_mutated_by_composed_path",
            "test_phase_13_92_scatter_mapped_color_errorbars.py::test_R12_marker_split_preserves_full_numeric_color_domain_and_colorbar_owner",
        ],
    },

    # ── PHASE_13_93_DF — opt-in dense N-D facet presentation (Stage A) ──
    {
        "id": "FACET.nd_dense_presentation",
        "name": (
            "N-dimensional facet figures use one layout owner per Figure, "
            "preserve ordered pandas categorical coordinates and explicit facet_order, "
            "provide outer row/column headings and figure-level semantic axis labels "
            "independently of numerical axis sharing, and honor explicit margins/spacing "
            "without scaling values or errors; unsupported inputs refuse and legacy "
            "presentation remains compatible (PHASE_13_93 Stage A)"
        ),
        "category": "FACET",
        "tests": [
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R1_2d_nd_facet_has_exactly_one_whole_figure_layout_pass',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R2_3d_nd_facet_has_one_layout_pass_per_generated_figure',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R3_ordered_categorical_rows_preserve_declared_order',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R4_ordered_categorical_columns_preserve_declared_order',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R5_explicit_facet_order_overrides_categorical_order',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R5b_invalid_facet_order_refuses_clearly',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R6_outer_column_headings_appear_once_each',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R7_outer_row_headings_appear_once_each',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R8_outer_mode_removes_outer_dimension_text_from_panels',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R9_shared_xlabel_is_one_figure_semantic_label',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R10_shared_ylabel_preserves_independent_limits_and_ticks',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R11_explicit_figure_margins_survive_final_layout',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R12_explicit_subplot_spacing_survives_final_layout',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R13_legacy_2d_facet_row_identity_kept_with_default_shared_titles',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R14_rendered_left_decorations_do_not_intersect[0.06]',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R14_rendered_left_decorations_do_not_intersect[0.08]',
            'test_phase_13_93_stage_a_dense_facet_red.py::test_A_R15_too_narrow_left_gutter_warns_without_changing_margins',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H1_public_draw_retains_unscaled_scatter_errorbar_values',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H2_all_ND_plot_kinds_share_the_single_layout_owner[scatter-coefficient:region-extra0]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H2_all_ND_plot_kinds_share_the_single_layout_owner[hist-coefficient-extra1]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H2_all_ND_plot_kinds_share_the_single_layout_owner[profile-coefficient:region-extra2]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H2_all_ND_plot_kinds_share_the_single_layout_owner[hist2d-coefficient:region-extra3]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H3_3D_categorical_figure_order_and_outer_headings',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H4_invalid_facet_order_never_degrades_silently[bad0]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H4_invalid_facet_order_never_degrades_silently[bad1]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H4_invalid_facet_order_never_degrades_silently[bad2]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H4_invalid_facet_order_never_degrades_silently[bad3]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H5_scalar_facet_accepts_shared_presentation_but_refuses_nd_only_controls',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H6_shared_ylabel_without_outer_mode_keeps_row_identity',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H7_invalid_layout_parameters_raise_before_figure_allocation[figure_margins-value0]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H7_invalid_layout_parameters_raise_before_figure_allocation[figure_margins-value1]',
            'test_phase_13_93_stage_a_handover_regressions.py::test_A_H7_invalid_layout_parameters_raise_before_figure_allocation[subplot_spacing-value2]',
        ],
    },

    # ── PHASE_13_93_DF — figure-wide categorical scatter display (Stage B) ──
    {
        "id": "SCATTER.figure_categorical_color_legend",
        "name": (
            "Opt-in N-D mapped numeric scatter colors yield one figure-level categorical "
            "legend with stable category colors and equivalent markers across facets "
            "and 3-D figure pages; keep point/error-bar geometry, legacy colorbars, "
            "explicit colorbar choice and strict refusal boundaries (PHASE_13_93 Stage B)"
        ),
        "category": "SCATTER",
        "tests": [
            'test_phase_13_93_stage_b_color_display_red.py::test_b1_omitted_color_display_keeps_original_colorbars',
            'test_phase_13_93_stage_b_color_display_red.py::test_b2_b3_binary_numeric_side_one_figure_legend[auto]',
            'test_phase_13_93_stage_b_color_display_red.py::test_b2_b3_binary_numeric_side_one_figure_legend[legend]',
            'test_phase_13_93_stage_b_color_display_red.py::test_b4_explicit_colorbar_is_not_silently_changed_to_legend',
            'test_phase_13_93_stage_b_color_display_red.py::test_b5_same_side_same_rgba_in_all_facets_even_singleton',
            'test_phase_13_93_stage_b_color_display_red.py::test_b6_no_repeated_axes_legend',
            'test_phase_13_93_stage_b_color_display_red.py::test_b8_matching_marker_partition_produces_combined_legend',
            'test_phase_13_93_stage_b_color_display_red.py::test_b8b_non_equivalent_marker_partition_refuses',
            'test_phase_13_93_stage_b_color_display_red.py::test_b9_uncertainties_are_retained_with_two_marker_classes',
            'test_phase_13_93_stage_b_color_display_red.py::test_b10_auto_threshold_controls_discrete_heuristic',
            'test_phase_13_93_stage_b_color_display_red.py::test_b10b_explicit_legend_limit_refuses',
            'test_phase_13_93_stage_b_color_display_red.py::test_b11_bad_mode_rejected_before_plotting',
            'test_phase_13_93_stage_b_color_display_red.py::test_b12_invalid_threshold_rejected',
            'test_phase_13_93_stage_b_color_display_red.py::test_b13_real_grid_40_cells_one_legend',
            'test_phase_13_93_stage_b_color_display_red.py::test_b14_layout_still_one_owner',
            'test_phase_13_93_stage_b_color_display_red.py::test_b15_max_legend_alone_does_not_silently_do_nothing',
            'test_phase_13_93_stage_b_color_display_red.py::test_b16_string_color_with_errorbars_preserves_explicit_refusal',
            'test_phase_13_93_stage_b_color_display_red.py::test_b17_three_dimensional_facets_keep_one_color_domain_across_figures',
            'test_phase_13_93_stage_b_color_display_red.py::test_b18_numeric_color_expression_three_categories_with_one_legend',
            'test_phase_13_93_stage_b_color_display_red.py::test_b19_grouped_color_owner_does_not_silently_fabricate_side_legend',
            'test_phase_13_93_stage_b_color_display_red.py::test_b20_nonfaceted_explicit_none_is_legacy_compatible',
            'test_phase_13_93_stage_b_color_display_red.py::test_b21_nonfaceted_legend_refuses_before_matplotlib',
            'test_phase_13_93_stage_b_color_display_red.py::test_b_R11_legend_disjoint_from_column_headings_and_title[0.89]',
            'test_phase_13_93_stage_b_color_display_red.py::test_b_R11_legend_disjoint_from_column_headings_and_title[0.92]',
            'test_phase_13_93_stage_b_color_display_red.py::test_b_R12_after_return_manual_annotation_edit_is_not_reversed',
        ],
    },

    # ── Phase 13.49.DF — meta-tests for the capability matrix itself ──
    {
        "id": "META.capability_matrix",
        "name": "capability matrix integrity (taxonomy resolves; coverage; HTML; no orphan visuals)",
        "category": "META",
        "tests": [
            "test_meta_capability_matrix.py::test_taxonomy_tests_resolve",
            "test_meta_capability_matrix.py::test_classification_coverage",
            "test_meta_capability_matrix.py::test_html_emitter_parseable",
            "test_meta_capability_matrix.py::test_no_orphan_visual_tests",
        ],
    },
    # ── Candidate N-D retained-state first slice (phase owner under review) ──
    {
        "id": "STATS.retained_histogram_state",
        "name": 'Internal generic sparse weighted histogram retained state, named categorical coordinates and strict edge/provenance/schema guards (first-slice candidate)',
        "category": "STATS",
        "tests": [
            'test_phase_13_82_retained_state_red.py::test_t1_weighted_histogram_against_numpy',
            'test_phase_13_82_retained_state_red.py::test_t2_cancelled_weight_is_not_empty',
            'test_phase_13_82_retained_state_red.py::test_t4_categorical_coordinate_is_semantic_dimension',
            'test_phase_13_82_retained_state_red.py::test_t5_schema_name_and_partition_contract',
            'test_phase_13_82_retained_state_red.py::test_t6_sparse_underflow_overflow_nan_and_last_edge',
            'test_phase_13_82_retained_state_red.py::test_t9_invalid_resolved_edges_refused',
            'test_phase_13_82_retained_state_red.py::test_t11_numeric_categories_preserve_identity',
            'test_phase_13_82_retained_state_red.py::test_t13_two_named_categorical_dimensions_form_sparse_product',
        ],
    },
    {
        "id": "STATS.retained_profile_state",
        "name": 'Internal generic weighted profile retained moments and logical payload round-trip with corruption guards (first-slice candidate)',
        "category": "STATS",
        "tests": [
            'test_phase_13_82_retained_state_red.py::test_t3_weighted_profile_against_independent_raw_sums',
            'test_phase_13_82_retained_state_red.py::test_t7_one_node_class_different_sufficient_state',
            'test_phase_13_82_retained_state_red.py::test_t8_logical_payload_round_trip_with_metadata',
            'test_phase_13_82_retained_state_red.py::test_t10_nonfinite_weight_and_profile_value_not_accumulated',
            'test_phase_13_82_retained_state_red.py::test_t12_corrupt_payload_fractional_entries_refused',
        ],
    },

    {
        "id": "STATS.exact_retained_state_merge",
        "name": (
            "Exact pooled merge of compatible retained histogram/profile state, "
            "with duplicate-partition protection, categorical outer alignment, "
            "provenance retention and pooled-data/finalization equivalence "
            "(PHASE_13_82 continuation)"
        ),
        "category": "STATS",
        "tests": [
            'test_phase_13_82_exact_merge_red.py::test_m1_weighted_histogram_merge_equals_direct_pooled_state',
            'test_phase_13_82_exact_merge_red.py::test_m2_weighted_profile_merge_equals_direct_pooled_state',
            'test_phase_13_82_exact_merge_red.py::test_m3_signed_weight_cancellation_across_partitions_stays_occupied',
            'test_phase_13_82_exact_merge_red.py::test_m4_sparse_categorical_union_matches_direct_pooled_state',
            'test_phase_13_82_exact_merge_red.py::test_m5_duplicate_partition_refused_including_nested_contributors',
            'test_phase_13_82_exact_merge_red.py::test_m6_different_name_refused',
            'test_phase_13_82_exact_merge_red.py::test_m7_different_binned_axis_refused_without_rebinning',
            'test_phase_13_82_exact_merge_red.py::test_m8_statistic_kind_and_state_contract_mismatch_refused',
            'test_phase_13_82_exact_merge_red.py::test_m9_semantic_source_definition_mismatch_refused',
            'test_phase_13_82_exact_merge_red.py::test_m10_metadata_mismatch_refused_for_first_exact_merge_slice',
            'test_phase_13_82_exact_merge_red.py::test_m11_requires_at_least_two_nodes_and_explicit_output_partition',
            'test_phase_13_82_exact_merge_red.py::test_m12_merged_profile_finalization_matches_direct_pooled_raw_data',
            'test_phase_13_82_exact_merge_red.py::test_m13_payload_roundtrip_states_merge_to_direct_pooled_truth',
        ],
    },


    # PHASE_13_82_DF S6 — provenance hardening refusal coverage, separate M14 diagnostic.
    {
        "id": "STATS.exact_merge_provenance_integrity",
        "name": "ExactMerge declared contributor ledger, reserved builder metadata, direct and nested partition identity refusal (P1 hardening; not external source authentication)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_provenance_p1_red.py::test_p1_01_leaf_builder_rejects_reserved_contributor_keys',
            'test_phase_13_82_provenance_p1_red.py::test_p1_02_direct_merge_cannot_double_count_spoofed_true_partition',
            'test_phase_13_82_provenance_p1_red.py::test_p1_03_payload_rejects_inconsistent_contributor_identifiers',
            'test_phase_13_82_provenance_p1_red.py::test_p1_04_payload_rejects_leaf_with_contributor_spoof',
            'test_phase_13_82_provenance_p1_red.py::test_p1_05_output_identity_cannot_reuse_direct_merged_input_identity',
            'test_phase_13_82_provenance_p1_red.py::test_p1_06_nested_roundtrip_preserves_truth_and_refuses_duplicate',
            'test_phase_13_82_provenance_p1_red.py::test_p1_07_duplicate_direct_input_identity_rejected_when_not_leaf_contributor',
            'test_phase_13_82_provenance_p1_red.py::test_p1_08_builder_refuses_clean_two_entry_forged_ledger',
            'test_phase_13_82_provenance_p1_red.py::test_p1_09_payload_refuses_unpaired_ledger_field[contributing_partition_ids]',
            'test_phase_13_82_provenance_p1_red.py::test_p1_09_payload_refuses_unpaired_ledger_field[contributing_provenance]',
            'test_phase_13_82_provenance_p1_red.py::test_p1_10_payload_refuses_repeated_id_inside_ledger',
            'test_phase_13_82_provenance_p1_red.py::test_p1_11_payload_refuses_output_id_among_own_contributors',
            'test_phase_13_82_provenance_p1_red.py::test_p1_12_payload_refuses_extra_key_in_merged_provenance',
            'test_phase_13_82_provenance_p1_red.py::test_p1_13_pooled_name_cannot_equal_leaf_name_in_other_input',
        ],
    },
    {
        "id": "STATS.m14_mixed_category_merge_diagnostic",
        "name": "Mixed integer/Boolean categorical identity cross-node refusal (complementary to S7 builder/restore contract)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_provenance_p1_red.py::test_m14_integer_boolean_category_identity_is_not_silently_collapsed[0-False]',
            'test_phase_13_82_provenance_p1_red.py::test_m14_integer_boolean_category_identity_is_not_silently_collapsed[1-True]',
        ],
    },

    # PHASE_13_82_DF S7 — same-leaf and restored-axis typed categorical contract.
    {
        "id": "STATS.m14_homogeneous_category_type_contract",
        "name": "Homogeneous normalized JSON scalar category types: fail-loud mixed builder/restored axes; positive round-trip and pooled weighted histogram/profile truth (S7 M14)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[int0-boolFalse-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[int0-boolFalse-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[boolFalse-int0-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[boolFalse-int0-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[int1-boolTrue-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[int1-boolTrue-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[boolTrue-int1-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[boolTrue-int1-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[int1-float1-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[int1-float1-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[float1-int1-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[float1-int1-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[float0-boolFalse-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[float0-boolFalse-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[boolFalse-float0-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_01_builder_rejects_mixed_scalar_type_before_dedup[boolFalse-float0-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[int-bool-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[int-bool-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[bool-int-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[bool-int-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[int-float-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[int-float-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[float-int-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_02_weighted_builder_refuses_mixed_types[float-int-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_03_restored_axis_rejects_mixed_types_even_if_unoccupied[int-bool-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_03_restored_axis_rejects_mixed_types_even_if_unoccupied[int-bool-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_03_restored_axis_rejects_mixed_types_even_if_unoccupied[int-true-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_03_restored_axis_rejects_mixed_types_even_if_unoccupied[int-true-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_03_restored_axis_rejects_mixed_types_even_if_unoccupied[int-float-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_red_03_restored_axis_rejects_mixed_types_even_if_unoccupied[int-float-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_01_homogeneous_integer_domain_roundtrip[histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_01_homogeneous_integer_domain_roundtrip[profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_02_homogeneous_boolean_domain_roundtrip[histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_02_homogeneous_boolean_domain_roundtrip[profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_03_homogeneous_float_domain_roundtrip[histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_03_homogeneous_float_domain_roundtrip[profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_04_same_type_exact_merge_equals_direct_pooled_truth[boolean-labels0-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_04_same_type_exact_merge_equals_direct_pooled_truth[boolean-labels0-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_04_same_type_exact_merge_equals_direct_pooled_truth[integer-labels1-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_04_same_type_exact_merge_equals_direct_pooled_truth[integer-labels1-profile]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_04_same_type_exact_merge_equals_direct_pooled_truth[float-labels2-histogram]',
            'test_phase_13_82_m14_category_identity_red.py::test_m14_green_04_same_type_exact_merge_equals_direct_pooled_truth[float-labels2-profile]',
        ],
    },

    # ── PHASE_13_94_DF — profile expression-vector × 2D N-D facet ──
    {
        "id": "PROFILE.expression_vector_nd_facet",
        "name": (
            "Profile expression-vectors compose with N-D facet partitions and "
            "group overlays, global selected-frame group bins, stable physical "
            "group/vector identity and one Figure-level legend; preserve "
            "independent scalar numerical oracle and neighboring refusals "
            "(PHASE_13_94_DF)"
        ),
        "category": "PROFILE",
        "tests": [
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R1_two_branches_in_each_2d_facet_without_group[typed]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R1_two_branches_in_each_2d_facet_without_group[draw]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R2_computed_vector_residuals_equal_materialized_truth',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R3_numeric_3x5_facet_classification_matches_global_pandas_membership',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R4_categorical_group_composes_2_vectors_times_3_groups',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R5_global_group_bins_maintain_physical_identity_across_cells',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R6_group_quantile_boundaries_resolved_globally',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R7_vector_group_identity_and_single_figure_legend',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R8_strong_numeric_decomposition_with_selection_and_all_coordinates',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R9_missing_facet_cell_preserves_empty_cell_schema',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R10_forwarding_nondefault_min_entries_50_masks_short_profiles',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R11_typed_and_public_draw_nested_stats_equivalent',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R12_existing_one_dimensional_profile_vector_facet_still_works',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R13_neighbor_hist_scatter_nd_vector_still_refuse_loudly[hist-[y0,y1]]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R13_neighbor_hist_scatter_nd_vector_still_refuse_loudly[scatter-[y0,y1]:x]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R14_existing_scalar_nd_facet_is_not_changed_by_new_global_policy',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R15_missing_intermediate_group_keeps_global_color_marker_and_label',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R16_new_nd_vector_profile_neighbor_refuses_before_creating_figure[restricted0]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R16_new_nd_vector_profile_neighbor_refuses_before_creating_figure[restricted1]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R16_new_nd_vector_profile_neighbor_refuses_before_creating_figure[restricted2]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R16_new_nd_vector_profile_neighbor_refuses_before_creating_figure[restricted3]',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R17_figure_channel_assignment_is_resolved_once',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R18_explicit_group_color_override_remains_authoritative',
            'test_phase_13_94_profile_vector_nd_facet_red.py::test_R19_group_bins_without_group_column_fail_before_figure',
        ],
    },


    # PHASE_13_95_DF — explicit global/facet scope and quantile titles.
    {
        "id": "PROFILE.group_by_scope",
        "name": 'Public deterministic auto/global/facet group-by domain for 1-D and 2-D grouped profiles; selected-frame bins and quantiles, global physical identities, truthful legends and legacy compatibility (PHASE_13_95_DF)',
        "category": 'PROFILE',
        "tests": [
            'test_phase_13_95_group_scope_title_red.py::test_R1_public_signature_and_invalid_values',
            'test_phase_13_95_group_scope_title_red.py::test_R2_auto_preserves_historical_1d_faceted_numbers',
            'test_phase_13_95_group_scope_title_red.py::test_R3_explicit_global_1d_reuses_exact_physical_groups',
            'test_phase_13_95_group_scope_title_red.py::test_R4_explicit_local_1d_matches_auto',
            'test_phase_13_95_group_scope_title_red.py::test_R5_global_quantiles_in_1d',
            'test_phase_13_95_group_scope_title_red.py::test_R6_global_missing_group_2d_has_stable_identity',
            'test_phase_13_95_group_scope_title_red.py::test_R7_global_figure_legend_obeys_explicit_hide',
            'test_phase_13_95_group_scope_title_red.py::test_R8_facet_local_has_no_false_global_numeric_legend',
            'test_phase_13_95_group_scope_title_red.py::test_R9_13_94_auto_matches_omitted_policy',
            'test_phase_13_95_group_scope_title_red.py::test_R10_13_94_explicit_facet_policy_changes_group_boundaries',
            'test_phase_13_95_group_scope_title_red.py::test_R13_typed_draw_parity_for_explicit_global[typed]',
            'test_phase_13_95_group_scope_title_red.py::test_R13_typed_draw_parity_for_explicit_global[draw]',
            'test_phase_13_95_group_scope_title_red.py::test_R14_categorical_no_binning_no_numeric_changes',
            'test_phase_13_95_group_scope_title_red.py::test_R15_single_global_cut_event',
            'test_phase_13_95_group_scope_title_red.py::test_R16_selection_domain_global_bin_membership_independent_pandas',
            'test_phase_13_95_group_scope_title_red.py::test_R17_single_dimension_list_is_equivalent_to_scalar_facet',
            'test_phase_13_95_group_scope_title_red.py::test_R18_global_quantile_boundaries_derived_from_selection_not_raw_input',
            'test_phase_13_95_group_scope_title_red.py::test_R20_no_scope_widening_to_other_plot_families',
            'test_phase_13_95_group_scope_title_red.py::test_R21_global_top_k_does_not_claim_unsupported_global_ranking',
            'test_phase_13_95_group_scope_title_red.py::test_R22_2d_scalar_global_matches_selected_pandas_counts',
            'test_phase_13_95_group_scope_title_red.py::test_R23_auto_vector_13_94_figure_legend_obeys_explicit_hide',
            'test_phase_13_95_group_scope_title_red.py::test_R24_explicit_all_overrides_default_shared_global_legend',
            'test_phase_13_95_group_scope_title_red.py::test_R25_vector_1d_global_bins_match_full_selected_pandas_and_scalar[draw]',
            'test_phase_13_95_group_scope_title_red.py::test_R25_vector_1d_global_bins_match_full_selected_pandas_and_scalar[typed]',
            'test_phase_13_95_group_scope_title_red.py::test_R26_vector_1d_global_quantile_scope_reuses_selected_boundaries[draw]',
            'test_phase_13_95_group_scope_title_red.py::test_R26_vector_1d_global_quantile_scope_reuses_selected_boundaries[typed]',
            'test_phase_13_95_group_scope_title_red.py::test_R27_vector_1d_auto_and_facet_retain_legacy_local_semantics',
        ],
    },
    {
        "id": "TITLE.profile_quantile_semantics",
        "name": 'Automatic profile title reports non-default two-value and multi-value quantiles once, preserving explicit titles and auto_title=False (PHASE_13_95_DF)',
        "category": 'TITLE',
        "tests": [
            'test_phase_13_95_group_scope_title_red.py::test_R11_1d_quantiles_appear_once_in_auto_title',
            'test_phase_13_95_group_scope_title_red.py::test_R12_title_false_and_explicit_title_precedence',
            'test_phase_13_95_group_scope_title_red.py::test_R19_more_than_two_quantiles_are_listed_not_misrepresented_as_range',
        ],
    },


    # PHASE_13_96_DF — Stage A/B/C retained-statistic rendering.
    {
        "id": 'PROFILE.median_resolved_bin_edges',
        "name": 'Existing median uses precisely the resolved profile x-bin edges (PHASE_13_96 Stage A)',
        "category": 'PROFILE',
        "tests": [
            'test_phase_13_96_median_bin_owner_red.py::test_M1_both_median_curve_agrees_with_independent_exact_bin_truth',
            'test_phase_13_96_median_bin_owner_red.py::test_M2_median_exported_y_central_agrees_with_same_bin_truth',
            'test_phase_13_96_median_bin_owner_red.py::test_M3_explicit_xrange_median_remains_exact',
        ],
    },
    {
        "id": 'PROFILE.stat_list_basic',
        "name": 'Mean/std/SEM statistic curves from one profile computation; independent numerical truth, compatibility and supported boundaries (PHASE_13_96)',
        "category": 'PROFILE',
        "tests": [
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B01_stat_curves_match_independent_numpy[mean]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B01_stat_curves_match_independent_numpy[std]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B01_stat_curves_match_independent_numpy[sem]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B02_two_stat_curves_in_order_and_without_mean_uncertainties',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B03_draw_and_typed_profile_equivalent',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B04_historical_default_none_is_unchanged',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B05_compute_profile_called_once',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B06_weighted_statistics_equal_existing_profile_data',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B07_future_or_conflicting_combinations_fail_loudly[bad0-median]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B07_future_or_conflicting_combinations_fail_loudly[bad1-quantiles]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B07_future_or_conflicting_combinations_fail_loudly[bad2-group]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B07_future_or_conflicting_combinations_fail_loudly[bad3-facet]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B07_future_or_conflicting_combinations_fail_loudly[bad4-central]',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B08_weighted_statistics_agree_with_direct_weighted_numpy',
            'test_phase_13_96_stage_b_stat_curves_red.py::test_B09_refusal_never_allocates_a_new_figure',
        ],
    },

    {
        "id": 'PROFILE.stat_list_median_quantiles',
        "name": 'Median and existing quantile bundles in independent profile statistic curves; exact-bin NumPy truth, central-line de-duplication, unsupported combinations fail-loud (PHASE_13_96 Stage C)',
        "category": 'PROFILE',
        "tests": [
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C01_median_matches_numpy_at_same_bin_centers_and_has_no_errorbars',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C02_mean_median_std_sem_four_distinct_curves_and_one_profile_computation',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C03_quantiles_only_reuses_legacy_mode_and_reports_values[error_bars-qs0]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C03_quantiles_only_reuses_legacy_mode_and_reports_values[band-qs1]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C03_quantiles_only_reuses_legacy_mode_and_reports_values[discrete-qs2]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C03_quantiles_only_reuses_legacy_mode_and_reports_values[nested_band-qs3]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C04_mean_and_band_quantile_have_one_central_mean_curve',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C05_mean_quantile_asym_errorbars_overlay_without_duplicate_mean_curve',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C06_median_discrete_quantile_half_is_not_duplicated',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C07_refuse_unsupported_before_new_figure[extra0-quantiles=]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C07_refuse_unsupported_before_new_figure[extra1-median]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C07_refuse_unsupported_before_new_figure[extra2-group]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C07_refuse_unsupported_before_new_figure[extra3-weighted]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C07_refuse_unsupported_before_new_figure[extra4-central]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C07_refuse_unsupported_before_new_figure[extra5-weighted]',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C08_draw_door_median_and_quantile_parity',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C09_quantile_values_match_raw_numpy_on_actual_resolved_autorange_edges',
            'test_phase_13_96_stage_c_median_quantiles_red.py::test_C10_returned_statistic_identity_exists_without_return_data',
        ],
    },

    {
        "id": 'PROFILE.stat_list_vector_composition',
        "name": 'Existing vector branches B compose independently with statistic curves S, preserving B × S identity, numerical truth, one Figure legend and fail-loud finite channels (PHASE_13_96 Stage D)',
        "category": 'PROFILE',
        "tests": [
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D01_expression_vector_stat_outer_product_draw_typed_and_numpy',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D02_selection_vector_stat_outer_preserves_selections',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D03_weight_vector_stat_outer_matches_scalar_reference',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D04_mean_colors_follow_branch_not_statistic',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D05_channel_collision_refused_before_creating_figure',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D06_legacy_vector_payload_unchanged_when_stat_list_none',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D07_explicit_show_legend_false_and_marker_identity',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D08_expression_and_selection_branch_cross_product',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D09_quantile_band_composes_with_expression_vector_without_extra_mean',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D10_discrete_quantile_channel_refuses_and_no_plot',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D11_weight_vector_unsupported_statistics_refuse_before_artists[median]',
            'test_phase_13_96_stage_d_vector_stat_red.py::test_D11_weight_vector_unsupported_statistics_refuse_before_artists[quantiles]',
        ],
    },

    {
        "id": "PROFILE.stat_list_group_facet",
        "name": "Statistic curves mean/std/SEM reuse existing grouped and faceted profile owners with independent numerical truth, stable global group colors, finite legends, compute-once and explicit unsupported-surface refusals (PHASE_13_96 Stage E)",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_96_stage_e_group_facet_red.py::test_E1_grouped_identity_and_direct_numpy_truth",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E2_grouped_draw_typed_equivalence",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E3_one_dimensional_facet_stats_truth",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E4_refusals_before_figure_allocation",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E5_grouped_weighted_numpy_truth",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E6_global_group_bins_1d_facets_semantic_legend",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E7_global_group_quantiles_2d_facets_one_figure_legend",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E8_ungrouped_facets_single_figure_stat_legend",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E9_legacy_grouped_and_faceted_payload_when_none",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E10_grouped_count_compute_once",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E11_global_group_sparse_cell_colors_stable",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E12_grouped_explicit_legend_false",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E13_two_dimensional_global_group_statistics_match_raw_pandas",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E14_unsupported_3d_facet_and_group_color_refuse",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E15_draw_nonfaceted_explicit_global_bins_against_pandas",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E16_typed_nonfaceted_explicit_global_quantiles_equal_auto",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E17_nonfaceted_global_without_stat_list_preserves_legacy",
            "test_phase_13_96_stage_e_group_facet_red.py::test_E18_nonfaceted_scope_refusal_boundaries_before_figure_allocation",
        ],
    },

    {
        "id": "PROFILE.stat_list_vector_groupfacet_single_std",
        "name": "Two expression profile branches compose with five Figure-global groups, 2-D facets and singleton std using group colors, expression markers, factored Figure legend and independent NumPy/pandas truth (PHASE_13_96 Stage F)",
        "category": "PROFILE",
        "tests": [
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F01_exact_stagef_query_renders_through_both_public_doors",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F02_every_occupied_expression_group_facet_xbin_matches_pandas_numpy_truth",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F03_sparse_groups_and_min_entries_do_not_invent_rendered_curves_or_points",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F04_global_group_colors_stay_physical_through_sparse_middle_group",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F05_two_expression_markers_own_identity_and_all_curves_are_marker_only_std",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F06_one_factored_figure_legend_truthful_and_nonoverlapping",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F07_public_result_shape_remains_facet_keyed_with_ordered_expression_branches",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F08_stat_list_none_preserves_existing_nd_vector_group_facet_route",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09_unsupported_neighboring_combinations_refuse_before_figure_allocation[override0]",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09_unsupported_neighboring_combinations_refuse_before_figure_allocation[override1]",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09_unsupported_neighboring_combinations_refuse_before_figure_allocation[override2]",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09_unsupported_neighboring_combinations_refuse_before_figure_allocation[override3]",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09_unsupported_neighboring_combinations_refuse_before_figure_allocation[override4]",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09_unsupported_neighboring_combinations_refuse_before_figure_allocation[override5]",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09_unsupported_neighboring_combinations_refuse_before_figure_allocation[override6]",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F09b_private_stagef_coordinator_token_is_not_a_public_escape_hatch",
            "test_phase_13_96_stage_f_vector_groupfacet_single_std_red.py::test_F10_global_group_resolution_and_figure_layout_have_single_owners",
        ],
    },

    {
        "id": "FACET.interval_label_format_2d",
        "name": "2-D numeric facet interval display formatting with canonical parameter/style precedence, collision-safe auto precision, atomic per-dimension overrides and unchanged statistical identity (PHASE_13_97 Stage A)",
        "category": "FACET",
        "tests": [
            "test_phase_13_97_facet_interval_label_format_red.py::test_R01_omitted_baseline_reproduces_long_pandas_3x5_headings",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R02_explicit_none_and_legacy_are_exact_historical_display",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R03_explicit_numeric_formats_control_row_and_column_dimensions",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R04_plain_per_dimension_mapping_leaves_unspecified_dimension_legacy",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R05_auto_is_collision_safe_for_nearby_distinct_endpoints",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R06_underprecise_explicit_format_and_bad_dimension_fail_before_figure",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R07_formatting_changes_no_stats_keys_payload_or_group_colors",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R08_auto_preserves_interval_brackets_signs_and_zero_crossing",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R09_formatting_keeps_user_axes_geometry_identical",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R10_typed_profile_and_draw_forward_same_policy[typed]",
            "test_phase_13_97_facet_interval_label_format_red.py::test_R10_typed_profile_and_draw_forward_same_policy[draw]",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C01_style_key_registered_and_save_load_roundtrips_structured_value",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C02_omitted_inherits_style_but_explicit_none_forces_legacy",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C03_explicit_scalar_wins_over_active_style_mapping",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C04_explicit_plain_mapping_replaces_style_atomically",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C05_shortcuts_and_canonical_full_form_are_equivalent",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C06_ambiguous_or_invalid_structured_policies_refuse_before_figure[bad0]",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C06_ambiguous_or_invalid_structured_policies_refuse_before_figure[bad1]",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C06_ambiguous_or_invalid_structured_policies_refuse_before_figure[bad2]",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C06_ambiguous_or_invalid_structured_policies_refuse_before_figure[bad3]",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C07_existing_AD3_group_interval_formatter_is_byte_identical",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C08_style_state_resets_without_cross_test_leakage",
            "test_phase_13_97_facet_interval_label_format_red.py::test_C09_nonlegacy_explicit_policy_rejects_unsupported_1d_and_3d_facets",
        ],
    },

    # PHASE_13_98, 13_99 and 13_100 — bounded traceability backfill.
    {
        "id": 'TITLE.facet_auto_title_fit_ownership',
        "name": 'No discarded per-cell title fitting; one Figure title owner and explicit title precedence (PHASE_13_98_DF)',
        "category": 'TITLE',
        "tests": [
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_AT01_AT02_no_discarded_inner_title_metrics[False-profile]',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_AT01_AT02_no_discarded_inner_title_metrics[False-draw]',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_AT01_AT02_no_discarded_inner_title_metrics[True-profile]',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_AT01_AT02_no_discarded_inner_title_metrics[True-draw]',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_AT04_nonfacet_vector_title_is_preserved',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_AT03_exact_3x5_singleton_std_has_no_discarded_titles',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_AT_style_auto_title_does_not_reenable_inner_cell_titles',
        ],
    },
    {
        "id": 'FACET.global_group_identity_in_figure',
        "name": 'Figure-wide group-by identity and global/facet provenance labels, without private metadata leakage (PHASE_13_98_DF)',
        "category": 'FACET',
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F4_global_group_order_when_first_cell_lacks_a_group',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_GM01_GM02_global_group_identity_once_at_figure_level[False]',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_GM01_GM02_global_group_identity_once_at_figure_level[True]',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_GM02_explicit_title_is_not_modified',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_GM03_local_group_mode_does_not_claim_global_bins',
            'test_phase_13_98_autotitle_groupmetadata_red.py::test_GM03_categorical_global_groups_are_not_mislabeled_as_bins',
        ],
    },
    {
        "id": 'FACET.figure_presentation_parity',
        "name": '1-D/2-D facet Figure headings, shared labels, titles, placement and legacy display modes (PHASE_13_99_DF)',
        "category": 'FACET',
        "tests": [
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP01_FP02_FP03_six_real_panels_and_factored_shared_legend',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP04_FP05_scalar_one_dimensional_accepts_common_labels_outer_heads',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP06_shared_legend_explicit_lower_position_still_works',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP08_FP15_two_dimensional_legend_contains_quantile_semantics',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP14_automatic_title_mentions_both_vector_components',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP12_1d_facet_label_format_auto_still_refuses',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP13_1d_legend_does_not_intersect_axes_or_panel_headings',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP06_legacy_legend_modes_respected',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP07_one_element_list_vector_facet_equals_string_facet',
            'test_phase_13_99_facet_presentation_parity_red.py::test_FP16_legacy_shared_group_legend_with_sparse_last_facet_row',
        ],
    },
    {
        "id": 'FACET.grouped_vector_quantile_legend',
        "name": 'Shared legend identities and actual artist styles for grouped vector-profile quantiles and facets (PHASE_13_99_DF)',
        "category": 'FACET',
        "tests": [
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP03_group_vector_quantile_legend_complete[f-6]',
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP03_group_vector_quantile_legend_complete[facet_by1-facet_bins1]',
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP03_group_quantile_legend_sparse_groups',
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP03_style_keys_are_rendered_artist_styles[f-6]',
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP03_style_keys_are_rendered_artist_styles[facet_by1-facet_bins1]',
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP06_grouped_custom_legend_placement_remains_authoritative',
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP03_nonfaceted_group_quantile_linestyles_not_changed',
        ],
    },
    {
        "id": 'PROFILE.grouped_facet_quantile_numeric_oracle',
        "name": 'Discrete grouped facet quantiles equal independent raw-data bin percentiles (PHASE_13_99_DF)',
        "category": 'PROFILE',
        "tests": [
            'test_phase_13_99_group_quantile_semantic_red.py::test_FP07_grouped_quantiles_agree_with_independent_raw_percentiles',
        ],
    },
    {
        "id": 'FACET.explicit_anchor_and_size_geometry',
        "name": 'Requested legend anchor, 2-D heading clipping and Figure size preserved (PHASE_13_99_DF)',
        "category": 'FACET',
        "tests": [
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP06_user_bbox_anchor_preserved_after_figure_positioning[anchor_only-one_dim]',
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP06_user_bbox_anchor_preserved_after_figure_positioning[anchor_only-two_dim]',
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP06_user_bbox_anchor_preserved_after_figure_positioning[loc_and_anchor-one_dim]',
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP06_user_bbox_anchor_preserved_after_figure_positioning[loc_and_anchor-two_dim]',
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP13_2d_real_range_row_headings_not_clipped_by_figure_edge',
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP10_requested_figsize_is_effective_before_facet_artist_render[one_dim]',
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP10_requested_figsize_is_effective_before_facet_artist_render[two_dim]',
            'test_phase_13_99_v5_anchor_geometry_red.py::test_FP10_invalid_requested_figsize_rejected_before_allocation',
        ],
    },
    {
        "id": 'PROFILE.paired_xy_expression_vector',
        "name": 'Positional [y0,y1]:[x0,x1] profile pairing, branch-local valid rows and X bins, scalar equivalence and 1-D ordinary facets (PHASE_13_100_DF)',
        "category": 'PROFILE',
        "tests": [
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY01_old_shared_x_remains_green',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY02_no_facet_pair_is_already_supported',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY03_pair_with_ordinary_facet_is_scalar_equivalent[typed]',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY03_pair_with_ordinary_facet_is_scalar_equivalent[draw]',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY04_asymmetric_finiteness_and_selection_are_branch_local',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY05_independent_auto_ranges_reused_in_every_facet',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY06_discrete_quantiles_and_legend_keep_pair_identity',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY07_vector_length_mismatch_refuses_before_figure',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY08_computed_x_components_materialize_correctly',
            'test_phase_13_100_paired_xy_profile_facets_red.py::test_PXY09_synthetic_ALICE_calibration_signature_six_facets',
        ],
    },

    # PHASE_13_82_DF S8: partition is retained, not implicitly collapsed.
    {
        "id": "STATS.s8_partition_preserving_state",
        "name": "Independent partition coordinate and additive sufficient-state preservation, nested composition, identity and compatibility (S8)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_s8_partition_preserve.py::test_s8_01_independent_weighted_moments_from_raw_observations[histogram]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_01_independent_weighted_moments_from_raw_observations[profile]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_02_nested_preservation_is_order_independent[histogram]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_02_nested_preservation_is_order_independent[profile]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_03_duplicate_nested_source_refused',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_04_already_collapsed_merge_refused',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_05_source_and_schema_compatibility_checks',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_12_payload_tampering_detected_and_no_source_loss',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_13_source_mutation_of_copy_does_not_modify_aggregate',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_14_invalid_partition_inputs_and_scientific_domain',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_15_signed_weight_cancellation_stays_occupied[histogram]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_15_signed_weight_cancellation_stays_occupied[profile]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_18_partition_id_is_reserved_as_new_s8_coordinate',
        ],
    },
    {
        "id": "STATS.s8_category_order_and_signed_zero",
        "name": "Scientific categorical order, canonical unordered union, signed-zero identity and type-stable restoration (S8)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_s8_partition_preserve.py::test_s8_06_signed_zero_builder_and_roundtrip[label_order0-histogram]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_06_signed_zero_builder_and_roundtrip[label_order0-profile]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_06_signed_zero_builder_and_roundtrip[label_order1-histogram]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_06_signed_zero_builder_and_roundtrip[label_order1-profile]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_07_signed_zero_restore_and_ambiguous_domain_refusal[histogram]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_07_signed_zero_restore_and_ambiguous_domain_refusal[profile]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_08_signed_zero_merge_is_nonduplicating',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_09_declared_order_kept_including_unoccupied_labels[histogram]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_09_declared_order_kept_including_unoccupied_labels[profile]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_10_explicit_mapping_and_conflicting_orders',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_11_unordered_canonical_union_permutation_invariant[labels0]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_11_unordered_canonical_union_permutation_invariant[labels1]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_11_unordered_canonical_union_permutation_invariant[labels2]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_11_unordered_canonical_union_permutation_invariant[labels3]',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_16_backward_compatible_legacy_merge_exact_order',
            'test_phase_13_82_s8_partition_preserve.py::test_s8_17_unordered_numeric_values_are_numeric_sorted',
        ],
    },

    # PHASE_13_82_DF S9 slice 0: merge_exact honours analyst-declared category
    # order the same way preserve_partitions does (closes review condition S8 C-1).
    {
        "id": "STATS.s9_merge_exact_declared_category_order",
        "name": "merge_exact refuses conflicting analyst-declared category orders, keeps an identical declared order with exact pooled sums, and leaves the undeclared input-order union unchanged (S9 slice 0)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_s9_merge_exact_declared_order_red.py::test_S9_01_merge_exact_refuses_reversed_declared_orders',
            'test_phase_13_82_s9_merge_exact_declared_order_red.py::test_S9_02_merge_exact_refuses_partial_declared_orders',
            'test_phase_13_82_s9_merge_exact_declared_order_red.py::test_S9_03_merge_exact_keeps_identical_declared_order_and_sums',
            'test_phase_13_82_s9_merge_exact_declared_order_red.py::test_S9_04_merge_exact_undeclared_order_is_unchanged_legacy_union',
            'test_phase_13_82_s9_merge_exact_declared_order_red.py::test_S9_05_merge_exact_and_preserve_partitions_agree_on_refusal',
        ],
    },

    # PHASE_13_82_DF S9 slice 1: stored retained-state data is checked on load
    # (leaf order declaration; type-sensitive partitioned axes).
    {
        "id": "STATS.s9_payload_integrity_on_load",
        "name": "Stored retained states are checked on load: a leaf category axis must carry no order keys or exactly ordered=True with order_origin='explicit', stored row labels must match a declared label in value and type, and stored partitioned axes must match the rebuilt state in value and JSON type (S9 slice 1)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_01_leaf_payload_with_invalid_order_declaration_is_refused[ordered-int-1]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_01_leaf_payload_with_invalid_order_declaration_is_refused[ordered-string]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_01_leaf_payload_with_invalid_order_declaration_is_refused[ordered-without-origin]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_01_leaf_payload_with_invalid_order_declaration_is_refused[ordered-canonical-origin]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_01_leaf_payload_with_invalid_order_declaration_is_refused[origin-without-ordered]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_01_leaf_payload_with_invalid_order_declaration_is_refused[ordered-false]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_01_leaf_payload_with_invalid_order_declaration_is_refused[ordered-false-canonical]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_02_direct_construction_with_invalid_order_declaration_is_refused',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_03_stored_ordered_1_no_longer_bypasses_merge_exact_guard',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_04_valid_leaf_payloads_still_round_trip[undeclared]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_04_valid_leaf_payloads_still_round_trip[declared]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_05_outer_axis_label_type_change_is_refused[bool]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_05_outer_axis_label_type_change_is_refused[float]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_06_outer_axis_flag_or_edge_type_change_is_refused[declared-axis-ordered-1]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_06_outer_axis_flag_or_edge_type_change_is_refused[partition-axis-ordered-0]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_06_outer_axis_flag_or_edge_type_change_is_refused[x-edges-as-integers]',
            'test_phase_13_82_s9_payload_integrity_red.py::test_S9P_07_untampered_preserved_state_round_trips_and_signed_zero_is_normalised',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_01_integer_row_label_under_decimal_axis_is_refused[int-after-float]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_01_integer_row_label_under_decimal_axis_is_refused[int-before-float]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_01_integer_row_label_under_decimal_axis_is_refused[int-among-floats]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_02_labels_already_refused_stay_refused[all-int-under-decimal]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_02_labels_already_refused_stay_refused[decimal-under-int]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_02_labels_already_refused_stay_refused[bool-under-decimal]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_02_labels_already_refused_stay_refused[bool-under-int]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_02_labels_already_refused_stay_refused[int-under-string]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_02b_stored_negative_zero_row_label_still_reads_as_zero',
        ],
    },

    # PHASE_13_82_DF S9 slice 1 (S8 note N-2): constructing a node never
    # modifies the caller's own axes dict or state table.
    {
        "id": "STATS.s9_node_construction_leaves_inputs_unchanged",
        "name": "Constructing a StatisticalNode normalises -0.0 labels on its own copies; the caller's axes dict and state table are left unchanged (S9 slice 1)",
        "category": "STATS",
        "tests": [
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_03_direct_construction_leaves_caller_objects_unchanged[axes]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_03_direct_construction_leaves_caller_objects_unchanged[state]',
            'test_phase_13_82_s9_record_type_and_input_copy_red.py::test_S9R_04_node_still_normalises_its_own_copies',
        ],
    },

    {
        "id": "FACET.singleton_list_equals_string",
        "name": "facet_by=['col'] means exactly facet_by='col', including expression-vector profiles (PHASE_13_106 C4)",
        "category": "FACET",
        "tests": [
            'test_phase_13_106_s0_red.py::test_C4_01_singleton_list_equals_string_facet[bins-int]',
            'test_phase_13_106_s0_red.py::test_C4_01_singleton_list_equals_string_facet[bins-list]',
            'test_phase_13_106_s0_red.py::test_C4_02_two_column_list_keeps_two_dimensional_path',
            'test_phase_13_106_s0_red.py::test_C4_03_three_column_list_still_refused',
            'test_phase_13_106_s0_red.py::test_C4_04_scalar_singleton_list_already_equals_string[profile-y0:x]',
            'test_phase_13_106_s0_red.py::test_C4_04_scalar_singleton_list_already_equals_string[hist-y0]',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_06_c4_singleton_list_with_quantile_facet_equals_string[count]',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_06_c4_singleton_list_with_quantile_facet_equals_string[cut-points]',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_07_empty_facet_list_clear_error_before_any_figure[[y0,y1]:x-profile]',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_07_empty_facet_list_clear_error_before_any_figure[y0:x-profile]',
            'test_phase_13_106_s8_c1_numeric_oracle.py::test_S8_07_empty_facet_list_clear_error_before_any_figure[y0:x-hist2d+profile]',
        ],
    },
    {
        "id": "COMPAT.phase_13_106_deferred_refusals",
        "name": "Architect-deferred PHASE_13_106 cases stay refused (hist normalize x facet/group; scatter vector x facet); histogram vector x facet unchanged",
        "category": "COMPAT",
        "tests": [
            'test_phase_13_106_s0_red.py::test_C2_deferred_hist_normalize_with_facet_or_group_stays_refused',
            'test_phase_13_106_s0_red.py::test_C3_deferred_scatter_vector_facet_stays_refused',
            'test_phase_13_106_s0_red.py::test_C3_histogram_vector_facet_still_supported',
        ],
    },    {
        "id": "FACET.shared_presentation_measured_geometry",
        "name": "2x2 vector-profile facet with shared legend/labels, outer headings, explicit margins/spacing: renderer-measured, no overlap, inside Figure (PHASE_13_106 C5)",
        "category": "FACET",
        "tests": [
            'test_phase_13_106_s9_c5_shared_presentation.py::test_S9_01_c5_elements_present_once',
            'test_phase_13_106_s9_c5_shared_presentation.py::test_S9_02_c5_no_overlap_nothing_outside_no_warning',
            'test_phase_13_106_s9_c5_shared_presentation.py::test_S9_03_control_too_small_margins_detected[top]',
            'test_phase_13_106_s9_c5_shared_presentation.py::test_S9_03_control_too_small_margins_detected[left]',
            'test_phase_13_106_s9_c5_shared_presentation.py::test_S9_03_control_too_small_margins_detected[bottom]',
            'test_phase_13_106_s9_c5_shared_presentation.py::test_S9_04_control_zero_spacing_overlap_detected',
            'test_phase_13_106_s9_c5_shared_presentation.py::test_S9_05_adf_public_path_same_geometry',
        ],
    },
    {
        "id": "FACET.default_shared_axis_titles",
        "name": "faceted profile and hist2d+profile: one Figure X/Y title by default when every cell renders the same label (alias titles kept, multi-line titles kept whole, v0.2); explicit True/False/str win; 1 cell and non-profile facets unchanged (PHASE_13_108 D108-A/C)",
        "category": "FACET",
        "tests": [
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A01_scalar_1d_shared_alias_titles[discrete]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A01_scalar_1d_shared_alias_titles[band]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A01_scalar_1d_shared_alias_titles[no-quantiles]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A02_scalar_2d_shared_alias_titles',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A03_vector_1d_shared_titles_are_the_rendered_labels',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A04_facet_by_vector_shares_x_only',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A05_overlay_shared_alias_titles',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A06_overlay_explicit_true_keeps_alias_y_title',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_A07_grouped_profile_shares_titles',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_G01_long_expression_3x2_default_no_overlap[profile]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_G01_long_expression_3x2_default_no_overlap[hist2d+profile]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_01_single_cell_keeps_cell_titles',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_02_explicit_false_keeps_cell_titles',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_03_explicit_strings_win',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_07_phase_13_94_vector_2d_route_keeps_its_defaults',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_08_non_profile_facets_share_titles_without_default_legend[hist-y0]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_08_non_profile_facets_share_titles_without_default_legend[hist2d-y0:x]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_08_non_profile_facets_share_titles_without_default_legend[scatter-y0:x]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_09_presentation_never_changes_statistics[profile]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_09_presentation_never_changes_statistics[hist2d+profile]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_M01_multiline_ylabel_kept_whole',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_M02_multiline_alias_titles_kept_whole',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_M03_shared_true_keeps_multiline',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_M04_single_line_and_row_identity',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_M05_explicit_shared_title_wins',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_M06_shared_false_keeps_cell_labels',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_M07_outer_headings_multiline',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_M08_vector_shared_title_is_the_cell_label',
        ],
    },
    {
        "id": "FACET.default_shared_legend",
        "name": "faceted profile and hist2d+profile: one Figure legend replaces identical per-cell legends by default and keeps every identity they named (group names next to quantile levels; a global group legend also names the drawn levels, v0.2); never added in band mode; facet-local group intervals keep per-cell legends; overlay legend= modes (PHASE_13_108 D108-B/C)",
        "category": "FACET",
        "tests": [
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_B01_discrete_quantiles_one_figure_legend[profile]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_B01_discrete_quantiles_one_figure_legend[hist2d+profile]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_B02_scalar_2d_one_figure_legend',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_B03_vector_1d_one_figure_legend_of_expressions',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_B04_facet_by_vector_one_quantile_legend',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_B05_categorical_groups_one_figure_legend',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_C01_overlay_explicit_shared_legend_accepted[shared]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_C01_overlay_explicit_shared_legend_accepted[dict-ncol2]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_C02_overlay_explicit_per_cell_modes[all]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_C02_overlay_explicit_per_cell_modes[none]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_C02_overlay_explicit_per_cell_modes[False]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_04_explicit_all_keeps_per_cell_legends',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_05_band_mode_adds_no_legend',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_06_facet_local_group_intervals_keep_per_cell_legends[bins]',
            'test_phase_13_108_s0_facet_default_style_red.py::test_CTL_06_facet_local_group_intervals_keep_per_cell_legends[quantiles]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_B01_grouped_discrete_quantiles_keep_group_names[default-1d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_B01_grouped_discrete_quantiles_keep_group_names[default-2d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_B01_grouped_discrete_quantiles_keep_group_names[shared-1d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_B01_grouped_discrete_quantiles_keep_group_names[shared-2d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_B02_global_group_legend_names_quantile_levels[discrete-groups]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_B02_global_group_legend_names_quantile_levels[global-bins]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_B03_global_group_legend_without_quantiles_unchanged',
        ],
    },
    {
        "id": "PROFILE.quantile_label_precision",
        "name": "quantile labels keep their identity: 0.101 -> 'q=10.1%', different levels never share a name (digits added only where needed, also in the auto title), 'median' only for exactly 0.5, the shared legend matches lines by numeric level; round levels unchanged (PHASE_13_108 D108-D, v0.2)",
        "category": "PROFILE",
        "tests": [
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_D01_unfaceted_labels_keep_precision',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_D02_shared_legend_never_merges_close_levels',
            'test_phase_13_108_s0_facet_default_style_red.py::test_RED_D03_overlay_in_panel_tags_keep_precision',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q01_close_levels_keep_separate_legend_entries[facet-1d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q01_close_levels_keep_separate_legend_entries[facet-1d-grouped-global]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q01_close_levels_keep_separate_legend_entries[facet-1d-vector]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q01_close_levels_keep_separate_legend_entries[facet-2d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q01_close_levels_keep_separate_legend_entries[overlay-facet-1d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q01_close_levels_keep_separate_legend_entries[single]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q02_near_median_level_is_not_called_median[single]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q02_near_median_level_is_not_called_median[facet-1d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q02_near_median_level_is_not_called_median[facet-2d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q02_near_median_level_is_not_called_median[overlay-facet-1d]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q03_near_median_triple_is_not_a_band',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q04_auto_title_keeps_close_levels_apart',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_Q05_tied_curves_still_two_entries',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_Q06_on_line_tags_match_legend_names',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_UNIT_Q07_formatter_short_where_unambiguous[round]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_UNIT_Q07_formatter_short_where_unambiguous[close-pair]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_UNIT_Q07_formatter_short_where_unambiguous[six-digits]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_UNIT_Q07_formatter_short_where_unambiguous[extremes]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_Q08_round_levels_unchanged_and_exact_median',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_Q09_same_level_in_every_cell_is_one_entry',
        ],
    },
    {
        "id": "FACET.default_presentation_fits_figure",
        "name": "default facet presentation fits its Figure: automatic shared titles and suptitle wrapped/shrunk to their span (every character kept, explicit strings unchanged and warned), colorbars bound the legend; measured per element for 1x2, 1x3, 2x2, 2x3 and 2-D layouts (PHASE_13_108 S2)",
        "category": "FACET",
        "tests": [
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[overlay-1x2]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[overlay-1x3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[overlay-2x2]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[overlay-2x3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[profile-1x3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[profile-2d-3x3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[profile-2d-6x2]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_01_default_layout_fits_and_nothing_overlaps[profile-2x3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_02_figure_legend_above_every_colorbar[overlay-1x2]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_02_figure_legend_above_every_colorbar[overlay-1x3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_02_figure_legend_above_every_colorbar[overlay-2x2]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_02_figure_legend_above_every_colorbar[overlay-2x3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_03_automatic_y_title_keeps_every_character',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_04_explicit_title_is_never_changed_but_warned',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_05_wrap_keeps_text_and_breaks_at_operators[expression-2]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_05_wrap_keeps_text_and_breaks_at_operators[expression-3]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_05_wrap_keeps_text_and_breaks_at_operators[title-2]',
            'test_phase_13_108_s2_figure_geometry.py::test_S2_06_mathtext_is_never_wrapped',
        ],
    },
    {
        "id": "FACET.numeric_bin_names_distinct",
        "name": "numeric group/facet bins (group_by_bins/quantiles, facet_by_bins/quantiles, global scope) always get distinct names: today's short names kept, more decimals only where two bins would share a name, so bins are never merged and global scope no longer refuses; each group/facet holds exactly the raw rows of its pd.cut/pd.qcut interval, with matching statistics (PHASE_13_108 v0.2, AD-5/13.108.DF, S4 oracle)",
        "category": "FACET",
        "tests": [
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_I01_narrow_bins_are_never_merged[facet-bins]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_I01_narrow_bins_are_never_merged[facet-group-bins]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_I01_narrow_bins_are_never_merged[facet-quantiles]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_I01_narrow_bins_are_never_merged[group-bins]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_I01_narrow_bins_are_never_merged[group-bins-facet]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_I01_narrow_bins_are_never_merged[group-quantiles]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_RED_I01_narrow_bins_are_never_merged[group-quantiles-global]',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_UNIT_I02_unambiguous_bin_names_unchanged',
            'test_phase_13_108_s3_v02_numeric_identity_and_labels.py::test_CTL_I03_group_names_unchanged_on_normal_data',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_01_group_by_unfaceted[bins-narrow]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_01_group_by_unfaceted[bins-normal]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_01_group_by_unfaceted[quantiles-narrow]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_01_group_by_unfaceted[quantiles-normal]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_02_group_by_facet_local[narrow]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_02_group_by_facet_local[normal]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_03_group_by_global[narrow]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_03_group_by_global[normal]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_04_facet_by_numeric_bins[bins-narrow]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_04_facet_by_numeric_bins[bins-normal]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_04_facet_by_numeric_bins[quantiles-narrow]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_04_facet_by_numeric_bins[quantiles-normal]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_05_facet_by_group_by_bins[narrow]',
            'test_phase_13_108_s4_bin_membership_oracle.py::test_S4_05_facet_by_group_by_bins[normal]',
        ],
    },
    {
        "id": "HIST.quantile_markers",
        "name": "hist quantiles=: one vertical line per level for every drawn histogram curve (all 26 routes: single, 1-D/2-D/3-D/binned facets, groups incl. stacked and group x facet, expression and selection vectors, weights, same, cumulative, errors, fit, normalize overlay, datetime), computed from all selected finite values regardless of range=/bins=; distinct names, exact median; stats['hist_quantiles'] (PHASE_13_107_DF D107-2/3/4/6/7)",
        "category": "HIST",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[cumulative]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[facet-1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[facet-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[facet-3d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[facet-binned]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[facet-by-vector]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[facet-weights]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[fit]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[group]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[group-binned]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[group-weights]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[group-x-facet]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[hist-errors]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[legacy-facet]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[normalize-ratio]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[same]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[selection-vector]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[selection-vector-x-facet]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[single]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[stacked]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[time-auto]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[time-format]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[vector]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[vector-x-facet]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[weights-vector]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[weights-w1]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[weights-w2]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[time-epoch-group]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q01_every_route_draws_correct_markers_per_curve[time-group]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q02_quantiles_use_all_values_not_the_shown_range[range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q02_quantiles_use_all_values_not_the_shown_range[edges]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q02_quantiles_use_all_values_not_the_shown_range[range-density]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q02_quantiles_use_all_values_not_the_shown_range[bins-probability]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q03_markers_never_change_the_axis_limits',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q04_names_identity_and_median',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q05_one_legend_entry_per_level_for_several_curves',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q06_repeated_level_drawn_once',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q07_display_normalization_never_weights_the_quantiles[None]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q07_display_normalization_never_weights_the_quantiles[probability]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q07_display_normalization_never_weights_the_quantiles[density]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[bool]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[nan]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[above-1]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[empty]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[string]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[method-no-weights]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[unknown-method]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[method-no-quantiles]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[negative-weights]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_Q10_hist_without_quantiles_unchanged',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[unknown-text]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q09_refusals_before_any_figure[text-no-quantiles]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E03_any_number_of_levels[66]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E03_any_number_of_levels[100]',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E03a_64_levels_unchanged',
        ],
    },
    {
        "id": "HIST.weighted_quantiles",
        "name": "hist quantiles with physical weights: W1 inverted_cdf (default) and W2 linear (equal to NumPy linear for equal weights); scale and row-order invariant; zero-mass curves undefined; negative weights refused (PHASE_13_107_DF D107-5)",
        "category": "HIST",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Q08_zero_mass_curve_has_no_quantiles',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case0]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case1]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case2]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case3]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case4]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case5]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case6]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case7]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q11_truth_table[case8]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_UNIT_Q12_invariants',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E01_w1_exact_first_crossing[just-above-decimal-step]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E01_w1_exact_first_crossing[just-above-half]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E01_w1_exact_first_crossing[tiny-tail-q1]',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E01a_w1_unchanged_cases[decimal-on-step]',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E01a_w1_unchanged_cases[exactly-half]',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E01a_w1_unchanged_cases[zero-weight-first]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E01b_w1_equals_exact_reference_on_and_next_to_steps',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E01c_w1_equals_numpy_weighted_inverted_cdf',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E04_negative_weight_in_a_row_not_sampled',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E04b_negative_weight_in_a_row_not_drawn[outside-every-branch]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E04b_negative_weight_in_a_row_not_drawn[missing-x]',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E04c_negative_weight_in_a_drawn_row_is_refused_before_figure',
        ],
    },
    {
        "id": "HIST.normalization_consistency",
        "name": "histogram normalization has one owner: density has unit area over the shown bins and error bars/bin data sit on the bars (single, weights, facets, groups via norm= or hist_norm=, unequal edges); grouped norm='probability' honoured; weighted probability error bars match (PHASE_13_107_DF S1 N1-N5)",
        "category": "HIST",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N1-edges]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N1-facet-range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N1-range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N1-weights-range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N2-group-hist-norm-edges]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N2-group-hist-norm-range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N3-group-norm]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N01_density_unit_area_and_error_bars_on_bars[N3-group-norm-range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N02_probability_error_bars_on_bars[N4-group-norm]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N02_probability_error_bars_on_bars[N4-group-norm-range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N02_probability_error_bars_on_bars[N5-weights]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N02_probability_error_bars_on_bars[N5-weights-range]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_N03_density_heights_equal_numpy_in_range',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_N04_already_consistent_routes_unchanged[probability]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_N04_already_consistent_routes_unchanged[count]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_N04_already_consistent_routes_unchanged[group-hist-norm-prob]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_N04_already_consistent_routes_unchanged[density-full]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E02_stacked_normalized_layers[hist_norm-density]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E02_stacked_normalized_layers[hist_norm-probability]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E02_stacked_normalized_layers[hist_norm-wins]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E02_stacked_normalized_layers[norm-probability]',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E02b_stacked_density_and_counts_unchanged[norm-density]',
            'test_phase_13_107_s2e_review_fixes.py::test_CTL_E02b_stacked_density_and_counts_unchanged[count]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E05_weighted_probability_is_the_share_of_the_total_weight[full]',
            'test_phase_13_107_s2e_review_fixes.py::test_RED_E05_weighted_probability_is_the_share_of_the_total_weight[range]',
        ],
    },
    {
        "id": "HIST.datetime_without_time_format",
        "name": "a datetime column histogram without time_format uses the automatic date axis instead of failing; grouped time histograms bin their groups in the same date coordinates (PHASE_13_107_DF D-8)",
        "category": "HIST",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_D08_datetime_without_time_format_draws',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_D09_grouped_time_bars_inside_the_date_axis[datetime]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_D09_grouped_time_bars_inside_the_date_axis[epoch-time-format]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_D09_grouped_time_bars_inside_the_date_axis[stacked]',
        ],
    },
    {
        "id": "FACET.3d_finite_shared_range",
        "name": "3-D facet Figures (hist, scatter, profile) compute the shared X range from finite values; one infinite value no longer makes the range infinite (PHASE_13_107_DF)",
        "category": "FACET",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_F01_3d_facets_ignore_infinite_values_in_the_shared_range[hist-x]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_F01_3d_facets_ignore_infinite_values_in_the_shared_range[scatter-y:x]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_F01_3d_facets_ignore_infinite_values_in_the_shared_range[profile-y:x]',
        ],
    },
    {
        "id": "HIST.quantile_marker_default_legend",
        "name": "faceted histograms with quantile markers: identical cell legends become one Figure legend by default, composed and placed by the facet coordinator (1-D/2-D/3-D/binned/vector facets, vector x facet, legacy facet, weights, group x facet 1-D/2-D); groups listed before levels; explicit legend=/show_legend=, differing cell legends, single axes and ax=/same= cell calls keep their legends (PHASE_13_107_DF D-10)",
        "category": "HIST",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[facet-1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[facet-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[facet-3d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[facet-binned]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[facet-vector]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[facet-weights]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[group-x-facet]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[legacy-facet]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L02_grouped_legend_lists_groups_before_levels',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L03_where_the_default_does_not_apply[legend-all]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L03_where_the_default_does_not_apply[show-legend-false]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L03_where_the_default_does_not_apply[differing-cells]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L03_where_the_default_does_not_apply[single]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L03_where_the_default_does_not_apply[cell-calls-with-ax]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_L04_without_quantiles_legends_unchanged[1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_L04_without_quantiles_legends_unchanged[2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[group-x-facet-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L01_faceted_markers_share_one_figure_legend[vector-x-facet]',
        ],
    },
    {
        "id": "HIST.ytitle_names_drawn_normalization",
        "name": "histogram Y title names the normalization the bars use: grouped hist_norm= (which wins over norm=) and the top panel of normalize= say Density/Probability instead of Count (PHASE_13_107_DF D-9 category)",
        "category": "HIST",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Y01_y_title_names_the_drawn_normalization[grouped-hist-norm-density]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Y01_y_title_names_the_drawn_normalization[grouped-hist-norm-probability]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Y01_y_title_names_the_drawn_normalization[hist-norm-wins]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Y01_y_title_names_the_drawn_normalization[normalize-top-density]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_Y01_y_title_names_the_drawn_normalization[normalize-top-probability]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_Y02_y_titles_already_right[count]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_Y02_y_titles_already_right[density]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_Y02_y_titles_already_right[probability]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_Y02_y_titles_already_right[grouped-count]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_Y02_y_titles_already_right[grouped-norm-density]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_Y02_y_titles_already_right[normalize-top-count]',
        ],
    },
    {
        "id": "FACET.hist_legend_owner_and_3d_modes",
        "name": "the facet coordinator owns the Figure legend of faceted histograms (as for profiles): legend='shared' is composed from all cells and placed above the grid without covering any cell, and repeated axis titles become one Figure title so long X titles do not overlap; legend modes apply to every page of a 3-D facet request for hist, profile and scatter (before: legend over the bottom row, first cell only, AttributeError on 3-D) (PHASE_13_107_DF)",
        "category": "FACET",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L04_figure_legend_covers_no_cell[default-1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L04_figure_legend_covers_no_cell[default-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L04_figure_legend_covers_no_cell[default-3d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L04_figure_legend_covers_no_cell[default-group-x-facet]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L04_figure_legend_covers_no_cell[explicit-shared-1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L04_figure_legend_covers_no_cell[explicit-shared-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L05_explicit_shared_names_every_group_of_every_cell',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L06_3d_facets_honour_every_legend_mode[shared-1-0]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L06_3d_facets_honour_every_legend_mode[none-0-0]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L06_3d_facets_honour_every_legend_mode[first-0-1]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L07_3d_legend_modes_profile_and_scatter[profile-shared-1-0]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L07_3d_legend_modes_profile_and_scatter[profile-none-0-0]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L07_3d_legend_modes_profile_and_scatter[profile-first-0-1]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L07_3d_legend_modes_profile_and_scatter[scatter-shared-1-0]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L07_3d_legend_modes_profile_and_scatter[scatter-none-0-0]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L07_3d_legend_modes_profile_and_scatter[scatter-first-0-1]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L08_shared_histogram_presentation_has_one_x_title[1d-default]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L08_shared_histogram_presentation_has_one_x_title[2d-default]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L08_shared_histogram_presentation_has_one_x_title[group-x-facet-text]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L08_shared_histogram_presentation_has_one_x_title[1d-explicit-shared]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_L09_histogram_facets_without_legend_share_titles_too',
        ],
    },
    {
        "id": "HIST.quantile_text",
        "name": "hist quantile_text='level'|'value'|'both': one text per drawn quantile line in the curve colour (dates on a time axis; none for levels outside the shown range; curves on one axis alternate sides); default no text (PHASE_13_107_DF)",
        "category": "HIST",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[single-level]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[single-value]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[single-both]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[group-level]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[group-value]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[group-both]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[facet-1d-level]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[facet-1d-value]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[facet-1d-both]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[facet-by-vector-level]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[facet-by-vector-value]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[facet-by-vector-both]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[weights-w2-level]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[weights-w2-value]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T01_one_text_per_drawn_line[weights-w2-both]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T02_value_text_on_a_time_axis_is_a_date',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T03_no_text_for_a_level_outside_the_shown_range',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T04_texts_of_two_curves_on_one_axis_take_opposite_sides',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_T05_default_draws_no_text',
        ],
    },
    {
        "id": "FACET.default_shared_axis_titles_all_kinds",
        "name": "every faceted plot kind (hist, hist2d, scatter as well as profile; 1-D, 2-D, 3-D) shows one Figure X/Y title instead of identical cell titles by default (D108-A rule); 2-D row identity moves to row headings; explicit shared_xlabel=/shared_ylabel= win; no default legend added for these kinds (PHASE_13_107_DF AD-6)",
        "category": "FACET",
        "tests": [
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[hist-x-Count-1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[hist-x-Count-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[hist-x-Count-3d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[hist2d-y:x-y-1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[hist2d-y:x-y-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[hist2d-y:x-y-3d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[scatter-y:x-y-1d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[scatter-y:x-y-2d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_RED_A01_every_faceted_kind_shares_identical_axis_titles[scatter-y:x-y-3d]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_A02_explicit_false_keeps_cell_titles[1d-hist-x]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_A02_explicit_false_keeps_cell_titles[1d-scatter-y:x]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_A02_explicit_false_keeps_cell_titles[2d-hist-x]',
            'test_phase_13_107_s2_hist_quantiles_and_density.py::test_CTL_A02_explicit_false_keeps_cell_titles[2d-scatter-y:x]',
        ],
    },
    # PHASE_13_111_DF: one identity (colour and name) per curve; explicit band and
    # central='both' checks; grey quantile-level legend samples.
    {
        "id": "CHANNEL.identity_colour_resolved_before_draw",
        "name": "every curve of a profile or histogram, the first one included, gets its colour before it is drawn; its quantile lines, quantile labels, fit line and median line take that colour; palette order on fresh axes; a caller's axes with lines continues that axes' cycle (PHASE_13_111_DF AD-1/AD-2/AD-3)",
        "category": "CHANNEL",
        "tests": [
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S1_vector_discrete_quantiles_unfaceted[3]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S1_vector_discrete_quantiles_unfaceted[4]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S1_vector_discrete_quantiles_2level_facets_shared_legend',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S1_selection_branches_discrete_quantiles',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S1_single_curve_discrete_quantiles',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S1_same_true_chain_profile_quantiles',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S1_through_aliasdataframe_draw',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S2_central_none',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S9_central_both',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_D2_S3_profile_single_curve_fit',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_D2_S4_hist_single_curve_fit',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S4_hist_vector_fit',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S6_profile_one_level_facet_order',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S6_hist_one_level_facet_order',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S10_caller_axes_with_user_line',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_auto_band_vector',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_nested_band_vector',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_error_bars_vector',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_group_by_complete_cells_quantiles',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_group_scope_global_missing_group',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_hist_vector_quantile_marker_colours',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_scatter_vector',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_profile_vector_fit',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_two_level_facet_vector_order',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_explicit_colour_profile_method_wins',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_valid_symmetric_triple_band_values',
            'test_phase_13_111_s0_identity_colour_red.py::test_CTL_numbers_vector_quantile_lines_equal_numpy',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_central_median_vector_discrete_quantiles',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_three_level_facets_single_curve_discrete_quantiles',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_custom_palette_order_and_children',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_draw_batch_vector_discrete_quantiles',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_CTL_explicit_colour_draw_vector_profile_method',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_NEG_first_curve_without_resolution_fails_the_rule',
        ],
    },
    {
        "id": "CHANNEL.identity_colour_stable_across_cells",
        "name": "a categorical group (and every curve) keeps its colour in every facet cell, also where another group is missing; group intervals computed per cell keep per-cell colours (PHASE_13_111_DF AD-1, S-8)",
        "category": "CHANNEL",
        "tests": [
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S8_missing_group_one_level_facet_legend',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S8_missing_group_two_level_facet_stable_colours',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_three_level_facets_group_missing_from_cells',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_hist_group_missing_from_cell_keeps_colours[1]',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_hist_group_missing_from_cell_keeps_colours[2]',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_CTL_per_cell_group_intervals_keep_per_cell_colours',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_NEG_cell_order_without_identity_list_fails_the_rule',
        ],
    },
    {
        "id": "SAME.first_call_artist_identity",
        "name": "the legend name of the first call of a same=True chain (or of the first curve of a vector) is attached to that call's own artist, never to another curve's line (PHASE_13_111_DF AD-6)",
        "category": "SAME",
        "tests": [
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S5_hist_vector_quantiles_legend_names',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S5_same_true_chain_hist_quantiles_legend_names',
            'test_phase_13_111_s1_identity_colour_extensions.py::test_RED_same_true_chain_profile_names_on_own_curves',
        ],
    },
    {
        "id": "QUANTILE.band_explicit_validation",
        "name": "quantile_mode='band' accepts exactly three symmetric levels [q, 0.5, 1-q]; other lists are refused before any Figure on every profile and overlay route, with the alternatives named (PHASE_13_111_DF AD-4)",
        "category": "QUANTILE",
        "tests": [
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S7_five_levels_band_is_refused[profile]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_S7_five_levels_band_is_refused[hist2d+profile]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_D4_S7_two_levels_band_refused_or_outer_pair[profile-None]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_D4_S7_two_levels_band_refused_or_outer_pair[profile-1]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_D4_S7_two_levels_band_refused_or_outer_pair[profile-2]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_D4_S7_two_levels_band_refused_or_outer_pair[hist2d+profile-None]',
            'test_phase_13_111_s0_identity_colour_red.py::test_RED_D4_S7_two_levels_band_refused_or_outer_pair[hist2d+profile-1]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_profile_method_refuses_non_triple_band[pair]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_profile_method_refuses_non_triple_band[asym-triple]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_profile_method_refuses_non_triple_band[five]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_profile_method_refuses_non_triple_band[one]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_low_level_draw_profile_refuses_non_triple_band[pair]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_low_level_draw_profile_refuses_non_triple_band[asym-triple]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_low_level_draw_profile_refuses_non_triple_band[five]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_overlay_layers_refuse_non_triple_band[pair]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_overlay_layers_refuse_non_triple_band[asym-triple]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_overlay_layers_refuse_non_triple_band[five]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D4_message_names_the_alternatives',
            'test_phase_13_111_s2_band_both_legend.py::test_CTL_D4_symmetric_triple_band_drawn_on_every_route[profile]',
            'test_phase_13_111_s2_band_both_legend.py::test_CTL_D4_symmetric_triple_band_drawn_on_every_route[facet1]',
            'test_phase_13_111_s2_band_both_legend.py::test_CTL_D4_symmetric_triple_band_drawn_on_every_route[facet2]',
            'test_phase_13_111_s2_band_both_legend.py::test_CTL_D4_symmetric_triple_band_drawn_on_every_route[overlay]',
            'test_phase_13_111_s2_band_both_legend.py::test_CTL_D4_symmetric_triple_band_drawn_on_every_route[overlay-facet]',
            'test_phase_13_111_s2_band_both_legend.py::test_CTL_D4_symmetric_triple_band_values',
        ],
    },
    {
        "id": "QUANTILE.central_both_discrete_refusal",
        "name": "central='both' with discrete quantile lines is refused before any Figure (its dashed median line would equal a quantile level); with a band or error bars it is drawn (PHASE_13_111_DF AD-7)",
        "category": "QUANTILE",
        "tests": [
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D7_central_both_with_discrete_quantiles_refused[single-3]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D7_central_both_with_discrete_quantiles_refused[single-2]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D7_central_both_with_discrete_quantiles_refused[vector-3]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D7_central_both_with_discrete_quantiles_refused[explicit-discrete]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D7_faceted_central_both_with_discrete_quantiles_refused',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_S9_D7_central_both_with_error_bars_or_band_in_curve_colours[error-bars]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_S9_D7_central_both_with_error_bars_or_band_in_curve_colours[band]',
        ],
    },
    {
        "id": "LEGEND.quantile_level_neutral_sample",
        "name": "a quantile level drawn by two or more curves appears once in the legend, in its line style, in neutral grey; a single curve keeps its colour; curve and group entries stay real artists (PHASE_13_111_DF AD-8, amends the PHASE_13_99 legend rule)",
        "category": "LEGEND",
        "tests": [
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D1_shared_levels_shown_once_in_grey[unfaceted]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D1_shared_levels_shown_once_in_grey[facet1]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D1_shared_levels_shown_once_in_grey[facet2]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D1_shared_levels_shown_once_in_grey[selection]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D1_shared_levels_shown_once_in_grey[same-chain]',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_D1_histogram_vector_quantile_markers_grey',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_S1_D1_single_curve_levels_keep_the_curve_colour',
            'test_phase_13_111_s2_band_both_legend.py::test_RED_S1_D1_curve_entries_stay_real_colours',
        ],
    },
    {
        "id": "SAME.identity_across_drawers",
        "name": "a same=True chain keeps one colour and one legend name per curve when every call uses a new drawer, as AliasDataFrame.draw does; the chain state lives on the axes (PHASE_13_112_DF F-1)",
        "category": "SAME",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F1_fresh_drawer_chain_colours_and_names[2]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F1_fresh_drawer_chain_colours_and_names[3]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F1_fresh_drawer_chain_colours_and_names[4]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F1_adf_draw_chain',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F1_user_line_then_fresh_chain',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F1_one_drawer_chain',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F1_cleared_axes_restart_at_first_colour',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F1_explicit_colour_wins_in_chain',
        ],
    },
    {
        "id": "LEGEND.group_title_channel_variable",
        "name": "every group_by legend names the style channel, the grouping variable and its bins ('Colors: p (5 bins)'); a title the user gives, also with legend mode 'all', is kept (PHASE_13_112_DF F-6, F-8, D-2)",
        "category": "LEGEND",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F6_group_legend_title_names_the_variable[1d-categorical]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F6_group_legend_title_names_the_variable[1d-global-default]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F6_group_legend_title_names_the_variable[hist-1d-categorical]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F6_group_legend_title_names_the_variable[hist-binned]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F6_group_legend_title_names_the_variable[reported-call]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F6_group_legend_title_names_the_variable[unfaceted-binned]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F6_group_legend_title_names_the_variable[unfaceted-categorical]',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F6_2d_global_route_already_has_the_title',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F6_no_group_no_colour_title',
            'test_phase_13_112_s0_legend_label_red.py::test_S2_F12_global_group_legend_title_uses_the_alias_title[1d-global]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2_F12_global_group_legend_title_uses_the_alias_title[2d-global]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F8_user_legend_title_kept',
        ],
    },
    {
        "id": "TITLE.vector_ylabel_user_and_truncation",
        "name": "a vector profile keeps a user ylabel=, and its automatic Y title writes '(+n more)' only for names really left out (PHASE_13_112_DF O-5/13.108, F-2)",
        "category": "TITLE",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_O5_user_ylabel_wins_for_vector_profile',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_O5_user_ylabel_scalar_profile',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F2_no_zero_or_negative_more_count[2]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F2_no_zero_or_negative_more_count[3]',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F2_four_long_names_say_one_more',
        ],
    },
    {
        "id": "LEGEND.interval_display_closure",
        "name": "profile group legends show binned groups as '(a, b]' (right-closed pd.cut/qcut bins) while the stored group keys stay 'a-b'; facet titles keep the PHASE_13_97 default (PHASE_13_112_DF F-7, D-3 option b)",
        "category": "LEGEND",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F7_profile_group_legend_shows_closure',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F7_global_group_legend_shows_closure',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F7_group_keys_in_stats_unchanged',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F7_facet_titles_keep_the_13_97_default',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F7_histogram_group_legend_already_closed_form',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2_global_binned_group_no_unknown_keyword_warning',
        ],
    },
    {
        "id": "LEGEND.shared_exact_identity_or_refusal",
        "name": "legend='shared' with binned groups gets one set of intervals for the whole Figure: bins given as a count on a profile with 1-2 facet levels are computed globally, explicit edges are allowed, every other per-cell request (explicit group_by_scope='facet', histograms, 3 facet levels, top_k) is refused before any Figure is created; a post-draw safety check compares the recorded edges cell by cell and layer by layer (PHASE_13_112_DF F-5, Architect decision 1, AD-3/13.112.DF)",
        "category": "LEGEND",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F5_identical_cells_give_one_top_legend',
            'test_phase_13_113_legend_truth_followup.py::test_LOCK_F112_04_explicit_global_refused_before_any_figure[hist-bins]',
            'test_phase_13_113_legend_truth_followup.py::test_LOCK_F112_04_explicit_global_refused_before_any_figure[hist-quantiles]',
            'test_phase_13_113_legend_truth_followup.py::test_LOCK_F112_04_explicit_global_refused_before_any_figure[hist2d-bins]',
            'test_phase_13_113_legend_truth_followup.py::test_LOCK_F112_04_explicit_global_refused_before_any_figure[scatter-bins]',
            'test_phase_13_113_legend_truth_followup.py::test_LOCK_F112_04_explicit_global_refused_before_any_figure[profile-3-levels]',
            'test_phase_13_113_legend_truth_followup.py::test_LOCK_F112_04_explicit_global_refused_before_any_figure[profile-top-k]',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_F5_global_scope_shared_legend_on_top',
            'test_phase_13_112_s0_legend_label_red.py::test_S2_F5_mutant_equal_names_different_edges_refused',
            'test_phase_13_112_s0_legend_label_red.py::test_S2_F5_hist_cells_with_different_intervals_refused',
            'test_phase_13_112_s0_legend_label_red.py::test_S2_F5_3d_refusal_leaves_no_page_open',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2_F5_per_cell_intervals_without_shared_unchanged',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2_F5_global_domain_cell_without_a_group_one_legend',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C03_cell_without_interval_record_refused',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2b_C03_empty_cell_without_record_accepted',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C03_two_groupings_in_one_cell_both_compared',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C02_refusal_keeps_the_callers_figure_current_and_unchanged',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F5_cells_with_different_intervals_one_global_legend[form-ii-merged-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F5_cells_with_different_intervals_one_global_legend[form-i-bottom-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D1_explicit_facet_scope_with_shared_refused_before_drawing[1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D1_explicit_facet_scope_with_shared_refused_before_drawing[2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D1_explicit_edges_shared_allowed[profile]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D1_explicit_edges_shared_allowed[hist]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D1_cells_without_shared_keep_per_cell_bins',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C02_two_records_against_one_refused',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S4A_C02_no_binned_grouping_nothing_to_verify',
        ],
    },
    {
        "id": "LEGEND.figure_placement_generic_route",
        "name": "the generic legend='shared' route (scatter facets and every route without a facet composer) puts the Figure legend on top, in rows, under the Figure title, and lowers the panels by the measured overlap; a caller loc or bbox_to_anchor keeps the old bottom one-column defaults (PHASE_13_112_DF, 13.107 item 5)",
        "category": "LEGEND",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_P5_scatter_shared_legend_on_top',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2_P5_caller_loc_keeps_the_old_generic_defaults',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C05_constrained_layout_shared_legend_does_not_overlap',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[scatter-2.5x2-None]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[scatter-2.5x2-tight]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[scatter-2.5x2-constrained]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[scatter-4x3-None]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[scatter-4x3-tight]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[scatter-4x3-constrained]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[profile-2.5x2-None]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[profile-2.5x2-tight]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[profile-2.5x2-constrained]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[profile-4x3-None]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[profile-4x3-tight]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_caller_axes_shared_legend_no_overlap[profile-4x3-constrained]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_faceted_shared_legend_no_overlap[scatter-3x2]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_faceted_shared_legend_no_overlap[scatter-4x3]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_faceted_shared_legend_no_overlap[scatter-6x3]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_faceted_shared_legend_no_overlap[profile-3x2]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_faceted_shared_legend_no_overlap[profile-4x3]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C01_faceted_shared_legend_no_overlap[profile-6x3]',
        ],
    },
    {
        "id": "PRESENTATION.shared_legend_no_empty_band",
        "name": 'with automatic margins the facet panels take the space left above the shared legend, so the legend and the Figure title sit together without an empty band; explicit figure_margins are not changed (PHASE_13_112_DF, 13.107 item 6)',
        "category": "PRESENTATION",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_P6_no_empty_band_above_1d_shared_legend',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2_P6_explicit_margins_unchanged',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C06_band_bound_at_three_sizes[12x4]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C06_band_bound_at_three_sizes[16x6]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C06_band_bound_at_three_sizes[10x8]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D2_gap_is_the_style_value_in_points[12x4]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D2_gap_is_the_style_value_in_points[16x6]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D2_gap_is_the_style_value_in_points[10x8]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D2_gap_follows_the_style_key[composer]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D2_gap_follows_the_style_key[generic]',
        ],
    },
    {
        "id": "LEGEND.best_avoids_text_boxes",
        "name": "an automatic ('best') Axes legend that covers a framed text (fit-result box, level label) is moved to the first standard location that covers none, preferring the fewest data points; a legend the caller placed is not moved (PHASE_13_112_DF F-3)",
        "category": "LEGEND",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_F3_legend_does_not_cover_the_fit_box',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2_F3_caller_legend_location_not_moved',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C04_best_legend_off_box_counts_scatter_points',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C07_no_free_place_warns_and_keeps_best',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C03_long_line_segment_counted',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C_R1_warning_names_remedies_that_work',
        ],
    },
    {
        "id": "FIT.filled_bar_contrast",
        "name": 'a fit line drawn over the filled bars of its own histogram curve has a fixed darker shade of the curve colour (HLS lightness x 0.6; a lighter tint for colours darker than lightness 0.25); step histograms and profiles keep the curve colour; group and facet-cell fits take the colour of their own bars (PHASE_13_112_DF D-5, AD-1/13.112.DF, exception to AD-3/13.111.DF)',
        "category": "FIT",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S3_D5_step_histogram_fit_keeps_the_curve_colour',
            'test_phase_13_112_s0_legend_label_red.py::test_S3_D5_group_fit_in_its_own_group_colour',
            'test_phase_13_112_s0_legend_label_red.py::test_S3_D5_facet_cell_fit_in_the_cell_bar_colour',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S3_D5_profile_fit_keeps_the_curve_colour',
            'test_phase_13_112_s0_legend_label_red.py::test_RED_D5_fit_over_filled_bars_is_visible',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[0]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[1]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[2]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[3]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[4]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[5]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[6]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[7]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[8]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_for_every_palette_colour[9]',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_black_bars_fit_visible',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_D5_outline_from_style_and_switch_off',
        ],
    },
    {
        "id": "QUANTILE.in_panel_label_deconflict",
        "name": 'in-panel quantile level labels of a profile panel where two or more curves draw the same level are omitted when a visible legend names every drawn level, otherwise kept with their own curve and moved apart along it; a single curve keeps its labels; evaluated on the whole panel at the end of every call (PHASE_13_112_DF D-6, AD-2/13.112.DF)',
        "category": "QUANTILE",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_RED_D6_level_labels_omitted_when_the_legend_shows_the_levels',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_D6_single_curve_keeps_its_level_labels',
            'test_phase_13_112_s0_legend_label_red.py::test_S3_D6_fresh_drawer_chain_labels_omitted',
            'test_phase_13_112_s0_legend_label_red.py::test_S3_D6_faceted_figure_legend_labels_omitted',
            'test_phase_13_112_s0_legend_label_red.py::test_S3_D6_without_legend_labels_kept_and_moved_apart',
            'test_phase_13_112_s0_legend_label_red.py::test_S3_D6_labels_put_back_when_a_later_call_removes_the_legend',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S3_D6_quantile_style_color_has_no_labels',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C_S3_01_cleared_axes_do_not_get_old_labels_back',
            'test_phase_13_112_s0_legend_label_red.py::test_S4A_C_S3_02_same_colour_curves_are_two_curves',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S4A_C_S3_02_same_colour_without_legend_labels_kept_apart',
        ],
    },
    {
        "id": "GROUP.interval_rank_style",
        "name": 'a binned group (group_by_bins / group_by_quantiles) takes colour, marker and line style from the rank of its interval among all intervals of the binning, empty intervals included, not from its position among the groups present in a cell (a categorical group missing from a cell no longer shifts the markers of the others either); with the same edges in every facet cell an interval has the same style everywhere and the shared legend lists each interval once, in interval order (PHASE_13_112_DF S2b, review S2-C01)',
        "category": "GROUP",
        "tests": [
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_reviewers_case_data_edges_middle_missing[cell-legends-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_reviewers_case_data_edges_middle_missing[cell-legends-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_reviewers_case_data_edges_middle_missing[shared-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_reviewers_case_data_edges_middle_missing[shared-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[cell-legends-first-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[cell-legends-first-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[cell-legends-middle-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[cell-legends-middle-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[cell-legends-last-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[cell-legends-last-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[shared-first-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[shared-first-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[shared-middle-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[shared-middle-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[shared-last-1d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_interval_keeps_its_colour_when_another_is_missing[shared-last-2d]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_shared_legend_one_entry_per_interval_in_order[first]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_shared_legend_one_entry_per_interval_in_order[middle]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_shared_legend_one_entry_per_interval_in_order[last]',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_histogram_interval_keeps_its_colour',
            'test_phase_13_112_s0_legend_label_red.py::test_CTL_S2b_C01_unfaceted_complete_groups_unchanged',
            'test_phase_13_112_s0_legend_label_red.py::test_S2b_C01_group_marker_kept_when_a_group_is_missing',
        ],
    },
    {
        "id": "SCATTER.facet_group_identity",
        "name": "a faceted scatter plot with a categorical group_by gives each group one colour and one marker in every facet cell, from its rank in the ordered group list of the call, also when a group is missing from a cell; the shared legend is true for every cell and lists every label of every axes once; a scatter plot with one axes keeps the order of first appearance (PHASE_13_113_DF F112-01)",
        "category": "SCATTER",
        "tests": [
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_01_scatter_group_has_one_colour_and_marker_in_every_cell[1d-shared]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_01_scatter_group_has_one_colour_and_marker_in_every_cell[2d-shared]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_01_scatter_group_has_one_colour_and_marker_in_every_cell[1d-cell-legends]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_01_scatter_group_has_one_colour_and_marker_in_every_cell[2d-cell-legends]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_01_shared_legend_is_true_in_every_cell[1d-shared]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_01_shared_legend_is_true_in_every_cell[2d-shared]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_01_reviewers_call',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_F112_01_unfaceted_scatter_keeps_first_appearance_order',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_F112_01_complete_cells_keep_their_colours',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_S1b_shared_legend_on_caller_axes_lists_every_label_once',
        ],
    },
    {
        "id": "LEGEND.group_title_realized_bin_count",
        "name": "the group legend title names the number of bins the binning produced (duplicate quantile edges collapse), in the singular for one bin; global, unfaceted and per-cell routes; each cell legend names the count of its own cell, a Figure legend over cells with different counts names the range (PHASE_13_113_DF F112-02, S1b)",
        "category": "LEGEND",
        "tests": [
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_02_title_names_the_bins_that_exist[global-1d-collapsed]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_02_title_names_the_bins_that_exist[global-2d-collapsed]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_02_title_names_the_bins_that_exist[unfaceted-profile-collapsed]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_02_title_names_the_bins_that_exist[per-cell-collapsed]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_F112_02_title_names_the_bins_that_exist[unfaceted-hist-collapsed]',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_F112_02_title_unchanged_when_no_bin_collapses[global-1d-normal]',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_F112_02_title_unchanged_when_no_bin_collapses[unfaceted-bins]',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_F112_02_title_unchanged_when_no_bin_collapses[explicit-edges-global]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_S1b_each_cell_legend_names_its_own_bin_count[profile-all]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_S1b_each_cell_legend_names_its_own_bin_count[profile-first]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_S1b_each_cell_legend_names_its_own_bin_count[hist-all]',
            'test_phase_13_113_legend_truth_followup.py::test_RED_S1b_each_cell_legend_names_its_own_bin_count[hist-first]',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_S1b_fixed_bins_name_the_defined_count_in_every_cell[profile]',
            'test_phase_13_113_legend_truth_followup.py::test_CTL_S1b_fixed_bins_name_the_defined_count_in_every_cell[hist]',
            'test_phase_13_113_legend_truth_followup.py::test_S1b_range_title_text',
            'test_phase_13_113_legend_truth_followup.py::test_S1b_figure_legend_over_cells_with_different_counts_names_the_range',
        ],
    },
    {
        "id": "FACET.automatic_text_fit",
        "name": "on every faceted route the texts dfdraw writes itself (panel titles, panel axis labels, AliasDataFrame axis titles, outer and row headings, shared titles, the automatic Figure title) fit their space by the steps of the style key text_fit.strategy (default wrap, then shrink to text_fit.min_fontsize; shortening only as an opt-in last step that keeps texts distinct); no character is lost, the full text is kept on the text object; a caller's strings are never changed; one layout pass; one PHASE_13_114 warning lists every text that still does not fit, one line per text with its role and all its problems (S1b); no automatic text lies on a drawn tick label or a legend; shared_xlabel/shared_ylabel=True over different panel labels keeps the per-panel labels (PHASE_13_114_DF)",
        "category": "FACET",
        "tests": [
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[vector-profile-default]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[vector-profile-shared_xlabel-off]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[vector-profile-shared_ylabel]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[vector-profile-outer-headings]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[vector-hist]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[column-profile]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[column-scatter]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[column-hist2d]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[2d-profile-moderate-names]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[2d-profile-long-names-12x8]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[2d-outer-headings]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[3d-profile-moderate-names]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[selection-vector-overlay-24x5]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[normalize-facet]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T1_T2_every_route_fits_its_automatic_texts[normalize-facet-auto-title-long-selection]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T13_route_that_cannot_fit_warns_once_per_figure[auto-title-long-selection]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T13_route_that_cannot_fit_warns_once_per_figure[auto-title-long-selection-shared_xlabel-off]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T13_route_that_cannot_fit_warns_once_per_figure[2d-profile-long-names-default-size]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T13_route_that_cannot_fit_warns_once_per_figure[3d-profile-long-names]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T13_route_that_cannot_fit_warns_once_per_figure[selection-vector-overlay-16x4-margins]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T1_short_route_has_no_problem',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T13_warning_exactly_when_a_text_does_not_fit[bug-report-size]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T13_warning_exactly_when_a_text_does_not_fit[tiny]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T13_no_new_warning_for_short_texts',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T4_wrap_keeps_the_space_at_the_break',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T4_fit_keeps_existing_breaks_and_the_full_text',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T4_panel_texts_keep_their_full_text',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T8_no_short_fragment',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T8_break_before_a_sign_instead_of_a_short_line',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T8_no_break_inside_a_signed_number[name=(-0.00088, 0.5]]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T8_no_break_inside_a_signed_number[a=1e-5, b=-2, c=(+3)]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T8_mathtext_is_never_split',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_style_defaults',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T5_default_wrap_keeps_the_title_size',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T5_shrink_only_gives_one_line',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T5_wrap_only_never_shrinks',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T6_strategy_off_gives_the_start_code_panel_texts',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T9_shorten_last_step',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T9_shortening_refused_when_texts_would_read_the_same',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T9_no_shortening_by_default',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[shorten-not-last]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[unknown-step]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[duplicate-step]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[strategy-a-string]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[min-font-zero]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[min-font-nan]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[min-font-bool]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[lines-zero]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[lines-float]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[lines-bool]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[break-chars-empty]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[break-chars-not-text]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[fragment-zero]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T10_invalid_style_value_refused[fragment-bool]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_B1_shared_ylabel_true_keeps_distinct_labels',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_B1_shared_xlabel_true_keeps_distinct_histogram_labels',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_B1_shared_ylabel_true_with_equal_labels_is_shared',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_B1_shared_ylabel_string_is_the_callers',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_T6_strategy_off_also_leaves_the_shared_titles_unfitted',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_B114_06_faceted_auto_title_keeps_the_selection[auto-title-long-selection]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_B114_06_faceted_auto_title_keeps_the_selection[auto-title-long-selection-shared_xlabel-off]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_B114_06_faceted_auto_title_keeps_the_selection[normalize-facet-auto-title-long-selection]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_B114_06_faceted_auto_title_keeps_the_selection[2d]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_F12_unfaceted_auto_title_unchanged_until_decided',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T7_caller_title_untouched',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_RED_T7_caller_ylabel_untouched',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_AD4_metadata_title_is_fitted_a_caller_string_is_not[metadata]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1_AD4_metadata_title_is_fitted_a_caller_string_is_not[caller]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_AD4_panel_title_shows_the_real_name',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T14_one_layout_pass_and_no_new_axes',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T15_short_panel_texts_unchanged',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_AD6_legend_texts_unchanged',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_CTL_T16_panel_numbers_equal_the_unfaceted_profiles',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_two_figure_texts_with_the_same_problem',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_every_text_that_does_not_fit[2d-outer-headings-fit-off]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_every_text_that_does_not_fit[1d-outer-headings-fit-off]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_every_text_that_does_not_fit[auto-title-long-selection]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_every_text_that_does_not_fit[auto-title-long-selection-shared_xlabel-off]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_every_text_that_does_not_fit[2d-profile-long-names-default-size]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_every_text_that_does_not_fit[3d-profile-long-names]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C01_warning_names_every_text_that_does_not_fit[selection-vector-overlay-16x4-margins]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[vector-profile-default]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[vector-profile-shared_xlabel-off]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[vector-profile-shared_ylabel]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[vector-profile-outer-headings]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[vector-hist]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[column-profile]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[column-scatter]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[column-hist2d]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[2d-profile-moderate-names]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[2d-profile-long-names-12x8]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[2d-outer-headings]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[3d-profile-moderate-names]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[selection-vector-overlay-24x5]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[normalize-facet]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[normalize-facet-auto-title-long-selection]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C02_no_automatic_text_on_a_tick_label_or_legend[qa-page-2x2-shared-legend]',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C04_reused_text_object_forgets_the_old_full_text',
            'test_phase_13_114_s0_facet_text_fit_red.py::test_S1b_C04_a_second_fit_of_the_same_text_keeps_the_first_original',
        ],
    },
]
