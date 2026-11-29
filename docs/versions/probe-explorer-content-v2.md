# Probe Explorer content preview v2

## Goal

Make the existing four-family comparison page explain the recorded experiments
through images, words and intervention effects. Keep the current family
navigation, experiment selector and method checkboxes; add no nested pages or
new navigation hierarchy.

This preview targets `gexinh/vlm-probe` main only. It does not update the lab
repository, package version, release tags or PyPI.

## Changes from the previous preview

Baseline: personal main `69e70ab`.

| Area | Previous display | This version |
| --- | --- | --- |
| Attention | A large localization ranking appeared before the images; signal focus darkened much of the photograph. | Images come first, with transparent blue/orange overlays and optional sign filtering. Compact region statistics follow the maps. Single-layer and propagated maps are grouped separately, with no winner styling. |
| Lens | Probability/rank plots and fragment tables dominated. | Compact per-layer vocabulary cards, patch-specific EmbedLens words, Patchscope before/after scores, and two MJ-Lens bbox/patch Top-5 examples. Exact values remain available in Details. |
| Causal | Effect curves and token matrices required readers to infer the intervention setup. | Original and gray-source images accompany measured before/after answer probability and a signed gradient-estimate map. Measured and estimated effects share a layer control; missing reruns are displayed as unmeasured. |
| Sparse autoencoders | Notebook plots and recipe metrics dominated. | Four photographs across six frozen visual-encoder configurations, plus three question/image examples across five decoder configurations. Decoder cards combine attribution maps, selected-feature deletion and random-group controls. Existing tutorial examples remain available. |

Removed obsolete ranking styles, the redundant localization display helpers,
and duplicated readout builders. The page uses reusable `tokens` and
`transition` chart types inside the existing panel framework.

## Measurement sources

- Attention, LLaVA Lens and Causal: tracked demo snapshots; original values and
  native padded coordinates are retained.
- MJ-Lens: the archived 32-image calibration run's bbox and patch readouts at
  decoder block-input layers 8, 16, 24 and 35. The small result snapshot is now
  tracked under `demos/snapshots/mj_lens/`.
- SAE: existing report figure caches and measured deletion results. The export
  retains native image transforms, feature IDs, grids, masks and source hashes.
  Native RGB previews use JPEG without geometric resizing. Original COCO image
  bytes and dataset boxes are preserved.
- `build_examples.py` reproduces the combined bundle from tracked files.
  `build_report_examples.py` can separately regenerate the SAE export from the
  original report artifacts using explicit path options.

No new model inference, calibration or SAE training was performed.

## Expected behavior and experiment interpretation

Readers should be able to see where a method assigns signal, which words become
readable, and how a measured intervention changes its target score without
starting from a numerical table. This is a presentation change; the underlying
experiments and their conclusions do not change.

- Attention concentration is a spatial measurement, not a method-quality score.
  Positive and negative mass are counted separately.
- Vocabulary readouts are displayed as token pieces, not generated sentences.
  Embedding rows with no decoded text retain their vocabulary IDs.
- Causal maps are gradient estimates; before/after scores are actual model
  reruns. An unmeasured layer is never filled with another layer's endpoint.
- SAE image-only visual-encoder activity and question-conditioned decoder
  attribution are separate cases. Native crops may differ. The Qwen3.5 and
  PaliGemma decoder cases retain their source dictionary transfer notes.
- Decoder feature groups were selected on each displayed example; deletions and
  their three random-group controls describe these exploratory cases. They do
  not establish a cross-model accuracy ranking or a generated-answer change.

## Validation

- Eleven Node contract tests cover token/score alignment, raw token pieces,
  probability versus contrast units, missing measurements, native geometry,
  signed region statistics and propagation scope.
- Three existing Python exporter tests pass using real probe forwards on the
  test model, including batch/token coordinates and SAE feature-edit scores.
- The combined 16-case bundle validates and the personal project page builds.
- Chrome checks pass for all 16 cases at 1440px and 390px, including method
  selection/reset, native images, word readouts, layer synchronization, sign
  filtering and SAE map/deletion panels. There are no JavaScript, console,
  network or HTTP errors. Seven updated screenshots were visually inspected.
  The Causal checks explicitly cover measured L5, unmeasured L6, per-card L7
  selection and transition-to-map synchronization at L10.

The README preview remains in its existing position below the video and links
to the interactive page. No library Python API or notebook experiment is changed.
