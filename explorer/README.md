# Probe Explorer

**[Open the interactive demo](https://gexinh.github.io/vlm-probe/explorer/)**

Probe Explorer compares recorded VLMProbe measurements in a browser. Use the
family and experiment selectors, then pick methods individually or choose
**Select all**. The bundled examples run in the browser.

## Run locally for development

From the repository root, run

```bash
python3 -m http.server 8772 --bind 127.0.0.1
```

Open [Probe Explorer](http://127.0.0.1:8772/explorer/). The project-page build
also includes the Explorer at `explorer/`.

## Read the views

The four family buttons, experiment selector, and method checkboxes share one
comparison page. Images and word readouts appear first; numerical details and
experiment sources remain below them.

| Family | What to explore |
| --- | --- |
| Attention | Compare eight methods on two LLaVA/GQA images. Overlay maps on the original image, switch measured layers, and inspect aligned patches. Single-layer maps and propagation across layers are labeled separately. |
| Lens | Read Logit/Tuned vocabulary pieces through successive layers, inspect EmbedLens patch words, or compare Patchscope readouts. The two Qwen2.5-VL MJ-Lens cases show Top-5 words at four layers for the annotated region or an individual image patch. |
| Causal | Compare the original photograph and gray source, then change the decoder layer to see the measured before/after answer probability alongside a signed patch-level gradient estimate. The shared curve below compares measured and estimated effects. |
| Sparse autoencoders | Inspect six frozen visual-encoder dictionaries on four photographs, or five decoder configurations on three image/question examples. Decoder cards combine spatial attribution with the answer contrast before and after feature deletion and a random-group control. The existing DINO and recipe tutorials remain available in the experiment selector. |

**Overlay** keeps the photograph visible. Blue indicates positive values; orange
indicates negative values in signed maps. The orange box marks the annotated
object. **Strong regions** highlights the patches covering at least the chosen
share of absolute signal, retaining ties. Use **Signal** to inspect positive or
negative contributions separately. A zero map remains visibly labeled.

Attention statistics appear below the maps, grouped by layer scope and input
geometry. They describe spatial concentration in this example, not method
quality. Positive and negative attribution shares are separate. Hovering or
pinning a patch synchronizes its coordinates across maps with matching geometry.

Lens words are vocabulary readouts at the displayed positions; they are not
free-running generated answers. EmbedLens entries without decoded text retain
their original vocabulary IDs. MJ-Lens uses the archived calibration fit and
shows its region and patch readouts directly.

The SAE visual-encoder examples have image-only inputs. Decoder examples use
images and questions; their positive attribution maps and feature deletion
scores describe the same selected feature group. The native crop and grid are
retained for each checkpoint. Feature activity and decoder attribution have
different units, and map colors are scaled independently.

Expand **Details** for exact values or **Experiment settings and source** for
the recorded protocol. Changing selectors displays archived measurements; it
does not launch model inference.

## Bring your own result

Save results with `result.save(directory)`. In the Python environment where
VLMProbe is installed, export one or more results from the same model and input.

```bash
python explorer/export_result.py outputs/logit outputs/tuned \
  --title "LLaVA lens comparison" --target-token-id 612 --output lens.json
```

Load the JSON with **Import results**. Imported results stay in the current
browser session. The Explorer reads the JSON and any embedded image locally.

For attention or SAE image overlays, pass the exact processed image and the
native grid. Supply expanded visual positions in row-major order. The query,
when needed, also uses expanded token coordinates. Use `--help` for selectors
such as batch index, head, target token ID, and SAE feature IDs. The exporter
can also be imported from a notebook in the repository via
`explorer.export_result.build_bundle`.

Exported visual grids retain every selected patch. For long output sequences,
dense browser matrices show the final 64 lens positions or the first 128
attention or SAE position columns. The saved Python result retains the full
tensors. Supply the target metric when running an SAE intervention to export
its effect scores.

## Regenerate the examples

```bash
python3 explorer/build_examples.py
```

The generator reads tracked notebook outputs, `demos/snapshots/` (including the
MJ-Lens region readouts), and `explorer/data/sae-examples.json`. It requires no
model weights or report cache.

`build_report_examples.py` separately exports the frozen SAE figure caches,
native RGB previews, signed attribution arrays, feature IDs and deletion scores.
Its path options accept the original report artifacts. The resulting JSON and
images are included in the repository, so rebuilding the site never requires
those local caches. Source checksums and native image geometry are retained in
the export. No model is trained or rerun during either export.
