"""Build vocabulary and intervention views from archived measurements only."""

import json
from math import exp, log
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent.parent
SNAPSHOTS = "demos/snapshots"


def _read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _gqa_image(sample, *, padding=None, background="#7a7468"):
    path = "demos/assets/images/" + Path(sample["image_path"]).name
    if not (ROOT / path).is_file():
        raise ValueError(f"Missing image: {path}")
    width, height = sample["image_size"]
    x, y, box_width, box_height = sample["bbox_xywh"]
    left, top = padding or (0, 0)
    result = {
        "src": "../" + path,
        "width": max(width, height) if padding is not None else width,
        "height": max(width, height) if padding is not None else height,
        "boxes": [{"label": sample["object_name"], "x": x + left, "y": y + top,
                   "width": box_width, "height": box_height}],
    }
    if padding is not None:
        result.update(content={"x": left, "y": top, "width": width, "height": height},
                      background=background)
    return result


def _method(key, label, description, *views):
    return {"id": key, "label": label, "description": description, "views": list(views)}


def _table(title, columns, rows, **details):
    return {"type": "table", "title": title, "columns": columns, "rows": rows, **details}


def _series(title, x, traces, *, unit, **details):
    return {"type": "series", "title": title, "x": x, "unit": unit,
            "series": [{"label": label, "values": values} for label, values in traces], **details}


def _metric(key, label, formatting, direction, entries, scope):
    return {"id": key, "label": label, "format": formatting, "direction": direction,
            "entries": entries, "scope": scope}


def _transition(title, layers, baseline, traces, *, unit, display=None, **details):
    result = {"type": "transition", "title": title, "x": layers, "baseline": baseline,
              "series": traces, "unit": unit, "xLabel": "Decoder layer", **details}
    if display is not None:
        result["display"] = display
    if display == "probability":
        values = [baseline, *(value for trace in traces for value in trace["values"])]
        if any(value > 0 for value in values):
            raise ValueError("A probability display requires nonpositive log probabilities")
    return result


def lens_example(question_id="07302654"):
    """LLaVA Logit/Tuned, EmbedLens and Patchscope on one fixed GQA input."""
    path = f"{SNAPSHOTS}/vlm_lens/{question_id}.json"
    result = _read(path)
    sample = result["sample"]
    shared_layers = sorted(set(result["logit"]["layers"]) & set(result["tuned"]["layers"]))
    methods, probability_entries, rank_entries = [], [], []
    for key, label, description in [
        ("logit", "Logit Lens", "Reads intermediate residuals through LLaVA's vocabulary head."),
        ("tuned", "Tuned Lens", "Reads residuals through affine translators fitted on separate COCO images."),
    ]:
        readout = result[key]
        shared_indices = [readout["layers"].index(layer) for layer in shared_layers]
        probability_entries.append({"label": label, "method": key,
                                    "value": exp(readout["full_answer_log_probability"][shared_indices[-1]])})
        rank_entries.append({"label": label, "method": key,
                             "value": median(readout["target_ranks"][row][column]
                                             for row in shared_indices for column in readout["answer_columns"])})
        methods.append(_method(key, label, description, {
            "type": "tokens", "title": "Decoded next token across layers",
            "rows": [f"L{layer}" for layer in readout["layers"]],
            "columns": [f"{piece} · {position}" for piece, position in
                        zip(readout["source_pieces"], readout["positions"])],
            "values": readout["top1_pieces"], "targetTokens": readout["target_pieces"],
            "targetRanks": readout["target_ranks"],
            "targetLogProbabilities": readout["target_log_probabilities"],
            "defaultColumn": readout["answer_columns"][0],
            "rowLabel": "Decoder layer", "columnLabel": "Source token · position",
            "description": "Each cell is the top vocabulary piece read at that layer and position. Select a position to trace it through layers.",
        }, _series(
            "Complete-answer probability", readout["layers"],
            [(result["target_text"], [exp(value) for value in readout["full_answer_log_probability"]])],
            unit="probability", bounds=[0, 1], xLabel="Decoder layer",
            description="Probability of the complete answer, with each answer piece scored under its teacher-forced prefix.",
        )))

    embed = result["embed"]
    methods.append(_method(
        "embed", "EmbedLens", "Finds vocabulary embeddings closest to projected image patches.",
        {"type": "spatial", "title": "Best lexical cosine per patch",
         "values": embed["best_cosine"], "unit": "cosine similarity", "signed": False,
         "image": _gqa_image(sample, padding=result["input"]["image_pad_offset_xy"]),
         "patchTokens": {str(row["patch_index"]): {"pieces": row["pieces"], "cosines": row["cosines"], "ids": row["ids"]}
                         for row in embed["top_shirt_fragments"]},
         "description": "Inspect a patch for its cached nearest vocabulary fragments. Top-five words are available for eight patches inside the shirt."},
        _table("Nearest fragments inside the shirt", ["Patch", "Position", "Rank", "Fragment", "Cosine"],
               [[row["patch_index"], row["expanded_position"], rank, piece, cosine]
                for row in embed["top_shirt_fragments"]
                for rank, (piece, cosine) in enumerate(zip(row["pieces"], row["cosines"]), 1)], collapsed=True),
    ))
    patchscope = result["patchscope"]
    layers = patchscope["source_layers"]
    first = patchscope["words"][result["target_text"]]
    candidate_views = [
        _transition(
            f'Candidate “{word}” in the target prompt', layers, candidate["baseline_log_probability"],
            [{"label": "Patched residual", "values": candidate["patched_log_probabilities"], "role": "measured"},
             {"label": "Zero-vector control", "values": candidate["zero_vector_log_probabilities"], "role": "control"}],
            unit="log probability", display="probability",
            description="Complete candidate score after inserting the source answer-position residual into the color-completion prompt.",
        ) for word, candidate in patchscope["words"].items()
    ]
    methods.append(_method(
        "patchscope", "Patchscope", "Transfers a source residual into a separate color-completion prompt.",
        {"type": "tokens", "title": "First next-token readout after patching",
         "rows": [f"L{layer}" for layer in layers], "columns": ["Target prompt · next token"],
         "values": [[record["piece"]] for record in first["first_piece_top1"]],
         "defaultColumn": 0, "rowLabel": "Source decoder layer",
         "description": "The actual highest-scoring first piece in the patched target prompt; a next-token readout, not a generated completion."},
        *candidate_views,
        _table("Patchscope prompt", ["Role", "Value"],
               [["Target prompt", patchscope["target_prompt"]],
                ["Source position", patchscope["source_position"]],
                ["Target decoder layer", patchscope["target_layer"]]], collapsed=True),
    ))
    return {
        "id": f"gqa-{sample['answer']}-lens", "family": "lens",
        "title": f"GQA · LLaVA · {result['target_text']} shirt", "model": result["model_id"],
        "dataset": "GQA validation", "prompt": sample["question"], "target": result["target_text"],
        "metric": "Vocabulary pieces, answer probability and lexical cosine",
        "description": "Trace decoded words across layers and inspect projected visual-token embeddings.",
        "image": _gqa_image(sample),
        "comparison": {
            "title": f'How does “{result["target_text"]}” become readable?',
            "description": "Logit and Tuned Lens read the same answer pieces at the same decoder positions.",
            "metrics": [
                _metric("answer-probability", "Complete-answer probability", "percent", "higher", probability_entries,
                        f"L{shared_layers[-1]} · deepest shared layer"),
                _metric("answer-piece-rank", "Median answer-piece rank", "number", "lower", rank_entries,
                        "Answer pieces across " + ", ".join(f"L{layer}" for layer in shared_layers)),
            ],
        },
        "source": {"path": path, "description": "Archived LLaVA lens measurements on a held-out GQA image."},
        "defaultMethods": ["logit", "tuned"], "methods": methods,
    }


def mj_lens_examples():
    """Read words at bbox-selected Qwen visual positions, without refitting MJ."""
    path = f"{SNAPSHOTS}/mj_lens/region_tokens.json"
    snapshot = _read(path)
    manifest = {case["id"]: case for case in _read("demos/assets/mj_report_samples.json")["cases"]}
    examples = []
    for result in snapshot["records"]:
        sample = manifest[result["case_id"]]
        patches = result["patches"]
        readouts = result["layer_readouts"]
        rows = [[layer["region_top_tokens"], *[patch["top_tokens"] for patch in layer["patches"]]]
                for layer in readouts]
        references = [[layer["region_reference"], *[patch["reference"] for patch in layer["patches"]]]
                      for layer in readouts]
        sample_image = {"image_path": sample["image_path"], "image_size": sample["image_size_wh"],
                        "bbox_xywh": sample["bbox_xywh"], "object_name": "shirt"}
        tokens = {
            "type": "tokens", "title": "Visual-region vocabulary across layers",
            "rows": [f"L{layer}" for layer in result["layers"]],
            "columns": ["BBox mean", *[f"Patch ({p['row']}, {p['column']}) · {p['sequence_position']}" for p in patches]],
            "values": [[top[0]["token"] for top in row] for row in rows],
            "alternatives": [[[token["token"] for token in top] for top in row] for row in rows],
            "alternativeScores": [[[token["probability"] for token in top] for top in row] for row in rows],
            "scoreUnit": "probability", "targetTokens": [result["reference_answer"]] * (len(patches) + 1),
            "targetRanks": [[ref["rank"] for ref in row] for row in references],
            "targetLogProbabilities": [[log(ref["probability"]) for ref in row] for row in references],
            "defaultColumn": 0, "rowLabel": "Decoder block input", "columnLabel": "Visual region or patch · position",
            "description": "Read the top five vocabulary pieces from visual-token states. BBox mean weights each patch distribution by its intersection with the shirt annotation.",
        }
        examples.append({
            "id": f"{result['case_id'].replace('_', '-')}-mj-lens", "family": "lens",
            "title": f"GQA · Qwen2.5-VL · {result['reference_answer']} bbox words",
            "model": result["model_id"], "dataset": "GQA validation", "prompt": sample["prompt_question"],
            "target": result["reference_answer"], "metric": "Visual-token vocabulary probability",
            "description": "MJ-Lens decodes visual-token states using a readout calibrated on 32 separate COCO image-caption pairs.",
            "image": _gqa_image(sample_image),
            "source": {"path": path, "ref": "main", "description": "Archived bbox and per-patch Top5 readouts; decoder-block input layers 8, 16, 24 and 35. Raw words and scores are retained."},
            "defaultMethods": ["mj-lens"],
            "methods": [_method("mj-lens", "MJ-Lens", "Maps decoder visual-token states into vocabulary space.", tokens)],
        })
    return examples


def lens_examples():
    """All archived Lens cases, kept separate by model and input."""
    return [lens_example("07302654"), lens_example("19225230"), *mj_lens_examples()]


def causal_example():
    """Measured residual replacement and its distinct first-order estimate."""
    path = f"{SNAPSHOTS}/activation_patching/llava.json"
    result = _read(path)
    actual_layers, estimated_layers = result["actual_layers"], result["layers"]
    measured, estimated = result["actual"], result["approximate"]
    baseline = result["baseline_log_probability"]
    aligned = {scope: [estimated[scope][estimated_layers.index(layer)] for layer in actual_layers]
               for scope in ("visual", "prediction")}
    errors = {scope: [abs(actual - estimate) for actual, estimate in zip(measured[scope], aligned[scope])]
              for scope in aligned}
    worst = max(range(len(actual_layers)), key=errors["visual"].__getitem__)
    reference = _table("Reference scores", ["Run", "Answer log probability"],
                       [["Original image", baseline], ["Gray donor", result["blank_donor_log_probability"]]], collapsed=True)
    text_columns = [f"{piece} · {position}" for piece, position in zip(result["text_pieces"], result["text_positions"])]
    max_text_change = max(abs(value) for effects in (measured, estimated) for row in effects["text"] for value in row)
    methods = []
    for key, label, description, layers, effects in [
        ("patch", "Activation patching", "Replaces original-image residuals with gray-source residuals, then reruns the model.", actual_layers, measured),
        ("attribute", "Attribution patching", "Estimates the gray-source replacement effect from local gradients and activation differences.", estimated_layers, estimated),
    ]:
        if key == "patch":
            views = [_transition(
                'P(Yellow) after image-token replacement', layers, baseline,
                [{"label": "After patching", "values": [baseline + value for value in effects["visual"]], "role": "measured"}],
                unit="log probability", display="probability",
                description="Measured probability of the complete answer after replacing all image-token residuals at one layer.",
            )]
        else:
            views = []
            processed_image = _gqa_image(result["case"], padding=result["geometry"]["padding_offset_xy"], background="#808080")
            bound = max(abs(value) for scores in effects["visual_token_scores"] for value in scores)
            for layer, scores in zip(layers, effects["visual_token_scores"]):
                if len(scores) != 24 * 24:
                    raise ValueError("The archived LLaVA attribution grid must have 576 visual positions")
                views.append({
                    "type": "spatial", "title": f"Estimated image-token effect · L{layer}", "layer": layer,
                    "values": [scores[start:start + 24] for start in range(0, len(scores), 24)],
                    "unit": "Estimated Δ log probability", "signed": True, "bounds": [-bound, bound],
                    "image": processed_image,
                    "description": "First-order contribution of each patch to the gray-source replacement estimate. These are gradient estimates, not rerun intervention effects.",
                })
            views.append(_transition(
                "Estimated image-token replacement effect", layers, 0,
                [{"label": "Gradient estimate", "values": effects["visual"], "role": "estimate"}],
                unit="Estimated Δ log probability", signed=True,
            ))
        views.extend([
            _series("Answer-score change", actual_layers,
                    [("Image patches", [effects["visual"][layers.index(layer)] for layer in actual_layers]),
                     ("Answer positions", [effects["prediction"][layers.index(layer)] for layer in actual_layers])],
                    unit="Δ log probability", signed=True, xLabel="Decoder layer"),
            {"type": "matrix", "title": "Change by text token", "rows": [f"L{layer}" for layer in layers],
             "columns": text_columns, "values": effects["text"], "unit": "Δ log probability", "signed": True,
             "bounds": [-max_text_change, max_text_change], "rowLabel": "Decoder layer", "columnLabel": "Token · position"},
            reference,
        ])
        methods.append(_method(key, label, description, *views))
    return {
        "id": "gqa-yellow-causal", "family": "causal", "title": "GQA · gray-image replacement",
        "model": result["model"]["id"], "dataset": "GQA validation", "prompt": result["case"]["question"],
        "target": result["target"]["text"], "metric": "Complete-answer probability and change in log probability",
        "description": "Compare measured residual replacement with the local gradient estimate on the same image and gray source.",
        "image": _gqa_image(result["case"]), "defaultLayer": actual_layers[worst],
        "reference": {"kind": "solid", "color": "#808080", "label": "Gray source · RGB(128, 128, 128)"},
        "comparison": {
            "title": "How close is the gradient estimate?",
            "description": "Activation patching reruns the model. Its measured effects are the reference for the first-order estimate.",
            "metrics": [
                _metric("max-gap", "Image-patch effect at the largest gap", "decimal", "descriptive",
                        [{"label": "Measured", "value": measured["visual"][worst], "method": "patch"},
                         {"label": "Gradient estimate", "value": aligned["visual"][worst], "method": "attribute"}],
                        f"L{actual_layers[worst]} · change in answer log probability"),
                _metric("patch-error", "Mean absolute estimation error", "decimal", "descriptive",
                        [{"label": "Image patches", "value": mean(errors["visual"])},
                         {"label": "Answer positions", "value": mean(errors["prediction"])}],
                        f"Answer log probability · {len(actual_layers)} shared layers"),
            ],
            "chart": _series("Image-patch replacement by layer", actual_layers,
                             [("Measured", measured["visual"]), ("Gradient estimate", aligned["visual"])],
                             unit="Δ log probability", signed=True, xLabel="Decoder layer"),
        },
        "source": {"path": path, "description": result["intervention"] + ". Effect sign: " + result["effect_sign"] + "."},
        "defaultMethods": ["patch", "attribute"], "methods": methods,
    }
