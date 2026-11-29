"""Export frozen report SAE measurements for the browser; never run a model.

The inputs are report artifacts, not dictionary weights. Native RGB thumbnails
are JPEG previews; numeric maps, scores, and feature IDs retain their precision.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean

from PIL import Image
import torch


ROOT = Path(__file__).resolve().parent.parent
CACHE = Path("/bigdata/gexin/vlm_probing/outputs")
REPORT = "docs/assets/vlmprobe-technical-report.pdf"
VISION = (
    ("clip_l14_matryoshka", "CLIP-L/14 · Matryoshka"),
    ("dino_relu", "DINO-B/16 · ReLU"),
    ("siglip_b16", "SigLIP-B/16 · BatchTopK"),
    ("dinov2_b14", "DINOv2-B/14 · BatchTopK"),
    ("rasae_dinov2_reg", "DINOv2-B/14 registers · RA-SAE"),
    ("qwen3_saepp", "Qwen3-VL · SAE++ (L1)"),
)
DECODERS = (
    ("qwen25", "Qwen2.5-VL-3B", "qwen25_vl_3b", 1, "qwen_native_format_v2", "L34"),
    ("qwen35", "Qwen3.5-4B", "qwen35_4b", 2, "qwen35_native_v2", "L27"),
    ("llava", "LLaVA-NeXT Llama3-8B", "llava_next_llama3_8b", 1, "llava_native_format_v2", "L24"),
    ("mistral", "LLaVA-NeXT Mistral-7B", "llava_next_mistral_7b", 2, "mistral_native_v2", "L24 input"),
    ("paligemma", "PaliGemma2-3B", "paligemma2_3b_mix448", 2, "paligemma_native_v2", "L23"),
)
QA_CASES = (
    ("coco-14439-child-jacket-color", "Child's jacket"),
    ("coco-263463-car-mirror-part", "Car mirror"),
    ("coco-532575-dog-tag-shape", "Dog tag"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape)).encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_tensor_file(path, expected_sha=None):
    digest = sha256(path)
    require(expected_sha is None or digest == expected_sha, f"Source checksum differs: {path.name}")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True), digest


def finite_tensor(value, dimensions, name):
    require(isinstance(value, torch.Tensor) and value.ndim == dimensions
            and value.numel() > 0 and bool(torch.isfinite(value).all()), f"Invalid {name}")


def image_spec(path, size, boxes=(), label="Target"):
    width, height = size
    require(path.is_file() and width > 0 and height > 0, "Missing image or invalid dimensions")
    regions = []
    for box in boxes:
        require(len(box) == 4 and all(math.isfinite(x) for x in box), "Invalid box")
        x, y, w, h = map(float, box)
        require(x >= 0 and y >= 0 and w > 0 and h > 0
                and x + w <= width + .01 and y + h <= height + .01, "Box exceeds native image")
        regions.append({"label": label, "x": x, "y": y, "width": w, "height": h})
    return {"src": "../" + path.relative_to(ROOT).as_posix(), "width": width,
            "height": height, "boxes": regions}


def save_native_image(value, path, boxes, label):
    finite_tensor(value, 3, "native RGB image")
    require(value.shape[-1] == 3 and float(value.min()) >= 0 and float(value.max()) <= 1,
            "Native image must be HWC RGB in [0,1]")
    rgb = (value * 255).round().to(torch.uint8).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="JPEG", quality=95, subsampling=0, optimize=True)
    spec = image_spec(path, (value.shape[1], value.shape[0]), boxes, label)
    spec["provenance"] = {"nativeRgbSha256": tensor_sha256(value), "jpegSha256": sha256(path),
                          "encoding": "8-bit RGB JPEG preview; no crop, overlay, or geometric resize"}
    return spec


def original_image(image_id, expected_sha, args, boxes=(), label="Target"):
    filename = f"{image_id:012d}.jpg"
    bundled = ROOT / "demos/assets/images/sae_report" / filename
    source = bundled if bundled.is_file() else args.originals / filename
    require(sha256(source) == expected_sha, f"Original image checksum differs: {filename}")
    if not bundled.is_file():
        bundled = args.image_dir / ("original-" + filename)
        bundled.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, bundled)
    with Image.open(bundled) as photo:
        size = photo.size
    spec = image_spec(bundled, size, boxes, label)
    spec["provenance"] = {"sha256": expected_sha, "imageId": image_id,
                          "sourceUrl": f"https://images.cocodataset.org/val2017/{filename}"}
    return spec


def report_source(description):
    return {"path": REPORT, "description": description}


def vision_cases(args):
    payload, digest = load_tensor_file(args.visual_cache)
    selection = read(args.selection)
    annotation = read(args.annotations)
    categories = {row["name"]: row["id"] for row in annotation["categories"]}
    original_boxes = {}
    for row in annotation["annotations"]:
        if not row.get("iscrowd", False):
            original_boxes.setdefault((row["image_id"], row["category_id"]), []).append(row["bbox"])
    panels = {}
    for panel in payload["panels"]:
        key = (panel["dictionary_id"], panel["scene_id"])
        require(key not in panels, "Duplicate dictionary/image panel")
        panels[key] = panel
    results = []
    for scene in payload["cases"]:
        scene_id, category = scene["id"], scene["category"]
        image_id = int(scene_id.rsplit(":", 1)[1])
        boxes = original_boxes[(image_id, categories[category])]
        original = original_image(image_id, selection["files"][scene_id]["raw_sha256"], args, boxes, category)
        original["provenance"]["annotationSource"] = "COCO instances_val2017.json; noncrowd boxes for the displayed category"
        methods = []
        for dictionary_id, label in VISION:
            panel = panels[(dictionary_id, scene_id)]
            values, rms = panel["map"], float(panel["rms"])
            finite_tensor(values, 2, "feature map")
            require(list(values.shape) == list(panel["grid"]), "Feature map/grid mismatch")
            require(rms > 0 and math.isfinite(rms), "Invalid training RMS")
            require(float(values.min()) >= 0 or panel.get("signed", False), "Undeclared signed feature")
            normalized = values / rms
            inactive = not bool(torch.count_nonzero(values))
            native_image = save_native_image(panel["image"], args.image_dir / f"vision-{image_id}-{dictionary_id}.jpg",
                                             panel["boxes"], category)
            feature = int(panel["feature_id"])
            methods.append({
                "id": dictionary_id, "label": label,
                "description": f"Visual encoder · feature {feature}",
                "views": [{"type": "spatial", "title": f"{category.capitalize()}-associated feature {feature}",
                           "image": native_image, "values": normalized.tolist(), "unit": "activation / training RMS",
                           "signed": bool(panel.get("signed", False)),
                           "description": ("This selected feature is inactive on this image. " if inactive else "")
                                          + "Image-only feature activity · native crop and patch grid.",
                           "provenance": {"dictionaryId": dictionary_id, "featureId": feature,
                                          "nativeGrid": list(values.shape), "trainingRms": rms,
                                          "rawMapSha256": tensor_sha256(values),
                                          "displayValuesSha256": tensor_sha256(normalized),
                                          "observationStage": "visual_encoder", "inactive": inactive}}],
            })
        results.append({
            "id": f"sae-vision-{image_id}", "family": "sae", "title": f"Visual features · {category} · COCO {image_id}",
            "model": "Six pretrained visual-encoder configurations", "dataset": "COCO 2017 validation",
            "prompt": f"Inspect {category}-associated sparse features in the same photograph.",
            "target": "Image-only feature activity", "targetLabel": "Readout", "metric": "Feature activity normalized by training RMS",
            "description": "Compare the same photograph across frozen dictionaries. Each panel retains its model's native crop; "
                           "feature IDs are dictionary coordinates, not shared concepts across models.",
            "image": original, "defaultMethods": ["clip_l14_matryoshka", "dinov2_b14", "qwen3_saepp"],
            "source": report_source("Report visual-encoder atlas: frozen calibration-selected features on four fixed held-out "
                                    "COCO photographs. Native RGB, boxes and raw patch maps exported from the original figure cache."),
            "methods": methods, "provenance": {"sourceArtifact": "sae_visual_comparison_v4/visual_cases.pt",
                                                "sourceSha256": digest, "sceneId": scene_id,
                                                "imageSelection": selection["image_selection_rule"]},
        })
    require(len(results) == 4, "Expected four frozen vision examples")
    return results, {"artifact": "sae_visual_comparison_v4/visual_cases.pt", "sha256": digest,
                     "selectionSha256": sha256(args.selection), "annotationsSha256": sha256(args.annotations),
                     "panelsExported": 24}


def transformed_box(case, layout):
    x, y, w, h = case["bbox_xywh"]
    affine = torch.tensor(layout["original_to_display"], dtype=torch.float64)
    require(affine.shape == (3, 3) and bool(torch.isfinite(affine).all()), "Invalid native image transform")
    corners = torch.tensor([[x, y, 1], [x + w, y + h, 1]], dtype=torch.float64) @ affine.T
    corners = corners[:, :2] / corners[:, 2:]
    height, width = layout["display_size_hw"]
    corners[:, 0].clamp_(0, width)
    corners[:, 1].clamp_(0, height)
    low, high = corners.min(0).values, corners.max(0).values
    return [float(low[0]), float(low[1]), float(high[0] - low[0]), float(high[1] - low[1])]


def group_map(artifact, result):
    visual, layout = artifact["visual"], artifact["layout"]
    require(visual["scope"] == "visual" and visual["objective"] == "mean_token_logP(canonical)-mean_token_logP(foil)",
            "Unexpected decoder objective or position scope")
    grid, positions = tuple(layout["grid"]), layout["positions"]
    require(len(grid) == 2 and all(isinstance(n, int) and n > 0 for n in grid)
            and positions.ndim == 1 and positions.numel() == math.prod(grid)
            and positions.unique().numel() == positions.numel(), "Invalid spatial position mask/grid")
    require(torch.isin(positions, layout["native_image_positions"]).all().item(), "Spatial position outside native image tokens")
    target = result["feature_interventions"]["targeted_ablation"]
    ids = target["budgets"]["canonical"]["feature_ids"]
    require(ids == target["budgets"]["foil"]["feature_ids"]
            and ids == [row["feature_id"] for row in target["ranking"]]
            and 0 < len(ids) <= 8 and len(set(ids)) == len(ids), "Ablation feature groups differ")
    global_values = visual["feature_contributions"]
    positive = (global_values > 0).nonzero().flatten()
    expected = positive[torch.argsort(global_values[positive], descending=True)][:8].tolist()
    require(ids == expected, "Feature group differs from executed top-eight selection")
    branches = {}
    for name in ("canonical", "foil"):
        part = visual[name]
        require(torch.equal(part["positions"], positions) and part["proxy_bitwise_equal"], "Position mask or identity proxy differs")
        require(part["n_positions"] == positions.numel(), "Sparse row count differs from grid")
        require(torch.equal(part["values"] * part["gradient"], part["signed_contributions"]), "Contribution is not saved gradient × feature")
        selected = torch.isin(part["ids"], torch.tensor(ids, dtype=part["ids"].dtype))
        require(int(selected.sum()) == target["budgets"][name]["edited_active_coordinates"], "Edited coordinates differ from executed ablation")
        values = torch.zeros(positions.numel(), dtype=part["signed_contributions"].dtype)
        values.index_add_(0, part["rows"][selected], part["signed_contributions"][selected])
        branches[name] = values.reshape(grid)
    signed = branches["canonical"] - branches["foil"]
    finite_tensor(signed, 2, "decoder group map")
    require(math.isclose(float(signed.sum()), float(global_values[ids].sum()), rel_tol=1e-5, abs_tol=1e-6),
            "Spatial and global group attribution sums differ")
    return signed, ids


def decoder_cases(args):
    figures = args.decoder_v2 / "figures"
    evidence = read(figures / "sae-decoder-qa-attribution.json")
    maps, maps_digest = load_tensor_file(figures / evidence["derived_maps"]["path"], evidence["derived_maps"]["sha256"])
    figure_cells = {(row["route"], row["case_id"]): row for row in evidence["cells"]}
    results = []
    for case_id, title in QA_CASES:
        methods, canonical_case = [], None
        for key, label, route, version, run, layer in DECODERS:
            directory = (args.decoder_v1 if version == 1 else args.decoder_v2) / "runs" / run / "cases" / case_id
            result_path = directory / "result.json"
            result = read(result_path)
            cell = figure_cells[(route, case_id)]
            require(result["state"] == "complete" and result["route"] == route, "Incomplete/wrong decoder run")
            require(sha256(result_path) == cell["result_sha256"], "Decoder result differs from final report")
            artifact, artifact_digest = load_tensor_file(directory / result["artifact"]["path"], result["artifact"]["sha256"])
            require(artifact["case_id"] == case_id and artifact["contract_sha256"] == result["contract_sha256"],
                    "Attribution artifact identity mismatch")
            case, layout = result["case"], artifact["layout"]
            if canonical_case is None:
                canonical_case = case
            require(all(case[field] == canonical_case[field] for field in
                        ("id", "question", "canonical_answer", "distractor_answer", "raw_image_sha256", "bbox_xywh")),
                    "Decoder configurations use different input cases")
            signed, ids = group_map(artifact, result)
            cached = maps[f"{key}/{case_id}"]
            require(torch.equal(signed, cached["signed_map"])
                    and torch.equal(signed.clamp_min(0), cached["positive_map"])
                    and torch.equal((-signed).clamp_min(0), cached["negative_map"]), "Derived maps differ from final report")
            require(tensor_sha256(signed) == cell["signed_map_sha256"], "Map checksum differs from final report")
            require(list(layout["image"].shape) == [*layout["display_size_hw"], 3], "Native RGB shape differs from recorded geometry")
            require(tensor_sha256(layout["image"]) == cell["native_image_sha256"], "Native RGB differs from final report")
            box = transformed_box(case, layout)
            require(all(math.isclose(a, b, abs_tol=1e-8) for a, b in zip(box, cell["display_bbox_xywh"])), "Native bbox transform differs")
            native_image = save_native_image(layout["image"], args.image_dir / f"decoder-{case['image_id']}-{key}.jpg", [box], "Question target")
            baseline = float(result["baseline"]["mean_contrast"])
            intervention = result["feature_interventions"]
            targeted = intervention["targeted_ablation"]
            after = float(targeted["mean_contrast"])
            controls = intervention["random_active_feature_controls"]
            require(len(controls) == 3, "Expected three executed random controls")
            require(math.isclose(baseline - after, targeted["baseline_minus_ablated_mean_contrast"], abs_tol=1e-10),
                    "Saved deletion drop differs from before/after scores")
            require(all(math.isfinite(float(row["mean_contrast"])) for row in controls)
                    and math.isfinite(baseline) and math.isfinite(after), "Nonfinite decoder contrast")
            qa = f"{case['canonical_answer']} vs {case['distractor_answer']}"
            route_info = result["route_info"]
            transfer_note = ""
            if key == "qwen35":
                require("text conversations" in route_info["source_training_modality"], "Qwen3.5 training modality changed")
                transfer_note = " Text-trained dictionary transferred to image-token positions."
            elif key == "paligemma":
                require("text-only positions" in route_info["source_training_token_mask"], "PaliGemma training mask changed")
                transfer_note = " Text-position dictionary transferred to image-token positions."
            dictionary_source = {field: route_info[field] for field in (
                "sae_repo", "sae_revision", "sae_sha256", "sae_source_sha256", "training_method",
                "inference_architecture", "sae_method", "source_training_modality", "source_training_token_mask",
                "image_position_scope", "hook_boundary") if field in route_info}
            provenance = {"sourceArtifact": f"sae_decoder_qa_v{version}/runs/{run}/cases/{case_id}/attributions.pt",
                          "artifactSha256": artifact_digest, "resultSha256": sha256(result_path),
                          "contractSha256": result["contract_sha256"], "nativeHook": result["hook_module"],
                          "nativeGrid": list(signed.shape), "spatialBranch": layout["spatial_branch"],
                          "originalToDisplay": layout["original_to_display"], "featureIds": ids,
                          "positionMaskSha256": tensor_sha256(layout["positions"]),
                          "signedMapSha256": tensor_sha256(signed), "observationStage": "llm_decoder",
                          "dictionarySource": dictionary_source,
                          "featureSelection": "Same-example top-eight positive global feature IDs; exploratory, without bbox-based selection"}
            methods.append({
                "id": key, "label": label, "description": f"Decoder {layer} · {len(ids)} selected features." + transfer_note,
                "views": [
                    {"type": "spatial", "title": "Positive answer-contrast contribution", "values": signed.clamp_min(0).tolist(),
                     "image": native_image, "unit": "answer-contrast attribution", "signed": False,
                     "description": f"Positive gradient × feature contribution toward {qa}.",
                     "provenance": provenance},
                    {"type": "transition", "title": "Measured effect of deleting the feature group", "x": [qa],
                     "baseline": baseline, "series": [
                         {"label": f"Delete selected {len(ids)} features", "values": [after], "role": "measured"},
                         {"label": "Random deletion · mean of 3", "values": [mean(float(row["mean_contrast"]) for row in controls)], "role": "control"},
                     ], "unit": "answer contrast", "defaultIndex": 0, "xLabel": "Answer contrast",
                     "description": "Mean-token logP(reference answer) minus mean-token logP(foil). "
                                    "Random groups match feature-ID count, not perturbation magnitude. "
                                    "These are measured candidate scores; no post-deletion generated answer is recorded.",
                     "provenance": {"randomAfter": [float(row["mean_contrast"]) for row in controls],
                                    "randomFeatureIds": [row["budgets"]["canonical"]["feature_ids"] for row in controls],
                                    "baselineGeneratedAnswer": result["free_generation"]["text"],
                                    "targetFeatureIds": ids, "resultSha256": sha256(result_path)}},
                    {"type": "spatial", "title": "Signed answer-contrast contribution", "values": signed.tolist(),
                     "image": native_image, "unit": "answer-contrast attribution", "signed": True,
                     "description": f"Positive values support {case['canonical_answer']}; negative values support "
                                    f"{case['distractor_answer']} in the local gradient estimate. The deletion panel measures the finite effect.",
                     "provenance": provenance},
                ],
            })
        case = canonical_case
        original = original_image(case["image_id"], case["raw_image_sha256"], args, [case["bbox_xywh"]], "Question target")
        results.append({
            "id": "sae-decoder-" + case_id, "family": "sae", "title": f"Decoder features · {title}",
            "model": "Five pretrained VLM decoder configurations", "dataset": "COCO 2017 validation photograph",
            "prompt": case["question"], "target": case["canonical_answer"], "targetLabel": "Reference answer",
            "metric": "Reference-versus-foil answer contrast",
            "description": f"Reference answer: {case['canonical_answer']}; foil: {case['distractor_answer']}. "
                           "Compare question-conditioned attributions of decoder image-token features and measured deletion effects.",
            "image": original, "defaultMethods": ["qwen25", "llava", "paligemma"],
            "source": report_source("Report decoder QA experiment: five fixed pretrained decoder SAE configurations, "
                                    "three illustrated questions, and executed feature deletions with three random controls. "
                                    "Displayed maps reaggregate the exact deleted feature group from saved signed contributions."),
            "methods": methods, "provenance": {"caseId": case_id, "questionSource": case["source"]["kind"],
                                                "mapArtifactSha256": maps_digest},
        })
    return results, {"artifact": "sae_decoder_qa_v2/figures/sae-decoder-qa-attribution-maps.pt",
                     "sha256": maps_digest, "figureManifestSha256": sha256(figures / "sae-decoder-qa-attribution.json"),
                     "panelsExported": 15}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-cache", type=Path, default=CACHE / "sae_visual_comparison_v4/visual_cases.pt")
    parser.add_argument("--selection", type=Path, default=CACHE / "sae_visual_comparison_v2/display_selection.json")
    parser.add_argument("--decoder-v1", type=Path, default=CACHE / "sae_decoder_qa_v1")
    parser.add_argument("--decoder-v2", type=Path, default=CACHE / "sae_decoder_qa_v2")
    parser.add_argument("--originals", type=Path, default=CACHE.parent / "datasets/sae_report_v1/coco2017/val2017")
    parser.add_argument("--annotations", type=Path, default=CACHE.parent / "datasets/sae_report_v1/coco2017/annotations/instances_val2017.json")
    parser.add_argument("--output", type=Path, default=ROOT / "explorer/data/sae-examples.json")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "demos/assets/images/explorer_sae")
    args = parser.parse_args()
    args.image_dir = args.image_dir.resolve()
    require(args.image_dir.is_relative_to(ROOT / "demos/assets/images"), "Exported images must live inside demos/assets/images")
    torch.set_num_threads(1)
    with torch.no_grad():
        vision, vision_provenance = vision_cases(args)
        decoder, decoder_provenance = decoder_cases(args)
    bundle = {"schema": 1, "cases": vision + decoder, "provenance": {
        "producer": "explorer/build_report_examples.py", "modelInference": False, "training": False,
        "vision": vision_provenance, "decoder": decoder_provenance,
        "validation": "Source hashes, native RGB/box geometry, spatial masks, executed feature IDs, raw signed maps and score differences checked",
        "imageEncoding": "Original JPEG bytes preserved; native RGB previews quantized to JPEG without geometric changes",
    }}
    encoded = json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    require("/bigdata/" not in encoded and "/data/gexinh/" not in encoded, "Local cache path leaked into browser data")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    print(json.dumps({"cases": len(bundle["cases"]), "visionPanels": 24, "decoderPanels": 15,
                      "jsonBytes": args.output.stat().st_size, "modelInference": False}))


if __name__ == "__main__":
    main()
