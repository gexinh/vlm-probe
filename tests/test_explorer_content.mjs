import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { validateBundle } from "../explorer/bundle.js";
import { compareLocalization, scopeLabel } from "../explorer/attention-summary.js";
import { signalFocus, spatialKey } from "../explorer/spatial.js";

const image = { src: "data:image/png;base64,AA==", width: 100, height: 100 };
const bundleFor = view => ({
  schema: 1,
  cases: [{ id: "contract", family: "lens", title: "Contract example", image,
    methods: [{ id: "method", label: "Measured method", views: [view] }] }],
});
const accepts = view => validateBundle(bundleFor(view));
const rejects = view => assert.throws(() => accepts(view), Error);
const tokens = () => ({
  type: "tokens", title: "Vocabulary readout", rows: ["L8", "L16"], columns: ["Patch 7", "Patch 8"],
  values: [[" a", "\n"], ["<|im_end|>", ""]], targetTokens: ["Yellow", "Black"],
  targetRanks: [[9, null], [1, 2]], targetLogProbabilities: [[-3, null], [0, -1]], defaultColumn: 1,
});
const alternatives = () => ({ ...tokens(),
  alternatives: [[[" a", "é"], ["\n", " "]], [["<|im_end|>", "Yellow"], ["", "Black"]]],
  alternativeScores: [[[.4, .2], [.3, .1]], [[.8, .1], [.6, .2]]], scoreUnit: "probability",
});
const transition = () => ({
  type: "transition", title: "Measured change", x: [0, 7], unit: "log probability", baseline: -1,
  display: "probability", defaultIndex: 0,
  series: [{ label: "Patched", role: "measured", values: [-2, -.5] },
    { label: "Control", role: "control", values: [null, -1] }],
});
const spatial = () => ({
  type: "spatial", title: "Signed contributions", values: [[2, -3], [0, null]], signed: true,
  layer: 7, scope: "single", localization: { region: "Object", massFraction: .4, areaFraction: .25,
    zeroMap: false, positiveRegionFraction: 1, negativeRegionFraction: 0, negativeMassFraction: .6 },
});

test("token contract preserves raw whitespace, special pieces, missing targets and values", () => {
  const view = tokens();
  const original = structuredClone(view);
  accepts(view);
  assert.deepEqual(view, original);
  assert.equal(view.values[0][1], "\n");
  assert.equal(view.values[1][1], "");
  assert.equal(view.targetLogProbabilities[1][0], 0);
});

test("token coordinates, ranks and log probabilities cannot silently misalign", () => {
  for (const change of [
    v => { v.values.pop(); }, v => { v.values[0].pop(); },
    v => { v.values[0][0] = null; }, v => { v.targetTokens.pop(); },
    v => { v.targetRanks[0][0] = 0; }, v => { v.targetRanks[0][0] = 1.5; },
    v => { v.targetLogProbabilities[0][0] = .01; },
    v => { v.targetLogProbabilities[0][0] = NaN; },
    v => { v.defaultColumn = 2; }, v => { v.defaultColumn = -1; },
  ]) {
    const view = tokens(); change(view); rejects(view);
  }
});

test("Top-k probability and cosine candidates retain their own score contracts", () => {
  const view = alternatives();
  accepts(view);
  // A top-k probability list is a subset; its sum need not equal one.
  assert.ok(Math.abs(view.alternativeScores[0][0].reduce((a, b) => a + b) - .6) < 1e-12);
  const cosine = alternatives();
  cosine.scoreUnit = "cosine";
  cosine.alternativeScores[0][0] = [-1, 1];
  accepts(cosine);
  for (const change of [
    v => { v.alternatives[0][0] = []; },
    v => { v.alternatives[0].pop(); },
    v => { v.alternativeScores[0][0].pop(); },
    v => { v.alternativeScores[0][0][0] = -.01; },
    v => { v.alternativeScores[0][0][0] = 1.1; },
    v => { v.alternativeScores[0][0][0] = Infinity; },
    v => { v.scoreUnit = "rank"; }, v => { delete v.alternatives; },
  ]) {
    const invalid = alternatives(); change(invalid); rejects(invalid);
  }
});

test("transition probability display requires actual log-probability units", () => {
  accepts(transition());
  for (const change of [
    v => { v.unit = "answer contrast"; },
    v => { v.baseline = .1; }, v => { v.series[0].values[0] = .01; },
    v => { v.series[0].values[0] = Infinity; },
    v => { v.series[0].values.pop(); }, v => { v.series[0].role = "winner"; },
    v => { v.defaultIndex = 2; }, v => { v.display = "softmax"; },
  ]) {
    const view = transition(); change(view); rejects(view);
  }
});

test("signed contrasts remain signed scores and accept operation labels", () => {
  const view = transition();
  delete view.display;
  view.unit = "answer contrast";
  view.x = ["Delete selected features", "Delete random features"];
  view.baseline = -.3;
  view.series = [{ label: "Measured", role: "measured", values: [.25, -.4] },
    { label: "Estimate", role: "estimate", values: [null, -.1] }];
  const original = structuredClone(view);
  accepts(view);
  assert.deepEqual(view, original);
});

test("patch words preserve undecoded token IDs and allow an empty record set", () => {
  const view = spatial();
  view.patchTokens = { "0": { pieces: [null, "▁Blue"], ids: [32040, 10924], cosines: [.1, -.2] } };
  accepts(view);
  assert.equal(view.patchTokens["0"].pieces[0], null);
  assert.equal(view.patchTokens["0"].ids[0], 32040);
  accepts({ ...spatial(), patchTokens: {} });
  for (const record of [
    { "01": { pieces: ["word"], cosines: [.1] } },
    { "4": { pieces: ["word"], cosines: [.1] } },
    { "0": { pieces: ["word"], ids: [], cosines: [.1] } },
    { "0": { pieces: ["word"], ids: [-1], cosines: [.1] } },
    { "0": { pieces: ["word"], cosines: [1.5] } },
  ]) rejects({ ...spatial(), patchTokens: record });
});

test("localization fractions and propagation layer bounds are validated", () => {
  accepts(spatial());
  accepts({ ...spatial(), scope: "propagated", startLayer: 0, layer: 31 });
  for (const field of ["positiveRegionFraction", "negativeRegionFraction", "negativeMassFraction"]) {
    for (const value of [NaN, Infinity, -0.01, 1.01]) {
      const view = spatial(); view.localization[field] = value; rejects(view);
    }
    const missing = spatial(); missing.localization[field] = null; accepts(missing);
  }
  for (const fields of [{ scope: "other" }, { layer: -1 }, { layer: 1.5 },
    { scope: "propagated", startLayer: 8, layer: 7 }, { startLayer: -1 }]) {
    rejects({ ...spatial(), ...fields });
  }
});

test("image frame, padding and reference remain intact through both bundle paths", () => {
  const bundle = bundleFor(spatial());
  bundle.cases[0].image = { ...image, content: { x: 0, y: 20, width: 100, height: 60 },
    boxes: [{ x: 40, y: 30, width: 20, height: 15 }] };
  bundle.cases[0].reference = { kind: "solid", color: "#808080", label: "Gray donor" };
  const original = structuredClone(bundle);
  validateBundle(bundle);
  validateBundle(bundle, { imported: true });
  assert.deepEqual(bundle, original);
  const local = structuredClone(bundle);
  local.cases[0].image.src = "../demos/assets/images/example.jpg";
  validateBundle(local);
  assert.throws(() => validateBundle(local, { imported: true }));
  const invalid = structuredClone(bundle);
  invalid.cases[0].image.boxes[0].width = 100;
  assert.throws(() => validateBundle(invalid));
});

test("localization keeps input order and separates single-layer from propagated results", () => {
  const first = { method: { id: "a", label: "First" }, view: spatial(), image };
  const higher = { method: { id: "b", label: "Second" }, view: spatial(), image };
  higher.view.localization.massFraction = .9;
  const propagated = { method: { id: "c", label: "Stack" }, view: { ...spatial(), scope: "propagated", startLayer: 0 }, image };
  const result = compareLocalization([first, higher, propagated]);
  assert.equal(result.groups.length, 2);
  assert.deepEqual(result.groups[0].rows.map(row => row.method.id), ["a", "b"]);
  assert.equal(result.groups[1].label, "Across L0–7");
  assert.equal(scopeLabel(first.view), "Layer 7");
  assert.equal(scopeLabel({}), "Recorded map");
  assert.equal(result.groups[0].rows[0].measured.positiveRegionFraction, 1);
  assert.equal(result.groups[0].rows[0].measured.negativeRegionFraction, 0);
  assert.ok(!Object.hasOwn(result, "leaders"));
});

test("focus uses absolute mass, keeps threshold ties and distinguishes missing/zero", () => {
  const focus = signalFocus([[6, -3], [1, null]], .75);
  assert.deepEqual([...focus.indices], [0, 1]);
  assert.ok(Math.abs(focus.covered - .9) < 1e-12);
  const ties = signalFocus([[5, -5, 1]], .5);
  assert.deepEqual([...ties.indices], [0, 1]);
  assert.equal(ties.peak, null);
  assert.equal(signalFocus([[0, null]], .5).indices.size, 0);
  // Hover synchronization must never merge a cropped and uncropped frame.
  assert.notEqual(spatialKey(spatial(), image),
    spatialKey(spatial(), { ...image, content: { x: 0, y: 20, width: 100, height: 60 } }));
});

test("published bundle validates and all signed region shares match the underlying maps", async () => {
  const bundle = JSON.parse(await readFile(new URL("../explorer/data/examples.json", import.meta.url), "utf8"));
  const cases = validateBundle(bundle);
  assert.deepEqual(new Set(cases.map(c => c.family)), new Set(["attention", "lens", "causal", "sae"]));
  for (const c of cases.filter(c => c.family === "attention")) {
    const target = new Set(c.localization.targetPatches);
    for (const method of c.methods) {
      for (const view of method.views.filter(v => v.type === "spatial")) {
        const values = view.values.flat();
        for (const [field, sign] of [["positiveRegionFraction", 1], ["negativeRegionFraction", -1]]) {
          const mass = values.map(value => Math.max(sign * value, 0));
          const total = mass.reduce((a, b) => a + b, 0);
          const expected = total ? mass.reduce((sum, value, i) => sum + (target.has(i) ? value : 0), 0) / total : null;
          const actual = view.localization[field];
          if (expected === null) assert.equal(actual, null);
          else assert.ok(Math.abs(actual - expected) < 1e-10, `${c.id}/${method.id}/${field}`);
        }
      }
    }
  }
});
