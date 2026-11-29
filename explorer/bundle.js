export const families = {
  attention: {
    label: "Attention", icon: "◉", color: "#365bcc",
    description: "Compare where attention and attribution concentrate on the same input.",
  },
  lens: {
    label: "Lens", icon: "◇", color: "#714eb3",
    description: "Trace which tokens become readable across layers and positions.",
  },
  causal: {
    label: "Causal", icon: "⇄", color: "#a2494d",
    description: "Compare how interventions change a selected answer score.",
  },
  sae: {
    label: "Sparse autoencoders", icon: "⠿", color: "#24766c",
    description: "Inspect sparse features, reconstruction fidelity, and the effects of feature edits.",
  },
};

function ensure(condition, context, expectation) {
  if (!condition) throw new Error(`${context} needs ${expectation}.`);
}

const nonempty = value => typeof value === "string" && value.trim().length > 0;
const scalar = value => value === null || Number.isFinite(value);
const label = value => typeof value === "string" || Number.isFinite(value);
const tableCell = value => scalar(value) || typeof value === "string" || typeof value === "boolean";
const seq = (value, valid) => Array.isArray(value) && value.length > 0 && value.every(valid);
const sameLength = (value, count, valid) => Array.isArray(value) && value.length === count && value.every(valid);
const localAsset = /^\.\.\/(?:demos\/assets\/images|docs\/assets\/tutorials)\/[\w./-]+\.(?:png|jpe?g|webp)$/i;
const dataImage = /^data:image\/(?:png|jpeg|webp);base64,[a-z0-9+/=\r\n]+$/i;
const validPath = /^(?:demos|docs)\/[\w./-]+(?:#[\w-]+)?$/;
const fraction = value => Number.isFinite(value) && value >= 0 && value <= 1;

function within(box, image) {
  return box && [box.x, box.y, box.width, box.height].every(Number.isFinite)
    && box.x >= 0 && box.y >= 0 && box.width > 0 && box.height > 0
    && box.x + box.width <= image.width + .01 && box.y + box.height <= image.height + .01;
}

function imageSpec(image, context, imported) {
  ensure(image && typeof image.src === "string" && (dataImage.test(image.src)
    || (!imported && localAsset.test(image.src) && !image.src.slice(3).split("/").includes(".."))),
  context, imported ? "an embedded PNG, JPEG, or WebP image" : "a supported image source");
  ensure(Number.isFinite(image.width) && image.width > 0 && Number.isFinite(image.height) && image.height > 0,
    context, "positive width and height");
  if (image.content !== undefined) ensure(within(image.content, image), context, "a content rectangle inside its frame");
  if (image.background !== undefined) ensure(/^#[a-f0-9]{6}$/i.test(image.background), context, "a hex background color");
  if (image.boxes !== undefined) {
    ensure(Array.isArray(image.boxes) && image.boxes.every(box => within(box, image)), context, "regions inside its frame");
  }
}

function annotationSpec(annotation, context) {
  ensure(annotation && nonempty(annotation.region)
    && sameLength(annotation.gridShape, 2, n => Number.isSafeInteger(n) && n > 0),
  context, "an annotation label and a native grid shape");
  const size = annotation.gridShape[0] * annotation.gridShape[1];
  ensure(Array.isArray(annotation.targetPatches) && Number.isSafeInteger(size)
    && annotation.targetPatches.every(n => Number.isSafeInteger(n) && n >= 0 && n < size)
    && new Set(annotation.targetPatches).size === annotation.targetPatches.length,
  context, "unique target patch indices within the native grid");
}

function localizationSpec(result, context) {
  ensure(result && nonempty(result.region) && fraction(result.massFraction) && fraction(result.areaFraction)
    && typeof result.zeroMap === "boolean",
  context, "a localization region, measured shares and a signal flag");
  for (const field of ["positiveRegionFraction", "negativeRegionFraction", "negativeMassFraction"]) {
    if (result[field] !== undefined) ensure(result[field] === null || fraction(result[field]),
      context, `a measured fraction or null for ${field}`);
  }
}

function validateView(view, context, imported) {
  ensure(view && nonempty(view.title), context, "a view title");
  if (view.image !== undefined) imageSpec(view.image, context, imported);
  if (view.bounds !== undefined) {
    ensure(sameLength(view.bounds, 2, Number.isFinite) && view.bounds[0] <= view.bounds[1], context, "ordered finite bounds");
  }
  switch (view.type) {
    case "spatial":
      ensure(seq(view.values, row => seq(row, scalar)) && view.values.every(row => row.length === view.values[0].length),
        context, "a rectangular grid of numbers or nulls");
      if (view.localization !== undefined) localizationSpec(view.localization, context);
      if (view.scope !== undefined) ensure(["single", "propagated"].includes(view.scope), context, "a valid layer scope");
      if (view.layer !== undefined) ensure(Number.isSafeInteger(view.layer) && view.layer >= 0,
        context, "a nonnegative integer layer");
      if (view.startLayer !== undefined) ensure(Number.isSafeInteger(view.startLayer) && view.startLayer >= 0
        && Number.isSafeInteger(view.layer) && view.startLayer <= view.layer, context, "an ordered layer range");
      if (view.patchTokens !== undefined) {
        ensure(view.patchTokens && typeof view.patchTokens === "object" && !Array.isArray(view.patchTokens), context, "patch token records");
        for (const [key, record] of Object.entries(view.patchTokens)) {
          ensure(/^(0|[1-9]\d*)$/.test(key) && Number(key) < view.values.length * view.values[0].length
            && seq(record.pieces, piece => piece === null || typeof piece === "string")
            && sameLength(record.cosines, record.pieces.length, score => Number.isFinite(score)
              && score >= -1.00001 && score <= 1.00001), context, "aligned words and cosine scores at valid patches");
          if (record.ids !== undefined) ensure(sameLength(record.ids, record.pieces.length,
            id => Number.isSafeInteger(id) && id >= 0), context, "aligned vocabulary token IDs");
        }
      }
      break;
    case "matrix":
      ensure(seq(view.rows, label) && seq(view.columns, label)
        && sameLength(view.values, view.rows.length, row => sameLength(row, view.columns.length, scalar)),
      context, "a matrix matching its row and column labels");
      break;
    case "series":
      ensure(seq(view.x, label) && seq(view.series, s => s && nonempty(s.label) && sameLength(s.values, view.x.length, scalar)),
        context, "traces with values for each x coordinate");
      break;
    case "bars":
      ensure(seq(view.entries, entry => entry && nonempty(entry.label) && scalar(entry.value)),
        context, "labeled entries with numeric or missing values");
      break;
    case "tokens":
      ensure(seq(view.rows, label) && seq(view.columns, label)
        && sameLength(view.values, view.rows.length,
          row => sameLength(row, view.columns.length, value => typeof value === "string")),
      context, "token strings matching layer and position labels");
      for (const field of ["targetRanks", "targetLogProbabilities"]) {
        if (view[field] !== undefined) ensure(sameLength(view[field], view.rows.length,
          row => sameLength(row, view.columns.length, value => value === null
            || (Number.isFinite(value) && (field === "targetRanks" ? Number.isSafeInteger(value) && value >= 1 : value <= 0)))),
        context, `valid ${field} matching the token grid`);
      }
      if (view.alternatives !== undefined) {
        ensure(sameLength(view.alternatives, view.rows.length,
          row => sameLength(row, view.columns.length, words => seq(words, word => typeof word === "string"))),
        context, "top vocabulary candidates matching the token grid");
      }
      if (view.alternativeScores !== undefined) {
        ensure(view.alternatives && ["probability", "cosine"].includes(view.scoreUnit)
          && sameLength(view.alternativeScores, view.rows.length, (row) => Array.isArray(row)),
        context, "a score unit and scores for vocabulary candidates");
        view.alternativeScores.forEach(row => ensure(sameLength(row, view.columns.length,
          (scores) => Array.isArray(scores)), context, "scores matching positions"));
        view.alternativeScores.forEach((row, i) => row.forEach((scores, j) =>
          ensure(sameLength(scores, view.alternatives[i][j].length, score => Number.isFinite(score)
            && (view.scoreUnit === "probability" ? score >= 0 && score <= 1 : score >= -1.00001 && score <= 1.00001)),
          context, "valid scores matching the top vocabulary candidates")));
      }
      if (view.targetTokens !== undefined) ensure(sameLength(view.targetTokens, view.columns.length,
        value => typeof value === "string"), context, "one target token per position");
      if (view.defaultColumn !== undefined) ensure(Number.isInteger(view.defaultColumn)
        && view.defaultColumn >= 0 && view.defaultColumn < view.columns.length, context, "a valid default position");
      break;
    case "transition":
      ensure(Number.isFinite(view.baseline) && seq(view.x, label)
        && seq(view.series, item => item && nonempty(item.label)
          && sameLength(item.values, view.x.length, scalar)
          && (item.role === undefined || ["measured", "estimate", "control"].includes(item.role))),
      context, "a finite baseline and aligned intervention scores");
      if (view.display !== undefined) ensure(view.display === "probability", context, "a supported score display");
      if (view.display === "probability") ensure(view.unit === "log probability"
        && view.baseline <= 0 && view.series.every(item => item.values.every(value => value === null || value <= 0)),
      context, "log probabilities, not contrast scores, for probability display");
      if (view.defaultIndex !== undefined) ensure(Number.isInteger(view.defaultIndex)
        && view.defaultIndex >= 0 && view.defaultIndex < view.x.length, context, "a valid default intervention");
      break;
    case "table":
      ensure(seq(view.columns, label) && seq(view.rows, row => sameLength(row, view.columns.length, tableCell)),
        context, "table rows matching the column labels");
      break;
    case "figure":
      ensure(view.image, context, "a figure image");
      break;
    default:
      throw new Error(`${context} has an unknown view type.`);
  }
}

function comparisonSpec(comparison, context, methodIds, imported) {
  ensure(comparison && nonempty(comparison.title), context, "a comparison title");
  if (comparison.metrics !== undefined) {
    ensure(seq(comparison.metrics, metric => metric && nonempty(metric.id) && nonempty(metric.label)
      && ["higher", "lower", "descriptive"].includes(metric.direction)
      && seq(metric.entries, entry => entry && nonempty(entry.label) && scalar(entry.value)
        && (entry.method === undefined || methodIds.has(entry.method)))),
    context, "labeled comparison metrics with measured entries and valid method IDs");
  }
  if (comparison.facts !== undefined) {
    ensure(seq(comparison.facts, fact => fact && nonempty(fact.label) && label(fact.value)
      && (fact.method === undefined || methodIds.has(fact.method))), context, "labeled comparison facts");
  }
  if (comparison.chart !== undefined) {
    ensure(["series", "matrix", "bars", "table"].includes(comparison.chart?.type), context, "a comparable chart");
    validateView(comparison.chart, context, imported);
  }
}

export function validateBundle(bundle, { imported = false } = {}) {
  ensure(bundle?.schema === 1 && seq(bundle.cases, c => c && nonempty(c.id)), "Result file",
    "schema 1 and at least one experiment with an ID");
  const ids = new Set();
  for (const c of bundle.cases) {
    const context = `Experiment “${c.id}”`;
    ensure(!ids.has(c.id), context, "a unique ID");
    ids.add(c.id);
    ensure(Object.hasOwn(families, c.family) && nonempty(c.title), context, "a supported family and a title");
    if (c.image !== undefined) imageSpec(c.image, context, imported);
    if (c.referenceImage !== undefined) imageSpec(c.referenceImage, context, imported);
    if (c.reference !== undefined) ensure(c.reference?.kind === "solid"
      && /^#[a-f0-9]{6}$/i.test(c.reference.color) && nonempty(c.reference.label), context, "a solid reference image");
    if (c.localization !== undefined) annotationSpec(c.localization, context);
    ensure(seq(c.methods, method => method && nonempty(method.id) && nonempty(method.label) && seq(method.views, Boolean)),
      context, "labeled methods with at least one view");
    const methodIds = new Set();
    for (const method of c.methods) {
      const methodContext = `${c.title} / ${method.label}`;
      ensure(!methodIds.has(method.id), methodContext, "a unique method ID");
      methodIds.add(method.id);
      method.views.forEach((view, index) => validateView(view, `${methodContext} / view ${index + 1}`, imported));
    }
    if (c.defaultMethods !== undefined) {
      ensure(seq(c.defaultMethods, id => methodIds.has(id)), context, "default methods from this experiment");
    }
    if (c.comparison !== undefined) comparisonSpec(c.comparison, context, methodIds, imported);
  }
  return bundle.cases;
}

export function sourceHref(source, repository, archived) {
  if (typeof source?.path !== "string" || !validPath.test(source.path) || source.path.split("/").includes("..")) return null;
  const ref = typeof source.commit === "string" && /^[a-f0-9]{7,40}$/i.test(source.commit)
    ? source.commit
    : source.ref === "main" ? "main" : archived ? "059b7df29c51f76a2e3ea3b8f9bd668219adf92d" : "main";
  return `${repository}/blob/${ref}/${source.path}`;
}
