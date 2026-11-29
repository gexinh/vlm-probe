import { spatialKey } from "./spatial.js";

const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });

export function scopeLabel(view) {
  if (!Number.isFinite(view.layer)) return "Recorded map";
  return view.scope === "propagated" ? `Across L${view.startLayer ?? 0}–${view.layer}` : `Layer ${view.layer}`;
}

/** Compare spatial concentration without turning it into a method-quality ranking. */
export function compareLocalization(maps) {
  const groups = new Map();
  for (const { method, view, image } of maps) {
    const measured = view.localization;
    if (!measured) continue;
    const key = JSON.stringify([view.scope, view.startLayer, view.layer, spatialKey(view, image), image?.boxes, measured.region]);
    if (!groups.has(key)) groups.set(key, { label: scopeLabel(view), areaFraction: measured.areaFraction, rows: [] });
    groups.get(key).rows.push({ method, view, measured });
  }
  return groups.size ? { groups: [...groups.values()] } : null;
}

function node(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

export function renderAttentionSummary(container, result, onInspect) {
  container.replaceChildren();
  container.hidden = !result;
  if (!result) return;
  container.className = "attention-statistics";
  container.append(node("h3", "", "Signal inside the target region"),
    node("p", "attention-stat-note", "Spatial concentration in this example. Positive and negative attribution are reported separately."));
  for (const group of result.groups) {
    const section = node("div", "attention-stat-group");
    section.append(node("p", "attention-stat-scope", `${group.label} · target covers ${percent.format(group.areaFraction)} of the grid`));
    const list = node("div", "attention-stat-list");
    for (const { method, view, measured } of group.rows) {
      const button = node("button", "attention-stat-row");
      button.type = "button";
      button.addEventListener("click", () => onInspect(method.id));
      button.append(node("strong", "", method.label));
      if (measured.zeroMap) button.append(node("span", "", "Measured zero map"));
      else if (view.signed && measured.positiveRegionFraction !== undefined) {
        const share = value => value === null ? "none" : percent.format(value);
        button.append(node("span", "", `Positive: ${share(measured.positiveRegionFraction)} · Negative: ${share(measured.negativeRegionFraction)}`));
      } else button.append(node("span", "", percent.format(measured.massFraction)));
      list.append(button);
    }
    section.append(list);
    container.append(section);
  }
}
