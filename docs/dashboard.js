"use strict";

const byId = (id) => document.getElementById(id);
const write = (id, value) => { byId(id).textContent = value; };
const count = new Intl.NumberFormat("en-US");
const fixed = (value, digits = 2) => value == null ? "—" : value.toFixed(digits);
const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
const PAGE_SIZE = 10;
const DEFAULT_THRESHOLD = 0.5;
const RUNTIME_SCALE = 2;
const diagnosisLabels = {
  island_excess_mandatory_Pmin: "Online generator minimums exceed island demand plus allowable losses",
  load_island_without_generator: "Load island without generation",
  thermal_limits_implicated: "Branch thermal ratings implicated",
  island_insufficient_Pmax: "Island generators lack active and reactive capacity",
  solver_outcome_unresolved: "Unresolved solver failure",
};

function quantile(values, fraction) {
  const sorted = values.toSorted((a, b) => a - b);
  const index = (sorted.length - 1) * fraction;
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (index - lower);
}

function classification(cases, cutoff) {
  const matrix = {tp: 0, fp: 0, fn: 0, tn: 0};
  for (const record of cases) {
    const prediction = record.probability >= cutoff;
    if (record.pmFeasible) {
      matrix[prediction ? "tp" : "fn"] += 1;
    } else {
      matrix[prediction ? "fp" : "tn"] += 1;
    }
  }
  return matrix;
}

function objectiveErrors(jointlyFeasible) {
  return jointlyFeasible.flatMap((record) => record.objectiveError == null ? [] : [Math.abs(record.objectiveError)]);
}

function renderOverview(cases) {
  const branches = cases.filter((record) => record.type === "branch").length;
  const jointlyFeasible = cases.filter((record) => record.pmFeasible && record.probability >= DEFAULT_THRESHOLD);
  const errors = objectiveErrors(jointlyFeasible);
  const failures = cases.filter((record) => !record.pmFeasible);
  const {tn} = classification(cases, DEFAULT_THRESHOLD);

  write("case-count", count.format(cases.length));
  write("case-split", `${branches} branch / ${cases.length - branches} generator`);
  write("median-speedup", `${quantile(cases.map((record) => record.pmSeconds / record.modelSeconds), 0.5).toFixed(2)}×`);
  write("objective-mape", `${mean(errors).toFixed(2)}%`);
  write("objective-cohort", `${errors.length} jointly feasible classifications`);
  write("default-recall", `${(100 * tn / failures.length).toFixed(1)}%`);
  write("default-detected", `${tn} of ${failures.length} at the 0.50 cutoff`);

  write("audit-passed", `${cases.filter((record) => record.passesAudit).length} of ${cases.length}`);
  write("failed-count", `${failures.length} cases`);
  for (const [prefix, group] of [["joint", jointlyFeasible], ["failed", failures]]) {
    write(`${prefix}-p`, mean(group.map((record) => record.meanP)).toFixed(2));
    write(`${prefix}-q`, mean(group.map((record) => record.meanQ)).toFixed(2));
  }

  const diagnoses = new Map();
  for (const record of failures) {
    diagnoses.set(record.diagnosis, (diagnoses.get(record.diagnosis) ?? 0) + 1);
  }
  const rows = [...diagnoses].sort((a, b) => b[1] - a[1]).map(([diagnosis, total]) => {
    const item = document.createElement("li");
    const label = document.createElement("span");
    const number = document.createElement("strong");
    const track = document.createElement("div");
    const bar = document.createElement("span");
    label.textContent = diagnosisLabels[diagnosis] ?? diagnosis;
    number.textContent = count.format(total);
    track.className = "diagnosis-bar";
    track.setAttribute("aria-hidden", "true");
    bar.style.width = `${100 * total / failures.length}%`;
    track.append(bar);
    item.append(label, number, track);
    const illustration = byId(`example-${diagnosis}`);
    if (illustration) item.append(illustration.content.cloneNode(true));
    return item;
  });
  byId("diagnoses").replaceChildren(...rows);
}

function renderMatrix(cases, cutoff) {
  const matrix = classification(cases, cutoff);
  for (const [cell, total] of Object.entries(matrix)) write(cell, count.format(total));

  const denominator = matrix.tn + matrix.fp;
  const recall = 100 * matrix.tn / denominator;
  write("matrix-note", `${recall.toFixed(1)}% infeasible recall · GridSFM flagged ${matrix.tn} of ${denominator} PowerModels failures. Every cutoff uses the same 899 outages.`);
  write("explorer-cutoff", `GridSFM feasibility-score cutoff ${cutoff.toFixed(2)} (0–1 scale)`);
}

function setupScoreFigures(cases) {
  const positive = cases.filter((record) => record.pmFeasible).length;
  const negative = cases.length - positive;
  const ordered = cases.toSorted((a, b) => b.probability - a.probability);
  const point = (fp, tp) => [46 + 304 * fp / negative, 198 - 180 * tp / positive];
  const segments = ["M46 198"];
  let fp = 0;
  let tp = 0;
  let previousFp = 0;
  let previousTp = 0;
  let area = 0;

  for (const [index, record] of ordered.entries()) {
    fp += Number(!record.pmFeasible);
    tp += Number(record.pmFeasible);
    if (ordered[index + 1]?.probability === record.probability) continue;
    segments.push(`L${point(fp, tp).join(" ")}`);
    area += (fp - previousFp) * (tp + previousTp) / 2;
    previousFp = fp;
    previousTp = tp;
  }
  byId("roc-curve").setAttribute("d", segments.join(" "));
  write("roc-auc", `AUC ${(area / (positive * negative)).toFixed(4)}`);

  const rocCutoff = byId("roc-cutoff");
  function updateRoc() {
    const cutoff = Number(rocCutoff.value);
    const matrix = classification(cases, cutoff);
    const [x, y] = point(matrix.fp, matrix.tp);
    byId("roc-marker").setAttribute("cx", x);
    byId("roc-marker").setAttribute("cy", y);
    write("roc-readout", `Cutoff ${cutoff.toFixed(3)} · ${matrix.tp} of ${positive} accepted references and ${matrix.fp} of ${negative} reference failures called feasible by GridSFM.`);
  }
  rocCutoff.addEventListener("input", updateRoc);
  updateRoc();

  const baseline = byId("brier-probability");
  const observed = positive / cases.length;
  const modelBrier = mean(cases.map((record) => (record.probability - Number(record.pmFeasible)) ** 2));
  write("brier-model-value", modelBrier.toFixed(4));
  byId("brier-model-bar").style.width = `${100 * modelBrier}%`;

  function updateBrier() {
    const probability = Number(baseline.value) / 100;
    const score = observed * (1 - probability) ** 2 + (1 - observed) * probability ** 2;
    write("brier-probability-value", `${(100 * probability).toFixed(2)}%`);
    write("brier-baseline-value", score.toFixed(4));
    byId("brier-baseline-bar").style.width = `${100 * score}%`;
  }

  function resetBrier() {
    baseline.value = (100 * observed).toFixed(2);
    updateBrier();
  }
  baseline.addEventListener("input", updateBrier);
  byId("brier-reset").addEventListener("click", resetBrier);
  resetBrier();
}

function renderRuntime(cases, statistic) {
  const summarize = statistic === "mean" ? mean : (values) => quantile(values, statistic === "median" ? 0.5 : 0.95);
  for (const [key, field] of [["pm", "pmSeconds"], ["model", "modelSeconds"]]) {
    const seconds = summarize(cases.map((record) => record[field]));
    write(`${key}-runtime`, `${seconds.toFixed(3)} s`);
    byId(`${key}-bar`).style.width = `${100 * seconds / RUNTIME_SCALE}%`;
  }
}

function svg(tag, attributes, label = "") {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.textContent = label;
  return element;
}

function setupRuntimePlot(cases) {
  const plot = byId("runtime-plot");
  const dataLayer = byId("runtime-plot-data");
  const selection = byId("runtime-plot-selection");
  const type = byId("runtime-outage-type");
  const scale = byId("runtime-scale");
  const cursor = byId("runtime-cursor");
  const frame = {left: 58, right: 731, top: 25, bottom: 227};
  const series = [["pmSeconds", "runtime-pm"], ["modelSeconds", "runtime-model"]];
  const ordered = cases.toSorted((a, b) => a.type.localeCompare(b.type) || a.id - b.id);
  let visible = ordered;

  function y(seconds) {
    const fraction = scale.value === "log" ? Math.log2(seconds / 0.25) / 8 : seconds / 64;
    return frame.bottom - fraction * (frame.bottom - frame.top);
  }

  function x(index) {
    return frame.left + index * (frame.right - frame.left) / Math.max(1, visible.length - 1);
  }

  function selectOutage(index) {
    const record = visible[index];
    const position = x(index);
    cursor.value = index + 1;
    write("runtime-case", caseName(record));
    write("runtime-pm-value", `${fixed(record.pmSeconds, 3)} s`);
    write("runtime-model-value", `${fixed(record.modelSeconds, 3)} s`);
    cursor.setAttribute("aria-valuetext", `${caseName(record)}, PowerModels ${fixed(record.pmSeconds, 3)} seconds, GridSFM ${fixed(record.modelSeconds, 3)} seconds`);
    selection.replaceChildren(
      svg("line", {x1: position, x2: position, y1: frame.top, y2: frame.bottom, class: "runtime-guide"}),
      ...series.map(([field, className]) => svg("circle", {cx: position, cy: y(record[field]), r: 4.5, class: `runtime-highlight ${className}`})),
    );
  }

  function renderPlot(index) {
    const yTicks = scale.value === "log" ? [0.25, 1, 4, 16, 64] : [0, 16, 32, 48, 64];
    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((fraction) => Math.round(fraction * (visible.length - 1)));
    const horizontal = yTicks.flatMap((value) => [
      svg("line", {x1: frame.left, x2: frame.right, y1: y(value), y2: y(value), class: "runtime-gridline"}),
      svg("text", {x: frame.left - 8, y: y(value) + 4, "text-anchor": "end"}, value),
    ]);
    const vertical = xTicks.flatMap((value) => [
      svg("line", {x1: x(value), x2: x(value), y1: frame.top, y2: frame.bottom, class: "runtime-gridline"}),
      svg("text", {x: x(value), y: frame.bottom + 18, "text-anchor": "middle"}, value + 1),
    ]);
    const dots = series.map(([field, className]) => {
      const coordinates = visible.map((record, offset) => `M${x(offset).toFixed(2)},${y(record[field]).toFixed(2)}h.01`);
      return svg("path", {d: coordinates.join(" "), class: `runtime-dots ${className}`});
    });
    dataLayer.replaceChildren(
      ...horizontal, ...vertical,
      svg("path", {d: `M${frame.left},${frame.top}V${frame.bottom}H${frame.right}`, class: "runtime-axes"}),
      svg("text", {x: frame.left, y: 13}, "Seconds"),
      svg("text", {x: (frame.left + frame.right) / 2, y: 271, "text-anchor": "middle"}, "Outage position in selected group"),
      ...dots,
    );
    selectOutage(index);
  }

  function inspectPointer(event) {
    const rectangle = plot.getBoundingClientRect();
    const position = (event.clientX - rectangle.left) * plot.viewBox.baseVal.width / rectangle.width;
    if (position < frame.left || position > frame.right) return;
    const index = Math.round((position - frame.left) * (visible.length - 1) / (frame.right - frame.left));
    selectOutage(index);
  }

  type.addEventListener("change", () => {
    visible = type.value === "all" ? ordered : ordered.filter((record) => record.type === type.value);
    cursor.max = visible.length;
    renderPlot(0);
  });
  scale.addEventListener("change", () => renderPlot(Number(cursor.value) - 1));
  cursor.addEventListener("input", () => selectOutage(Number(cursor.value) - 1));
  plot.addEventListener("pointermove", inspectPointer);
  plot.addEventListener("pointerdown", inspectPointer);
  renderPlot(0);
}

function setupObjectiveFigure(cases) {
  const tolerance = byId("objective-tolerance");
  const errors = objectiveErrors(cases.filter((record) => record.pmFeasible && record.probability >= DEFAULT_THRESHOLD));

  function renderObjective() {
    const limit = Number(tolerance.value);
    const within = errors.filter((error) => error <= limit).length;
    const share = 100 * within / errors.length;
    write("objective-share", `${share.toFixed(1)}%`);
    write("objective-count", `${count.format(within)} of ${count.format(errors.length)} paired cases`);
    byId("objective-bar").style.width = `${share}%`;
  }

  tolerance.addEventListener("change", renderObjective);
  renderObjective();
}

function statusTag(label, type) {
  const tag = document.createElement("span");
  tag.className = `tag ${type}`;
  tag.textContent = label;
  return tag;
}

function caseName(record) {
  const type = record.type === "branch" ? "Branch" : "Generator";
  return `${type} ${record.id}`;
}

const caseKey = (record) => `${record.type}-${record.id}`;
const auditHref = (record) => `?audit-outage=${caseKey(record)}#audit-prediction`;
const auditMagnitude = new Intl.NumberFormat("en-US", {maximumSignificantDigits: 5});
const auditTick = new Intl.NumberFormat("en-US", {notation: "compact"});
const auditRatio = ({value, tolerance}) => (value ?? 0) / tolerance;

function auditChecks(record) {
  const audit = record.audit ?? {};
  // Case500 uses a 100 MVA base. Audit thresholds are in audit_gridsfm_case500.py.
  return [
    {label: "Nodal active power (P)", quantity: "residual", value: record.maxP, tolerance: 0.01, unit: "MW", affected: audit.pBusCount, component: "bus", plural: "buses"},
    {label: "Nodal reactive power (Q)", quantity: "residual", value: record.maxQ, tolerance: 0.01, unit: "MVAr", affected: audit.qBusCount, component: "bus", plural: "buses"},
    {label: "Branch thermal rating", quantity: "overload", value: audit.thermalExcess, tolerance: 0.001, unit: "MVA", affected: record.overloads, component: "branch", plural: "branches", loggedExcess: true},
    {label: "Generator active power (P)", quantity: "bound excess", value: audit.generatorPExcess, tolerance: 0.001, unit: "MW", affected: audit.generatorPCount, component: "generator", plural: "generators"},
    {label: "Generator reactive power (Q)", quantity: "bound excess", value: audit.generatorQExcess, tolerance: 0.001, unit: "MVAr", affected: audit.generatorQCount, component: "generator", plural: "generators"},
    {label: "Bus voltage magnitude", quantity: "bound excess", value: audit.voltageExcess, tolerance: 1e-5, unit: "p.u.", affected: audit.voltageCount, component: "bus", plural: "buses", loggedExcess: true},
    {label: "Branch angle difference", quantity: "bound excess", value: audit.angleExcess, tolerance: 1e-5 * 180 / Math.PI, unit: "°", affected: audit.angleCount, component: "branch", plural: "branches", loggedExcess: true},
    {label: "Independent AC flow consistency", quantity: "discrepancy", value: audit.flowDiscrepancy, tolerance: 0.1, unit: "MW or MVAr"},
  ];
}

function auditFailureSummary(checks) {
  const failures = checks.filter((check) => auditRatio(check) > 1).length;
  const unavailable = checks.filter(({value}) => value == null).length;
  return `${failures} of ${checks.length} checks failed${unavailable ? ` · ${unavailable} unavailable` : ""}`;
}

function renderAuditValue(check, decades, method) {
  const cell = document.createElement("div");
  cell.className = "audit-value";
  cell.setAttribute("role", "group");
  cell.setAttribute("aria-label", method);
  if (!check) {
    cell.append(statusTag("Unavailable", ""));
    return cell;
  }
  const {quantity, value, unit, affected, component, plural, loggedExcess} = check;
  const ratio = auditRatio(check);
  const failed = ratio > 1;
  const status = value == null ? "Unavailable" : failed ? "Fail" : "Pass";
  const tone = {Pass: "good", Fail: "warn", Unavailable: ""};
  const details = document.createElement("p");
  const track = document.createElement("div");
  details.className = "audit-check-details";
  const magnitude = value > 0 && value < 0.0001 ? value.toExponential(3) : auditMagnitude.format(value);
  const maximum = loggedExcess && value === 0 ? "No excess above tolerance" : `Max ${quantity} ${magnitude} ${unit}`;
  const components = affected == null ? "" : ` · ${count.format(affected)} ${affected === 1 ? component : plural} over tolerance`;
  details.textContent = value == null ? "Measurement unavailable" : `${maximum}${components}`;
  track.className = "audit-track";
  track.setAttribute("aria-hidden", "true");
  if (failed) {
    const bar = document.createElement("span");
    bar.style.width = `${100 * Math.log10(ratio) / decades}%`;
    track.append(bar);
  }
  cell.append(statusTag(status, tone[status]), details, track);
  return cell;
}

function renderAuditCheck(check, reference, decades) {
  const item = document.createElement("li");
  const heading = document.createElement("div");
  const name = document.createElement("strong");
  const limit = document.createElement("span");
  name.textContent = check.label;
  limit.textContent = `Tolerance ${auditMagnitude.format(check.tolerance)} ${check.unit}`;
  heading.className = "audit-check-heading";
  heading.append(name, limit);

  const columns = document.createElement("div");
  columns.className = "audit-columns";
  columns.append(renderAuditValue(check, decades, "GridSFM"), renderAuditValue(reference, decades, "PowerModels"));
  item.append(heading, columns);
  return item;
}

function setupAuditChart(cases, linkedCase) {
  const type = byId("audit-type");
  const outage = byId("audit-outage");
  const highestRatio = Math.max(...cases.flatMap((record) => [record, record.referenceAudit]
    .filter(Boolean).flatMap((point) => auditChecks(point).map(auditRatio))));
  const decades = Math.max(1, Math.ceil(Math.log10(highestRatio)));
  byId("audit-checks").style.setProperty("--audit-step", `${100 / decades}%`);

  const byType = new Map(["branch", "generator"].map((kind) => [kind, new Map(cases
    .filter((record) => record.type === kind).toSorted((a, b) => a.id - b.id)
    .map((record) => [String(record.id), record]))]));

  function columnHeading(method) {
    const column = document.createElement("div");
    const label = document.createElement("strong");
    const scale = document.createElement("div");
    label.textContent = method;
    scale.className = "audit-scale";
    scale.setAttribute("aria-hidden", "true");
    const ticks = decades >= 6 ? [0, Math.floor(decades / 2), decades] : [0, decades];
    for (const decade of ticks) {
      const tick = document.createElement("span");
      tick.textContent = `${auditTick.format(10 ** decade)}×`;
      tick.style.left = `${100 * decade / decades}%`;
      scale.append(tick);
    }
    column.append(label, scale);
    return column;
  }

  function render() {
    const record = byType.get(type.value).get(outage.value);
    const checks = auditChecks(record);
    const reference = record.referenceAudit ? auditChecks(record.referenceAudit) : [];
    const referenceStatus = byId("audit-reference-status");
    write("audit-case-status", `${caseName(record)} · GridSFM ${auditFailureSummary(checks)}`);
    if (reference.length) {
      referenceStatus.textContent = `PowerModels ${auditFailureSummary(reference)}`;
    } else if (record.pmFeasible) {
      referenceStatus.textContent = "PowerModels accepted a solution. Its audit values are unavailable.";
    } else {
      referenceStatus.textContent = `No accepted PowerModels solution. Solver status was ${record.solverStatus}.`;
    }
    referenceStatus.hidden = false;
    byId("audit-checks").replaceChildren(...checks.map((check, index) => renderAuditCheck(check, reference[index], decades)));
  }

  function selectCase(record) {
    if (record) type.value = record.type;
    outage.replaceChildren(...Array.from(byType.get(type.value).keys(), (id) => new Option(id, id)));
    if (record) outage.value = String(record.id);
    render();
  }

  type.addEventListener("change", () => selectCase());
  outage.addEventListener("change", render);
  byId("audit-columns").replaceChildren(columnHeading("GridSFM prediction"), columnHeading("PowerModels reference"));
  selectCase(linkedCase);
  byId("audit-scale-label").hidden = false;
  byId("audit-controls").disabled = false;
  return selectCase;
}

function setupSeverityPlot(cases) {
  const plot = byId("severity-plot");
  const range = byId("severity-range");
  const outcomes = byId("severity-outcomes");
  const accepted = byId("severity-accepted");
  const failed = byId("severity-failed");
  const cursor = byId("severity-cursor");
  const selection = byId("severity-selection");
  const data = byId("severity-data");
  const link = byId("severity-audit-link");
  const points = cases.filter((record) => Number.isFinite(record.probability)).map((record) => {
    const worst = auditChecks(record).reduce((a, b) => auditRatio(b) > auditRatio(a) ? b : a);
    return {record, worst, ratio: auditRatio(worst)};
  }).filter(({ratio}) => ratio > 0).toSorted((a, b) => a.record.probability - b.record.probability);
  if (!points.length) {
    write("severity-count", "Audit severity data unavailable");
    return;
  }

  const frame = {left: 52, top: 26, bottom: 218};
  let visible = [];
  let positions = [];
  let index = -1;

  function selectPoint(next) {
    if (index === next) return;
    index = next;
    const {record, worst, ratio} = visible[index];
    const {x, y} = positions[index];
    const score = fixed(record.probability, 6);
    const outcome = record.pmFeasible ? "Accepted solution" : "No accepted solution";
    const severity = `${auditMagnitude.format(ratio)}× · ${worst.label}`;
    selection.setAttribute("cx", x);
    selection.setAttribute("cy", y);
    cursor.value = index + 1;
    cursor.setAttribute("aria-valuetext", `${caseName(record)}, score ${score}, ${severity}`);
    write("severity-case", `${caseName(record)} · ${outcome}`);
    write("severity-score", score);
    write("severity-worst", severity);
    link.href = auditHref(record);
  }

  function render() {
    const previous = visible[index];
    const minimumScore = Number(range.value);
    visible = points.filter(({record}) => record.probability >= minimumScore && (record.pmFeasible ? accepted.checked : failed.checked));
    const empty = visible.length === 0;
    write("severity-count", !accepted.checked && !failed.checked
      ? "Select a PowerModels outcome to show outages."
      : empty ? "No outages match the selected score range and outcomes." : `${count.format(visible.length)} of ${count.format(cases.length)} outages shown`);
    plot.toggleAttribute("hidden", empty);
    byId("severity-inspector").hidden = empty;
    cursor.disabled = empty;
    index = -1;
    if (empty) {
      positions = [];
      data.replaceChildren();
      return;
    }

    const ratios = visible.map(({ratio}) => ratio);
    const low = Math.log10(Math.min(...ratios));
    const high = Math.log10(Math.max(...ratios));
    const padding = Math.max(0.04, 0.05 * (high - low));
    const bottom = low - padding;
    const top = high + padding;
    const yTicks = [];
    for (let decade = Math.floor(bottom); decade <= top; decade += 1) {
      yTicks.push(...[1, 2, 5].map((step) => step * 10 ** decade).filter((tick) => {
        const position = Math.log10(tick);
        return position >= bottom && position <= top;
      }));
    }

    const width = Math.max(250, Math.round(plot.clientWidth));
    const right = width - 20;
    plot.setAttribute("viewBox", `0 0 ${width} 270`);
    const x = (score) => frame.left + (score - minimumScore) / (1 - minimumScore) * (right - frame.left);
    const y = (ratio) => frame.bottom - (Math.log10(ratio) - bottom) / (top - bottom) * (frame.bottom - frame.top);
    const xTicks = Array.from({length: 6}, (_, step) => minimumScore + (1 - minimumScore) * step / 5);
    const digits = minimumScore === 0 ? 1 : minimumScore === 0.9 ? 2 : 3;
    const horizontal = yTicks.flatMap((value) => [
      svg("line", {x1: frame.left, x2: right, y1: y(value), y2: y(value), class: "runtime-gridline"}),
      svg("text", {x: frame.left - 6, y: y(value) + 4, "text-anchor": "end"}, `${auditTick.format(value)}×`),
    ]);
    const vertical = xTicks.flatMap((value) => [
      svg("line", {x1: x(value), x2: x(value), y1: frame.top, y2: frame.bottom, class: "runtime-gridline"}),
      svg("text", {x: x(value), y: frame.bottom + 17, "text-anchor": "middle"}, value.toFixed(digits)),
    ]);
    positions = visible.map(({record, ratio}) => ({x: x(record.probability), y: y(ratio)}));
    const dots = visible.map(({record}, offset) => svg("circle", {
      cx: positions[offset].x, cy: positions[offset].y, r: 2.8,
      class: record.pmFeasible ? "severity-accepted" : "severity-failed",
    }));
    data.replaceChildren(
      ...horizontal, ...vertical,
      svg("path", {d: `M${frame.left},${frame.top}V${frame.bottom}H${right}`, class: "runtime-axes"}),
      svg("text", {x: frame.left, y: 14}, "Worst error ÷ tolerance (log scale)"),
      svg("text", {x: (frame.left + right) / 2, y: 257, "text-anchor": "middle"}, "GridSFM feasibility score"),
      ...dots,
    );
    cursor.max = visible.length;
    const defaultPoint = visible.reduce((a, b) => b.ratio > a.ratio ? b : a);
    selectPoint(visible.indexOf(visible.includes(previous) ? previous : defaultPoint));
  }

  function inspectPointer(event) {
    const rect = plot.getBoundingClientRect();
    const x = (event.clientX - rect.left) * plot.viewBox.baseVal.width / rect.width;
    const y = (event.clientY - rect.top) * plot.viewBox.baseVal.height / rect.height;
    let nearest = -1;
    let distance = 16 ** 2;
    for (const [offset, point] of positions.entries()) {
      const squared = (point.x - x) ** 2 + (point.y - y) ** 2;
      if (squared >= distance) continue;
      distance = squared;
      nearest = offset;
    }
    if (nearest !== -1) selectPoint(nearest);
  }

  range.disabled = false;
  outcomes.disabled = false;
  range.addEventListener("change", render);
  outcomes.addEventListener("change", render);
  cursor.addEventListener("input", () => selectPoint(Number(cursor.value) - 1));
  plot.addEventListener("pointermove", inspectPointer);
  plot.addEventListener("pointerdown", inspectPointer);
  new ResizeObserver(render).observe(plot);
  render();
}

function showCase(record, cutoff) {
  write("case-title", caseName(record));
  const details = [
    ["PowerModels solver status", record.solverStatus],
    ["GridSFM prediction", record.probability >= cutoff ? "Feasible" : "Infeasible"],
    ["GridSFM score", fixed(record.probability, 6)],
    ["Max nodal P imbalance", `${fixed(record.maxP)} MW`],
    ["Max nodal Q imbalance", `${fixed(record.maxQ)} MVAr`],
    ["Thermal overloads", record.overloads],
    ["Absolute objective error", record.objectiveError == null ? "Unavailable" : `${fixed(Math.abs(record.objectiveError))}%`],
    ["PowerModels AC-OPF time", `${fixed(record.pmSeconds, 3)} s`],
    ["GridSFM inference time", `${fixed(record.modelSeconds, 3)} s`],
  ];
  byId("case-details").replaceChildren(...details.flatMap(([name, value]) => {
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = name;
    description.textContent = value;
    return [term, description];
  }));
  write("case-diagnosis", record.diagnosisDetail);
  byId("case-audit-link").href = auditHref(record);
  byId("case-dialog").showModal();
}

function caseRow(record, cutoff) {
  const row = document.createElement("tr");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "case-link";
  button.textContent = caseName(record);
  button.addEventListener("click", () => showCase(record, cutoff));
  const predictedFeasible = record.probability >= cutoff;
  const values = [
    button,
    statusTag(record.pmFeasible ? "Feasible" : "Failed", record.pmFeasible ? "good" : "warn"),
    statusTag(predictedFeasible ? "Feasible" : "Infeasible", predictedFeasible && !record.pmFeasible ? "warn" : ""),
    fixed(record.probability, 6),
    fixed(record.maxP),
    fixed(record.maxQ),
    String(record.overloads),
  ];
  for (const value of values) row.insertCell().append(value);
  return row;
}

function setupDashboard(cases) {
  const threshold = byId("threshold");
  const statistic = byId("runtime-stat");
  const search = byId("search");
  const type = byId("outage-type");
  const outcome = byId("outcome");
  const sort = byId("case-sort");
  const previous = byId("previous");
  const next = byId("next");
  let page = 0;

  function renderExplorer() {
    const cutoff = Number(threshold.value);
    const query = search.value.trim();
    const filters = {
      all: () => true,
      feasible: (record) => record.pmFeasible,
      failed: (record) => !record.pmFeasible,
      missed: (record) => !record.pmFeasible && record.probability >= cutoff,
    };
    const filtered = cases.filter((record) =>
      (!query || String(record.id) === query) &&
      (type.value === "all" || record.type === type.value) &&
      filters[outcome.value](record)
    );
    filtered.sort((a, b) => {
      const field = sort.value;
      if (field !== "id" && b[field] !== a[field]) return (b[field] ?? -Infinity) - (a[field] ?? -Infinity);
      return a.id - b.id || a.type.localeCompare(b.type);
    });
    const first = page * PAGE_SIZE;
    const last = Math.min(first + PAGE_SIZE, filtered.length);
    const rows = filtered.slice(first, last).map((record) => caseRow(record, cutoff));
    if (!rows.length) {
      const row = document.createElement("tr");
      const cell = row.insertCell();
      cell.colSpan = 7;
      cell.textContent = "No cases match these filters.";
      rows.push(row);
    }
    byId("case-rows").replaceChildren(...rows);
    write("results-count", filtered.length ? `${first + 1}–${last} of ${count.format(filtered.length)} cases` : "0 cases");
    previous.disabled = page === 0;
    next.disabled = last >= filtered.length;
  }

  function resetExplorer() {
    page = 0;
    renderExplorer();
  }

  for (const control of [type, outcome, sort]) control.addEventListener("change", resetExplorer);
  search.addEventListener("input", resetExplorer);
  threshold.addEventListener("change", () => {
    renderMatrix(cases, Number(threshold.value));
    resetExplorer();
  });
  statistic.addEventListener("change", () => renderRuntime(cases, statistic.value));
  previous.addEventListener("click", () => { page -= 1; renderExplorer(); });
  next.addEventListener("click", () => { page += 1; renderExplorer(); });

  const params = new URLSearchParams(location.search);
  const findOutage = (outage) => cases.find((record) => caseKey(record) === outage);
  const linkedCase = findOutage(params.get("outage"));
  const linkedAuditCase = findOutage(params.get("audit-outage"));
  if (linkedCase) {
    search.value = String(linkedCase.id);
    type.value = linkedCase.type;
    outcome.value = "all";
  }

  renderOverview(cases);
  byId("diagnoses").addEventListener("click", (event) => {
    const link = event.target.closest(".diagnosis-illustration a");
    if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const outage = new URL(link.href).searchParams.get("outage");
    const record = findOutage(outage);
    if (!record) return;
    event.preventDefault();
    showCase(record, Number(threshold.value));
  });
  renderMatrix(cases, Number(threshold.value));
  renderRuntime(cases, statistic.value);
  setupRuntimePlot(cases);
  setupScoreFigures(cases);
  setupObjectiveFigure(cases);
  const selectAuditCase = setupAuditChart(cases, linkedAuditCase);
  setupSeverityPlot(cases);
  if (linkedAuditCase) {
    // A link to the current audit URL only changes the fragment, so the page may stay loaded.
    for (const id of ["case-audit-link", "severity-audit-link"]) {
      byId(id).addEventListener("click", (event) => {
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        const target = new URL(event.currentTarget.href);
        if (target.search === location.search) {
          if (id === "case-audit-link") byId("case-dialog").close();
          selectAuditCase(linkedAuditCase);
          byId("audit-prediction").scrollIntoView();
        }
      });
    }
  }
  renderExplorer();
  if (linkedCase) showCase(linkedCase, Number(threshold.value));
}

async function initialize() {
  try {
    const response = await fetch("data/cases.json?v=audit-comparison");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    setupDashboard(await response.json());
  } catch (error) {
    console.error(error);
    const banner = byId("load-error");
    banner.textContent = "Case data did not load. Serve the docs directory over HTTP and reload.";
    banner.hidden = false;
    write("results-count", "Case data unavailable");
    write("audit-case-status", "Audit data unavailable");
    write("severity-count", "Audit severity data unavailable");
  }
}

initialize();
