/* Model and pipeline health.
 *
 * Reads fixtures/stages.json, where every number is quoted from a committed CARD.md or plan row
 * with its source named. Where a stage has no measured number, this page shows the gap rather
 * than a placeholder figure -- which is the one thing the Figma ops mockup does not do, since its
 * dashboard is labelled "mock numbers".
 */

import { stages as loadStages } from "./api.js";

const BADGE = {
  healthy: ["healthy", "badge--healthy"],
  candidate: ["candidate", "badge--candidate"],
  pretrained: ["pretrained", "badge--pretrained"],
  fake: ["fake in path", "badge--fake"],
  "not wired": ["not wired", "badge--notwired"],
  absent: ["absent", "badge--absent"],
};

/* A page whose whole claim is "these numbers are real" must not fail to a blank screen. */
let data;
try {
  data = await loadStages();
} catch {
  document.getElementById("main").innerHTML = "";
  const failed = document.createElement("p");
  failed.className = "dev-provenance";
  failed.textContent =
    "The stage data could not be read, so nothing is shown. Rather than render an empty " +
    "dashboard that looks like good news, this page shows nothing at all.";
  document.getElementById("main").append(failed);
  throw new Error("stages.json unavailable");
}
const stages = data.stages;

const asOf = new Intl.DateTimeFormat(navigator.language || "en", {
  year: "numeric",
  month: "short",
  day: "numeric",
}).format(new Date(`${data._as_of}T00:00:00`));

document.getElementById("dev-sub").textContent =
  `committed sources · as of ${asOf} · no live traffic`;

/* Summary tiles ---------------------------------------------------------------------- */

const gatesPassing = stages.filter((stage) => stage.gate === "pass").length;
const gatesMeasured = stages.filter((stage) => stage.gate !== "none").length;
const unowned = stages.filter((stage) => !stage.owner);
const inPath = stages.filter((stage) => ["fake", "absent", "not wired"].includes(stage.serving));

const tiles = [
  {
    label: "Stages with a gate result",
    value: `${gatesPassing}/${gatesMeasured}`,
    foot: `${stages.length} stages tracked in total`,
  },
  {
    label: "Stages with no owner",
    value: String(unowned.length),
    foot: unowned.map((stage) => stage.name).join(", ") || "none",
  },
  {
    label: "Not real in the book path",
    value: String(inPath.length),
    foot: "a Fake, a stand-in or nothing at all",
  },
  {
    label: "Data version",
    value: "v1.1",
    foot: "frozen, DVC pointers committed",
  },
];

/* Built as nodes: tile.foot carries stage names straight out of the fixture, and the fixture
 * becomes an API response at S9. */
const tileList = document.getElementById("tiles");
for (const tile of tiles) {
  const item = document.createElement("li");
  item.className = "tile";
  for (const [cls, value] of [
    ["tile-label", tile.label],
    ["tile-value", tile.value],
    ["tile-foot", tile.foot],
  ]) {
    const line = document.createElement("p");
    line.className = cls;
    line.textContent = value;
    item.append(line);
  }
  tileList.append(item);
}

/* Stage cards ------------------------------------------------------------------------ */

const text = (value) => String(value).replace(/[<>&]/g, (c) => `&#${c.charCodeAt(0)};`);

const NUMBER = new Intl.NumberFormat(navigator.language || "en", {
  maximumFractionDigits: 4,
});

/** Where a value sits on a 0..scale bar, as a percentage. */
function position(value, scale) {
  return Math.max(0, Math.min(100, (value / scale) * 100));
}

function metricBlock(stage) {
  if (stage.value === null || stage.value === undefined) {
    return `<p class="stage-caveat is-bare">
      <strong>${stage.metric ? text(stage.metric) : "No metric"}:</strong> not measured.
    </p>`;
  }

  // WER-style metrics are better when lower; accuracy-style when higher.
  const lowerIsBetter = stage.id === "speech" || stage.id === "illustration";
  const pass = stage.target === null
    ? null
    : lowerIsBetter
      ? stage.value <= stage.target
      : stage.value >= stage.target;

  const scale = Math.max(stage.value, stage.target ?? 0, stage.baseline ?? 0) * 1.15;
  const marks = [];
  if (stage.baseline !== null && stage.baseline !== undefined) {
    marks.push(
      `<span class="bar-mark" data-pos="${position(stage.baseline, scale)}">base ${NUMBER.format(stage.baseline)}</span>`,
    );
  }
  if (stage.target !== null && stage.target !== undefined) {
    marks.push(
      `<span class="bar-mark" data-pos="${position(stage.target, scale)}">target ${NUMBER.format(stage.target)}</span>`,
    );
  }

  return `
    <div>
      <div class="metric-top">
        <span>${text(stage.metric)}</span>
        <span class="metric-value ${pass === null ? "" : pass ? "is-pass" : "is-fail"}">${NUMBER.format(stage.value)}</span>
      </div>
      <div class="bar">
        <div class="bar-fill ${pass === false ? "is-fail" : ""}" data-pos="${position(stage.value, scale)}"></div>
      </div>
      <div class="bar-marks">${marks.join("")}</div>
    </div>`;
}

/* The measured positions, applied through CSSOM.
 *
 * Not `style="left:…"` in the markup: the served policy is `style-src 'self'` with no
 * `'unsafe-inline'` (`app/nginx.conf.template` and `tools/demo/server.py` both send it), and CSP 3
 * applies that directive to the style *attribute* as well. Every one of those attributes was
 * silently dropped, and because `.bar-fill` styles only its height, a blocked width rendered as a
 * full bar -- so a stage scoring 0.0 against a target of 1.0 drew as a complete red one. The page
 * was not blank, it was confidently wrong, which is why reading the source never caught it.
 */
function placeBars(root) {
  for (const node of root.querySelectorAll("[data-pos]")) {
    node.style.setProperty("--pos", `${node.dataset.pos}%`);
  }
}

document.getElementById("stage-grid").innerHTML = stages
  .map((stage) => {
    const [badgeWord, badgeClass] = BADGE[stage.serving] ?? ["unknown", "badge--fake"];
    const cells = Array.from({ length: 6 }, (_, index) =>
      `<span class="steps-cell ${index < stage.steps_done ? "is-done" : ""}"></span>`,
    ).join("");

    return `
      <article class="stage">
        <div class="stage-head">
          <div>
            <p class="stage-name">${text(stage.name)}</p>
            <p class="stage-owner">${stage.owner ? text(stage.owner) : "no owner"}</p>
          </div>
          <span class="badge ${badgeClass}">${badgeWord}</span>
        </div>

        <div>
          <div class="steps" role="img" aria-label="${stage.steps_done} of 6 lifecycle steps done">${cells}</div>
          <p class="steps-legend">${stage.steps_done} of 6 lifecycle steps</p>
        </div>

        ${metricBlock(stage)}

        <p class="stage-caveat">${text(stage.caveat)}</p>
        <p class="stage-source">${text(stage.source)}</p>
      </article>`;
  })
  .join("");

document.getElementById("announce").textContent =
  `${stages.length} stages loaded from committed sources.`;

placeBars(document.getElementById("stage-grid"));
