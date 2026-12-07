/* One child's learning plan. Reached from the dashboard, and about one child at a time.
 *
 * Everything here is a parent's control over a child's settings, so every write goes through a
 * gated endpoint. If the gate has closed -- fifteen minutes, or because a child surface was
 * opened in between -- the server refuses and this page sends the parent back to the dashboard,
 * which is the one place that asks for the password. One gate prompt, not one per page.
 *
 * `age_mode` is not a setting: it lives on the child profile, because it is derived from the
 * age and may be overridden there. Writing it anywhere else would give two answers to the same
 * question.
 */

import { children, currentChildId, deleteChild, editChild, saveSettings, settings as readSettings } from "./api.js";

const announce = document.getElementById("announce");
const childId = currentChildId();
let settings = null;
let child = null;

const pages = document.getElementById("pages");
const pagesOut = document.getElementById("pages-out");
const aloud = document.getElementById("read-aloud");
const list = document.getElementById("avoid-list");
const avoidError = document.getElementById("avoid-error");

/** Any refusal from the gate means the parent is no longer authenticated for parent actions. */
function onRefusal(error) {
  if (error?.code === "gate_closed" || error?.code === "not_signed_in") {
    location.replace("dashboard.html");
    return true;
  }
  announce.textContent = error?.message || "That did not save.";
  return false;
}

async function persist(values) {
  Object.assign(settings, values);
  try {
    settings = await saveSettings(childId, settings);
  } catch (error) {
    onRefusal(error);
  }
}

async function start() {
  if (!childId) {
    location.replace("dashboard.html");
    return;
  }
  try {
    const { children: kids } = await children();
    child = kids.find((kid) => kid.child_id === childId);
    settings = await readSettings(childId);
  } catch (error) {
    onRefusal(error);
    return;
  }
  if (!child) {
    location.replace("dashboard.html");
    return;
  }

  const name = child.nickname || `the ${child.avatar}`;
  document.getElementById("plan-for").textContent = name;
  document.title = `${name}'s learning plan · Young Illustrator's Primer`;

  pages.value = settings.pages;
  pagesOut.textContent = settings.pages;
  aloud.checked = settings.read_aloud;
  for (const radio of document.querySelectorAll('input[name="ageMode"]')) {
    radio.checked = radio.value === child.age_mode;
  }
  drawAvoid();
}

/* Pages ------------------------------------------------------------------------------ */

pages.addEventListener("input", () => {
  pagesOut.textContent = pages.value;
});

pages.addEventListener("change", async () => {
  await persist({ pages: Number(pages.value) });
  announce.textContent = `Stories will be ${settings.pages} pages.`;
});

/* Age mode --------------------------------------------------------------------------- */

for (const radio of document.querySelectorAll('input[name="ageMode"]')) {
  radio.addEventListener("change", async () => {
    if (!radio.checked) return;
    try {
      await editChild(childId, { age_mode: radio.value });
      child.age_mode = radio.value;
      announce.textContent = "Age mode saved.";
    } catch (error) {
      onRefusal(error);
    }
  });
}

/* Things to avoid ---------------------------------------------------------------------
 *
 * Parent free text about a child -- "no stories about hospitals" can be about the child. It is
 * never logged and never exported, and it reaches the safety check rather than the prompt.
 */

function drawAvoid() {
  list.innerHTML = "";
  if (settings.avoid.length === 0) {
    const empty = document.createElement("li");
    empty.className = "hint";
    empty.textContent = "Nothing listed.";
    list.append(empty);
    return;
  }
  for (const item of settings.avoid) {
    const tag = document.createElement("li");
    tag.className = "tag";

    const text = document.createElement("span");
    text.textContent = item;

    const remove = document.createElement("button");
    remove.type = "button";
    remove.setAttribute("aria-label", `Stop avoiding ${item}`);
    remove.innerHTML =
      '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" fill="none" ' +
      'stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M6 6l12 12"/>' +
      '<path d="M18 6L6 18"/></svg>';
    remove.addEventListener("click", async () => {
      await persist({ avoid: settings.avoid.filter((other) => other !== item) });
      drawAvoid();
      announce.textContent = `Removed ${item}.`;
      /* The button that was focused has just been destroyed, so focus would fall to <body>.
       * Move it somewhere sensible: the next remove button, or the field that adds more. */
      const next = list.querySelector(".tag button") ?? document.getElementById("avoid-input");
      next.focus();
    });

    tag.append(text, remove);
    list.append(tag);
  }
}

function complain(message) {
  // Inline, beside the field, and focus goes to the thing that needs fixing.
  avoidError.textContent = message;
  avoidError.hidden = false;
  document.getElementById("avoid-input").focus();
}

document.getElementById("avoid-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.getElementById("avoid-input");
  const value = input.value.trim();
  if (!value) {
    complain("Type something to avoid first, for example “loud storms”.");
    return;
  }
  if (settings.avoid.includes(value)) {
    complain(`“${value}” is already on the list.`);
    return;
  }
  avoidError.hidden = true;
  await persist({ avoid: [...settings.avoid, value] });
  input.value = "";
  drawAvoid();
  announce.textContent = `Stories will avoid ${value}.`;
});

/* Read aloud -------------------------------------------------------------------------
 * No listener: the control is disabled in the markup because nothing consumes
 * `read_aloud`. Wiring one here would persist a setting that changes nothing, which is how
 * the switch came to announce "Read-aloud is on" on a card that says it is not wired. When
 * the speech stage lands, the listener and the `disabled` attribute come back together: a
 * `change` handler that calls `persist({ read_aloud: aloud.checked })`, and the announcement
 * that goes with it. `aloud.checked` is still set from the stored value above, so a database
 * written before this change still shows the truth. */

/* Data ------------------------------------------------------------------------------- */

document.getElementById("download").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(settings, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "primer-settings.json";
  link.click();
  URL.revokeObjectURL(url);
  announce.textContent = "Your settings were downloaded.";
});

/* Destructive, so it asks first -- the guidelines require a confirmation or an undo window.
 * This is the deletion walk of the brief's section 5 in miniature: the profile, its settings,
 * its drawings and its books go, and each deleted drawing is written to the ledger so those
 * bytes are excluded from any future dataset version. */
document.getElementById("delete").addEventListener("click", async () => {
  const name = child?.nickname || "this child";
  const sure = window.confirm(
    `Delete ${name}'s profile, their drawings and their books? This cannot be undone.`,
  );
  if (!sure) return;
  try {
    await deleteChild(childId);
  } catch (error) {
    if (!onRefusal(error)) return;
    return;
  }
  location.replace("dashboard.html");
});

start();
