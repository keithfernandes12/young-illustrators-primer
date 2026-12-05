/* The parent's settings. Reads and writes through js/api.js, which is the only place that knows
 * where settings live. Today that is this browser; with S9 it becomes the account.
 */

import { loadSettings, saveSettings, forgetEverything } from "./api.js";

const announce = document.getElementById("announce");
let settings = loadSettings();

/* Pages ------------------------------------------------------------------------------ */

const pages = document.getElementById("pages");
const pagesOut = document.getElementById("pages-out");

pages.value = settings.pages;
pagesOut.textContent = settings.pages;

pages.addEventListener("input", () => {
  pagesOut.textContent = pages.value;
});

pages.addEventListener("change", () => {
  settings.pages = Number(pages.value);
  saveSettings(settings);
  announce.textContent = `Stories will be ${settings.pages} pages.`;
});

/* Age mode --------------------------------------------------------------------------- */

for (const radio of document.querySelectorAll('input[name="ageMode"]')) {
  radio.checked = radio.value === settings.ageMode;
  radio.addEventListener("change", () => {
    if (!radio.checked) return;
    settings.ageMode = radio.value;
    saveSettings(settings);
    announce.textContent = "Age mode saved.";
  });
}

/* Things to avoid -------------------------------------------------------------------- */

const list = document.getElementById("avoid-list");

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
    remove.addEventListener("click", () => {
      settings.avoid = settings.avoid.filter((other) => other !== item);
      saveSettings(settings);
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

const avoidError = document.getElementById("avoid-error");

function complain(message) {
  // Inline, beside the field, and focus goes to the thing that needs fixing.
  avoidError.textContent = message;
  avoidError.hidden = false;
  document.getElementById("avoid-input").focus();
}

document.getElementById("avoid-form").addEventListener("submit", (event) => {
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
  settings.avoid = [...settings.avoid, value];
  saveSettings(settings);
  input.value = "";
  drawAvoid();
  announce.textContent = `Stories will avoid ${value}.`;
});

drawAvoid();

/* Read aloud ------------------------------------------------------------------------- */

const aloud = document.getElementById("read-aloud");
aloud.checked = settings.readAloud;
aloud.addEventListener("change", () => {
  settings.readAloud = aloud.checked;
  saveSettings(settings);
  announce.textContent = aloud.checked ? "Read-aloud is on." : "Read-aloud is off.";
});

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

/* Destructive, so it asks first -- the guidelines require a confirmation or an undo window. */
document.getElementById("delete").addEventListener("click", () => {
  const sure = window.confirm(
    "Delete every setting stored on this device? This cannot be undone.",
  );
  if (!sure) return;
  forgetEverything();
  settings = loadSettings();
  pages.value = settings.pages;
  pagesOut.textContent = settings.pages;
  aloud.checked = settings.readAloud;
  for (const radio of document.querySelectorAll('input[name="ageMode"]')) {
    radio.checked = radio.value === settings.ageMode;
  }
  drawAvoid();
  announce.textContent = "Everything on this device was deleted.";
});
