/* The child's bookshelf.
 *
 * A child's surface, so three rules hold and none of them is negotiable:
 *
 * 1. **The gate closes on arrival.** Opening this page calls `closeGate()`, so a parent who was
 *    on the dashboard and handed over the tablet has already been signed out of the parent
 *    pages. The TTL would get there eventually; this gets there now.
 * 2. **Nothing requires reading.** Every tile carries the child's own picture, the new-story
 *    tile is a crayon and a plus, and the page says what it is out loud when it loads.
 * 3. **An unapproved book is not openable.** A pending tile shows their drawing, dimmed, and
 *    says a grown-up is reading it. That is the cost of the review gate and it is paid here.
 *
 * Polling: a book being built or rewritten resolves while the child is looking at the shelf, so
 * the page re-reads itself every few seconds while anything is pending, and stops when nothing
 * is. A child who draws, waits and sees nothing change has been told the app is broken.
 */

import { applyTheme, closeGate, currentChildId, library, rememberChild } from "./api.js";

const AVATARS = {
  otter: "🦦",
  moth: "🦋",
  fox: "🦊",
  whale: "🐳",
  beetle: "🐞",
  owl: "🦉",
};

const announce = document.getElementById("announce");
const shelf = document.getElementById("shelf");
let timer = null;

/* The same local-voice rule as the drawing page: network-backed voices would send the utterance
 * to a server, and here the utterance names the child's own shelf. */
function say(text) {
  const synth = window.speechSynthesis;
  if (!synth) return;
  const voice = (synth.getVoices?.() ?? []).find((v) => v.localService && v.lang.startsWith("en"));
  if (!voice) return;
  synth.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.voice = voice;
  utterance.rate = 0.9;
  synth.speak(utterance);
}

function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids.flat()) if (kid != null) node.append(kid);
  return node;
}

async function paint({ spoken = false } = {}) {
  const childId = currentChildId();
  if (!childId) {
    location.replace("dashboard.html");
    return;
  }
  rememberChild(childId);

  let data;
  try {
    data = await library(childId);
  } catch (error) {
    shelf.textContent = "";
    shelf.append(el("p", { className: "shelf-empty" }, "We could not find the books. Ask a grown-up."));
    return;
  }

  const { child, books } = data;
  applyTheme(child.theme);
  const name = child.nickname || `the ${child.avatar}`;
  document.getElementById("avatar").textContent = AVATARS[child.avatar] || "🦦";
  document.getElementById("hello").textContent = `${name}'s books`;
  document.title = `${name}'s books · Young Illustrator's Primer`;

  shelf.textContent = "";
  shelf.append(newTile(child, childId));

  for (const book of books) shelf.append(tileFor(book, childId));

  if (books.length === 0) {
    shelf.append(
      el(
        "p",
        { className: "shelf-empty" },
        child.consent_state === "active"
          ? "No books yet. Tap the big crayon to make one."
          : "A grown-up needs to finish setting this up.",
      ),
    );
  }

  if (spoken) {
    say(
      child.consent_state === "active"
        ? "Here are your books. Tap the crayon to make a new one."
        : "Ask a grown-up to finish setting this up.",
    );
  }

  const waiting = books.some((b) => b.review_state !== "approved" && b.status !== "refused");
  announce.textContent = `${books.filter((b) => b.review_state === "approved").length} books on the shelf.`;
  clearTimeout(timer);
  if (waiting) timer = setTimeout(paint, 4000);
}

function newTile(child, childId) {
  const locked = child.consent_state !== "active";
  const tile = el(
    "button",
    { className: "tile tile-new", type: "button", disabled: locked },
    el("span", { className: "mark", ariaHidden: "true" }, locked ? "🔒" : "✏️"),
    el("span", {}, locked ? "Ask a grown-up" : "Draw a new one"),
  );
  tile.addEventListener("click", () => {
    say("Let's draw!");
    location.href = `index.html?child=${encodeURIComponent(childId)}`;
  });
  return tile;
}

function tileFor(book, childId) {
  // A build that was refused resolves straight away rather than waiting forever: `kids-ux` asks
  // the refusal screen to be calm and blameless, and a tile that never turns into a book is the
  // same promise broken more slowly.
  if (book.status === "refused" || book.status === "failed") {
    return el(
      "div",
      { className: "tile tile-pending" },
      book.drawing_ref ? el("img", { src: book.drawing_ref, alt: "A drawing" }) : null,
      el("span", { className: "tile-title" }, "This one did not work. Draw another!"),
    );
  }

  if (book.review_state !== "approved") {
    return el(
      "div",
      { className: "tile tile-pending" },
      book.drawing_ref ? el("img", { src: book.drawing_ref, alt: "A drawing you made" }) : null,
      el("span", { className: "tile-title" }, "A grown-up is reading your story"),
    );
  }

  const tile = el(
    "a",
    {
      className: "tile",
      href: `index.html?child=${encodeURIComponent(childId)}&book=${encodeURIComponent(book.book_id)}`,
    },
    book.thumb_ref ? el("img", { src: book.thumb_ref, alt: "" }) : null,
    el("span", { className: "tile-title" }, book.title),
  );
  tile.addEventListener("click", () => say(book.title));
  return tile;
}

/* Leaving for a child's screen drops the gate. Done before the first paint so there is no
 * window in which this page is open and the parent pages are still unlocked. */
closeGate()
  .catch(() => {})
  .then(() => paint({ spoken: true }));
