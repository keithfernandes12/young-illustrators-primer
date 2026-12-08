/* The child's flow: draw -> confirm -> making -> read, plus the refusal and error screens.
 *
 * State lives in this module only. Nothing about the child goes into the URL: `Character` and
 * `StoryRequest` both say their fields are child data, and the URL is the one place a value
 * survives into history, referrers and server logs. That is why there is no router.
 *
 * The user cannot read. Every screen therefore says its prompt out loud as it appears, through
 * the same local-voice path the tappable words use -- see `speak()` for why only local voices
 * are allowed. Text on screen is the thing being taught, never the only way to know what to do.
 */

import {
  analyse,
  applyTheme,
  book as readBook,
  buildBook,
  children,
  closeGate,
  currentChildId,
  rememberChild,
} from "./api.js";

const steps = ["draw", "confirm", "making", "sent", "read", "refused", "oops"];
/* False until the first screen has been painted, so the opening view leaves focus at the
   top of the document where the skip link is. */
let started = false;
const announce = document.getElementById("announce");

const state = {
  colour: "", // set from the first crayon once tokens resolve
  strokes: [], // each stroke is {colour, points:[{x,y}]} so Undo can drop the last one
  drawing: null, // data URL, this tab only, never persisted
  subject: null,
  book: null,
  page: 0,
  clearArmed: false,
  //: whose page this is. An opaque random UUID that carries nothing, which is the only
  //: reason it is allowed in a URL at all.
  childId: null,
  //: the id the recogniser gave this drawing, so the build knows which bytes to condition on
  drawingId: null,
  //: what the oops screen's Try again should re-run; set wherever a step fails.
  retry: null,
};

/* Voice ------------------------------------------------------------------------------ */

/* Stage 7 (TTS) has no owner (KAN-43), so this is a labelled stand-in on the browser's own
 * synthesiser. Only voices with localService === true are used: the network-backed voices
 * (Chrome's "Google" set) would send the utterance to a server, and the utterance is the child's
 * story text. If no local voice exists, everything still works -- it is just silent. */
function localVoice() {
  const voices = window.speechSynthesis?.getVoices?.() ?? [];
  return voices.find((voice) => voice.localService && voice.lang.startsWith("en")) ?? null;
}

function utter(text, rate = 0.9) {
  if (!window.speechSynthesis) return null;
  const voice = localVoice();
  if (!voice) return null;
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.voice = voice;
  utterance.rate = rate;
  return utterance;
}

/** Pip says the screen's prompt. Interrupts whatever was being said. */
let pending = null;

function say(text) {
  if (!text || !window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const utterance = utter(text);
  if (utterance) {
    window.speechSynthesis.speak(utterance);
    return;
  }
  /* Voices load asynchronously: at module load getVoices() is usually still empty, which left
   * the very first prompt silent. Hold it until the list arrives. */
  pending = text;
}

window.speechSynthesis?.addEventListener?.("voiceschanged", () => {
  if (!pending) return;
  const text = pending;
  pending = null;
  say(text);
});

/* Steps ------------------------------------------------------------------------------ */

function show(step, { announcement, spoken } = {}) {
  for (const name of steps) {
    document.getElementById(`step-${name}`).hidden = name !== step;
  }
  if (announcement) announce.textContent = announcement;
  window.scrollTo({ top: 0, behavior: "instant" });

  /* Hiding the section that held focus drops it to <body>, which strands keyboard and switch
   * users at the top of the document on every step. Move it into the new step instead. */
  if (step === "draw") {
    /* The canvas was hidden until this line, so its box is stale or zero. Sizing here
     * rather than in each caller means every way back to the drawing -- starting over,
     * "back to drawing", a refusal -- gets a canvas that matches the viewport it is
     * being shown in. */
    forgetRect();
    sizeCanvas();
  }
  if (step === "confirm") {
    document.getElementById("confirm-thumb").classList.remove("is-lifting");
  }
  if (step === "read") {
    const read = document.getElementById("step-read");
    read.classList.remove("is-settling");
    void read.offsetWidth; // restart the settle
    read.classList.add("is-settling");
  }

  const section = document.getElementById(`step-${step}`);
  section.setAttribute("tabindex", "-1");
  /* Only on a real step change. Focusing it on first paint put the skip link behind the
     whole page in the tab order, which is the one thing a skip link must not be. */
  if (started) section.focus({ preventScroll: true });

  say(spoken ?? announcement);
}

/* 1 · Drawing ------------------------------------------------------------------------ */

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const hint = document.getElementById("canvas-hint");
const goConfirm = document.getElementById("to-confirm");
let drawingNow = null;

function sizeCanvas() {
  forgetRect();
  const box = rect();
  /* A hidden element measures 0x0, and assigning that to `canvas.width` throws the
   * bitmap away -- after which `toDataURL()` returns `data:,` and the drawing the child
   * just made is gone. The confirm screen hides the canvas, so any resize or orientation
   * change there used to destroy it. Nothing to measure means nothing to do; `show()`
   * sizes it again when the drawing step comes back. */
  if (!box.width || !box.height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * dpr);
  canvas.height = Math.round(box.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  repaint();
}

function repaint() {
  const box = rect();
  ctx.clearRect(0, 0, box.width, box.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 12;
  for (const stroke of state.strokes) {
    ctx.strokeStyle = stroke.colour;
    ctx.beginPath();
    stroke.points.forEach((point, index) => {
      if (index === 0) ctx.moveTo(point.x, point.y);
      else ctx.lineTo(point.x, point.y);
    });
    // A single tap should still leave a mark.
    if (stroke.points.length === 1) ctx.lineTo(stroke.points[0].x + 0.1, stroke.points[0].y);
    ctx.stroke();
  }
  const empty = state.strokes.length === 0;
  goConfirm.disabled = empty;
  hint.hidden = !empty;
}

/* getBoundingClientRect is a layout read, and it was running twice per pointermove, so the
 * result is cached. The cache is only safe for the length of one stroke.
 *
 * getBoundingClientRect is viewport-relative, so the canvas's top moves whenever the page
 * scrolls. A cache that outlived a scroll made every later stroke land by the scroll distance
 * too high -- and past a screenful, off the canvas entirely, so the child drew and nothing
 * appeared. The canvas cannot move *during* a stroke (touch-action: none plus pointer capture
 * mean the page cannot scroll under a finger), so the stroke is the right lifetime: re-read on
 * pointerdown, and throw the cache away on anything that can move the canvas.
 */
let canvasRect = null;

function rect() {
  if (!canvasRect) canvasRect = canvas.getBoundingClientRect();
  return canvasRect;
}

function forgetRect() {
  canvasRect = null;
}

// Capture, so a scroll in any ancestor counts, not just the window's own.
window.addEventListener("scroll", forgetRect, { passive: true, capture: true });

function pointFrom(event) {
  const box = rect();
  return { x: event.clientX - box.left, y: event.clientY - box.top };
}

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  // Fresh for this stroke: where the canvas sits now is the only thing that maps the pointer.
  forgetRect();
  drawingNow = { colour: state.colour, points: [pointFrom(event)] };
  state.strokes.push(drawingNow);
  disarmClear();
  repaint();
});

canvas.addEventListener("pointermove", (event) => {
  if (!drawingNow) return;
  drawingNow.points.push(pointFrom(event));
  repaint();
});

for (const end of ["pointerup", "pointercancel", "pointerleave"]) {
  canvas.addEventListener(end, () => {
    drawingNow = null;
  });
}

/* The keyboard pen.
 *
 * Drawing is a path gesture, and the Web Interface Guidelines require every such gesture to have
 * a keyboard alternative. Without this the child flow could not be started at all without a
 * pointer: the primary button stays disabled until a stroke exists, so there was no way past
 * step one for a keyboard or switch user.
 *
 * Arrows move the pen, space or enter puts it down and lifts it again.
 */
const pen = document.getElementById("pen");
const penAt = { x: 0, y: 0, down: false, used: false };
const STEP_COARSE = 24;
const STEP_FINE = 6;

function showPen() {
  const box = rect();
  const wrap = canvas.parentElement.getBoundingClientRect();
  pen.hidden = false;
  pen.style.left = `${box.left - wrap.left + penAt.x}px`;
  pen.style.top = `${box.top - wrap.top + penAt.y}px`;
  pen.classList.toggle("is-down", penAt.down);
}

canvas.addEventListener("keydown", (event) => {
  const box = rect();
  if (!penAt.used) {
    penAt.x = box.width / 2;
    penAt.y = box.height / 2;
    penAt.used = true;
  }

  const moves = {
    ArrowLeft: [-1, 0],
    ArrowRight: [1, 0],
    ArrowUp: [0, -1],
    ArrowDown: [0, 1],
  };

  if (moves[event.key]) {
    event.preventDefault();
    const distance = event.shiftKey ? STEP_FINE : STEP_COARSE;
    const [dx, dy] = moves[event.key];
    penAt.x = Math.max(0, Math.min(box.width, penAt.x + dx * distance));
    penAt.y = Math.max(0, Math.min(box.height, penAt.y + dy * distance));
    if (penAt.down && drawingNow) {
      drawingNow.points.push({ x: penAt.x, y: penAt.y });
      repaint();
    }
    showPen();
    return;
  }

  if (event.key === " " || event.key === "Enter") {
    event.preventDefault();
    penAt.down = !penAt.down;
    if (penAt.down) {
      drawingNow = { colour: state.colour, points: [{ x: penAt.x, y: penAt.y }] };
      state.strokes.push(drawingNow);
      disarmClear();
      announce.textContent = "Pen down. Arrow keys draw.";
    } else {
      drawingNow = null;
      announce.textContent = "Pen up.";
    }
    repaint();
    showPen();
  }
});

canvas.addEventListener("focus", forgetRect);

canvas.addEventListener("blur", () => {
  penAt.down = false;
  drawingNow = null;
  pen.hidden = true;
});

document.getElementById("undo").addEventListener("click", () => {
  state.strokes.pop();
  disarmClear();
  repaint();
  announce.textContent = "Took the last line away.";
});

/* "Again" wipes the drawing and Undo cannot bring it back, so it asks first. kids-ux keeps
 * unconfirmed destructive controls off a child's screen, and this one sits 12px from Undo. */
const clearButton = document.getElementById("clear");
const clearWord = clearButton.querySelector(".tool-word");

function disarmClear() {
  if (!state.clearArmed) return;
  state.clearArmed = false;
  clearButton.classList.remove("is-armed");
  clearWord.textContent = "Again";
  clearButton.setAttribute("aria-label", "Start the drawing again");
}

clearButton.addEventListener("click", () => {
  if (!state.clearArmed) {
    if (state.strokes.length === 0) return;
    state.clearArmed = true;
    clearButton.classList.add("is-armed");
    clearWord.textContent = "Sure?";
    clearButton.setAttribute("aria-label", "Tap again to clear the whole drawing");
    say("Clear it all? Press again.");
    return;
  }
  state.strokes = [];
  disarmClear();
  repaint();
  announce.textContent = "The page is empty again.";
  say("All gone. Draw your hero!");
});

/* The crayon palette lives in tokens.css and nowhere else; the markup names the token and
 * this resolves it, so a colour cannot drift between the swatch and the ink it draws. */
const palette = getComputedStyle(document.documentElement);
const swatchOf = (token) => palette.getPropertyValue(`--${token}`).trim();

const crayons = [...document.querySelectorAll(".crayon")];

function pickCrayon(crayon, { focus = false } = {}) {
  state.colour = swatchOf(crayon.dataset.token);
  for (const other of crayons) {
    const chosen = other === crayon;
    other.classList.toggle("is-on", chosen);
    other.setAttribute("aria-checked", String(chosen));
    // Roving tabindex: the group is one tab stop, and the arrows move within it.
    other.tabIndex = chosen ? 0 : -1;
  }
  if (focus) crayon.focus();
}

for (const crayon of crayons) {
  crayon.style.setProperty("--swatch", swatchOf(crayon.dataset.token));
  crayon.addEventListener("click", () => pickCrayon(crayon));
  crayon.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (step === undefined) return;
    event.preventDefault();
    const at = crayons.indexOf(crayon);
    // Wraps, so a child holding one arrow key never dead-ends.
    pickCrayon(crayons[(at + step + crayons.length) % crayons.length], { focus: true });
  });
}

/* 2 · Confirm ------------------------------------------------------------------------ */

const chips = document.getElementById("chips");
const looking = document.getElementById("looking");
const goMaking = document.getElementById("to-making");

/* A picture for a label, so the chip reads without reading. */
const FACES = {
  dragon: "🐲", dinosaur: "🦕", frog: "🐸", turtle: "🐢", bird: "🐦",
  cat: "🐱", dog: "🐶", robot: "🤖", fish: "🐠", rabbit: "🐰",
  horse: "🐴", bear: "🐻", lion: "🦁", monkey: "🐵", owl: "🦉",
};

function addChip({ face, word, label, onPick }) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.setAttribute("role", "radio");
  chip.setAttribute("aria-checked", "false");
  chip.setAttribute("aria-label", label ?? word);
  /* Built as nodes, not markup: `word` is a model output, and once S9 supplies it an
   * innerHTML interpolation here would be an injection point. */
  const picture = document.createElement("span");
  picture.className = "chip-emoji";
  picture.setAttribute("aria-hidden", "true");
  picture.textContent = face;
  const caption = document.createElement("span");
  caption.textContent = word;
  chip.append(picture, caption);
  chip.addEventListener("click", () => {
    onPick();
    for (const other of chips.querySelectorAll(".chip")) {
      other.setAttribute("aria-checked", String(other === chip));
    }
    goMaking.disabled = false;
    say(word);
  });
  chips.append(chip);
}

async function lookAtDrawing() {
  state.drawing = canvas.toDataURL("image/png");
  document.getElementById("confirm-thumb").src = state.drawing;
  // The waiting line lives outside the chip group: a <p> inside role="group" is not a chip.
  chips.textContent = "";
  looking.hidden = false;
  goMaking.disabled = true;
  show("confirm", { announcement: "Pip is looking at your drawing.", spoken: "Let me look!" });

  let analysis;
  try {
    analysis = await analyse(state.childId, state.drawing);
    state.drawingId = analysis.drawing_id;
  } catch {
    state.retry = lookAtDrawing;
    show("oops", {
      announcement: "Pip could not look at the drawing.",
      spoken: "Pip got stuck. Let’s try again.",
    });
    return;
  }

  /* `build_book` raises when the recogniser returns no characters, and a real recogniser on a
   * sparse drawing can. Without this the child sits on "Pip is looking…" forever. */
  /* Four at most. The recogniser ranks far more, but a 3-5 year old choosing between six
   * near-identical green animals is a worse question than one with four answers. */
  const candidates = (analysis.characters?.[0]?.candidates ?? []).slice(0, 4);
  if (candidates.length === 0) {
    state.retry = startOver;
    show("oops", {
      announcement: "Pip could not tell what the drawing is.",
      spoken: "I cannot tell what that is. Let's draw a bit more!",
    });
    return;
  }

  looking.hidden = true;
  chips.textContent = "";
  for (const candidate of candidates) {
    addChip({
      face: FACES[candidate.label] ?? "✏️",
      word: candidate.label,
      onPick: () => {
        state.subject = candidate.label;
      },
    });
  }

  /* The recogniser scores 0.5679 top-5 on real children's drawings, so a child will often see
   * four wrong guesses. Without this chip their only move is to redraw, which reads as being
   * told they drew it wrong. */
  addChip({
    face: "✨",
    word: "something else",
    label: "None of these. It is my own thing.",
    onPick: () => {
      state.subject = analysis.description;
    },
  });

  announce.textContent = `Pip has ${candidates.length} guesses. Pick one.`;
  say("Who is this? Pick one.");
}

goConfirm.addEventListener("click", lookAtDrawing);

document.getElementById("back-to-draw").addEventListener("click", () => {
  show("draw", { announcement: "Back to your drawing.", spoken: "Keep drawing!" });
});

/* 3 · Making, then 4 · Read ---------------------------------------------------------- */

/* The build is started, not awaited: six pages is four-plus GPU-minutes against a 90-second
 * client limit, so there is nothing to wait for even before the review gate. What the gate adds
 * is a second wait of unbounded human length -- the parent might be at work -- and for a
 * three-year-old "later" and "never" are the same word. So this ends on its own screen with
 * something true on it, and the shelf keeps their drawing where they can see it.
 *
 * The story is NOT shown here, and that is the whole point of the gate: unreviewed generated
 * text does not reach a child. Showing it and gating only the saving would be the same risk
 * taken one screen earlier. */
async function makeStory() {
  show("making", { announcement: "Pip is writing your story.", spoken: "I am writing your story!" });

  /* The page count is not read here. It lives in the settings, the settings are behind the
   * parent gate because `avoid` is in them, and `POST /v1/books` reads them server-side anyway.
   * A child surface asking for a parent's settings would be a request that has to be refused. */
  try {
    await buildBook(state.childId, {
      drawing_id: state.drawingId,
      subject: state.subject,
    });
  } catch (error) {
    state.retry = makeStory;
    show("oops", {
      announcement: "The story could not be made.",
      spoken: "Pip got stuck. Let’s try again.",
    });
    return;
  }

  /* Long enough for the sentence on the making screen to be read to the child, short enough
   * that nobody is watching dots for no reason. The build carries on without this screen. */
  setTimeout(() => {
    show("sent", {
      announcement: "Your story has gone to a grown-up to read.",
      spoken: "I sent your story to a grown-up. It will be on your shelf soon!",
    });
  }, 2200);
}

/* The signature moment. Confirming the label lifts the drawing off the light table; the story
 * settles in underneath. One transition, in the concept's own verb (see DESIGN.md). It is
 * decoration over a real wait, so it never gates anything: the fetch starts immediately and
 * reduced motion skips the animation entirely. */
goMaking.addEventListener("click", () => {
  const thumb = document.getElementById("confirm-thumb");
  thumb.classList.add("is-lifting");
  makeStory();
});
document.getElementById("oops-retry").addEventListener("click", () => (state.retry ?? makeStory)());

function startOver() {
  window.speechSynthesis?.cancel();
  state.strokes = [];
  state.subject = null;
  state.book = null;
  /* `show("draw")` re-measures and repaints, which is what this used to do for itself --
   * while the step is hidden the canvas measures 0x0, so sizing it before it is on screen
   * leaves the old drawing visible and the primary action disabled. One owner for that now. */
  show("draw", { announcement: "Draw a new hero.", spoken: "Draw your hero!" });
}

document.getElementById("refused-again").addEventListener("click", startOver);
/* Both of these leave the drawing page for the shelf rather than resetting it in place. The
 * shelf is where a child's things live, and after a story has been sent there is nothing on
 * this page for them: the next thing that happens is a grown-up reading it. */
document.getElementById("read-home").addEventListener("click", goToShelf);
document.getElementById("sent-home").addEventListener("click", goToShelf);

function goToShelf() {
  window.speechSynthesis?.cancel();
  location.href = `library.html?child=${encodeURIComponent(state.childId)}`;
}

/* Reader ----------------------------------------------------------------------------- */

/* The crayon set, so the band that marks the page is drawn in the child's own colours. */
const BANDS = [
  "var(--glow)",
  "var(--crayon-sea)",
  "var(--crayon-grape)",
  "var(--crayon-leaf)",
  "var(--crayon-red)",
];

function drawDots() {
  const dots = document.getElementById("page-dots");
  dots.innerHTML = "";
  state.book.story.pages.forEach((_, index) => {
    const dot = document.createElement("span");
    dot.className = index === state.page ? "dot is-on" : "dot";
    dots.append(dot);
  });
}

function renderPage({ silent = false, from = 0 } = {}) {
  const holder = document.getElementById("page-text");
  const art = document.getElementById("page-art");
  /* Target and sight words would come from `StoryRequest`, which the Book response does not
   * carry -- brief section 11 lists that as one of the three gaps on the request side. Until
   * it does, every word is a plain word and none is marked. */
  const request = state.book._request_side ?? {};
  const targets = new Set((request.target_words ?? []).map((word) => word.toLowerCase()));
  const sight = new Set((request.sight_words ?? []).map((word) => word.toLowerCase()));

  const sentence = state.book.story.pages[state.page];
  holder.setAttribute("aria-label", sentence);
  holder.innerHTML = "";
  for (const token of sentence.split(/\s+/)) {
    const bare = token.replace(/[^\p{L}']/gu, "").toLowerCase();
    const word = document.createElement("button");
    word.type = "button";
    word.className = "word";
    if (targets.has(bare)) word.classList.add("word--target");
    else if (sight.has(bare)) word.classList.add("word--sight");
    word.textContent = token;
    /* The yellow fill and the teal underline are the only cues marking these words. Colour
       alone is never the signal, so the name carries it too. */
    const kind = targets.has(bare) ? " (a new word)" : sight.has(bare) ? " (a sight word)" : "";
    word.setAttribute("aria-label", `Say the word ${bare}${kind}`);
    word.addEventListener("click", () => speakWord(bare, word));
    holder.append(word);
  }

  /* This page's picture when the approved book has one, the child's own drawing otherwise, or
   * nothing at all. Showing the frame with no picture in it reads as a picture that failed to
   * load. The pictures are only ever ones a parent approved with the book; this screen never
   * asks for one to be made. */
  const hero = document.getElementById("page-art");
  const picture = (state.book.illustrations ?? []).find((item) => item.page_index === state.page);
  const source = picture?.image_ref || state.drawing || "";
  if (source) {
    if (hero.getAttribute("src") !== source) hero.src = source;
    hero.alt = picture ? picture.alt_text || "A picture for this page" : "Your drawing, in the story";
  } else {
    hero.removeAttribute("src");
  }
  hero.hidden = !source;
  document.getElementById("page-art-figure").hidden = !source;

  // A page turn has to be visible to someone who cannot read what changed.
  if (!silent) {
    holder.style.setProperty("--from", `${from}px`);
    for (const node of [holder, art.parentElement]) {
      node.classList.remove("is-turning");
      void node.offsetWidth; // restart the animation
      node.classList.add("is-turning");
    }
  }
  const band = document.querySelector(".page-band");
  const hue = BANDS[state.page % BANDS.length];
  band.style.background = hue;
  band.style.color = hue; // the halo is box-shadow: currentcolor

  const prev = document.getElementById("prev-page");
  const forward = document.getElementById("next-page");
  const losing = [prev, forward].find((button) => button === document.activeElement);
  prev.disabled = state.page === 0;
  forward.disabled = state.page === state.book.story.pages.length - 1;
  // Focus would fall to <body> if the button holding it just became disabled.
  if (losing?.disabled) document.getElementById("play").focus();
  drawDots();
}

function turn(by) {
  const last = state.book.story.pages.length - 1;
  const next = Math.min(last, Math.max(0, state.page + by));
  if (next === state.page) return;
  stopReading(); // or the old page keeps reading over the new one
  state.page = next;
  renderPage({ from: by > 0 ? 28 : -28 });
  announce.textContent = `Page ${state.page + 1} of ${last + 1}.`;
  speakPage();
}

document.getElementById("prev-page").addEventListener("click", () => turn(-1));
document.getElementById("next-page").addEventListener("click", () => turn(1));
document.getElementById("play").addEventListener("click", speakPage);

function speakWord(text, element) {
  window.speechSynthesis?.cancel();
  element.classList.add("is-speaking");
  const done = () => element.classList.remove("is-speaking");
  const utterance = utter(text, 0.8);
  if (!utterance) {
    setTimeout(done, 420);
    return;
  }
  utterance.onend = done;
  utterance.onerror = done;
  window.speechSynthesis.speak(utterance);
}

/** Read the page word by word, highlighting as it goes. Pressing again stops it. */
let reading = false;

function stopReading() {
  reading = false;
  window.speechSynthesis?.cancel();
  for (const word of document.querySelectorAll("#page-text .word.is-speaking")) {
    word.classList.remove("is-speaking");
  }
  const play = document.getElementById("play");
  play.setAttribute("aria-label", "Read this page to me");
  play.classList.remove("is-reading");
}

function speakPage() {
  // Media controls have to be interruptible: a second press stops rather than restarting.
  if (reading) {
    stopReading();
    return;
  }
  reading = true;
  const play = document.getElementById("play");
  play.setAttribute("aria-label", "Stop reading");
  play.classList.add("is-reading");

  const words = [...document.querySelectorAll("#page-text .word")];
  window.speechSynthesis?.cancel();
  let index = 0;
  const next = () => {
    if (index > 0) words[index - 1].classList.remove("is-speaking");
    if (!reading) return;
    if (index >= words.length) {
      stopReading();
      return;
    }
    const word = words[index];
    word.classList.add("is-speaking");
    index += 1;
    const utterance = utter(word.textContent, 0.8);
    if (!utterance) {
      setTimeout(next, 380);
      return;
    }
    utterance.onend = next;
    utterance.onerror = next;
    window.speechSynthesis.speak(utterance);
  };
  next();
}

/* Start ------------------------------------------------------------------------------ */

let resizing = 0;
window.addEventListener("resize", () => {
  forgetRect();
  clearTimeout(resizing);
  resizing = setTimeout(sizeCanvas, 120);
});
pickCrayon(crayons[0]);
sizeCanvas();

/* Whose page is this?
 *
 * The child id comes from the URL or from this tab's session. It is an opaque random UUID that
 * carries nothing -- not a nickname, not a label, not anything derived from a drawing -- which
 * is the only reason an identifier is allowed in a URL at all.
 *
 * Arriving here also closes the parent gate. A parent who was on the dashboard and handed over
 * the tablet is already locked out of the parent pages by the time the first crayon is tapped;
 * the fifteen-minute TTL would get there eventually, and eventually is not good enough when the
 * device has changed hands.
 */
async function boot() {
  state.childId = currentChildId();
  closeGate().catch(() => {});

  if (!state.childId) {
    location.replace("dashboard.html");
    return;
  }
  rememberChild(state.childId);

  try {
    const { children: kids } = await children();
    const mine = kids.find((kid) => kid.child_id === state.childId);
    if (mine) applyTheme(mine.theme);
    if (mine && mine.consent_state !== "active") {
      // The drawing page is locked until a parent has said yes. The server refuses too, before
      // it reads a single byte of a drawing; this is so the child is told calmly rather than
      // meeting a 403 after they have drawn something.
      show("oops", {
        announcement: "A grown-up needs to finish setting this up.",
        spoken: "Ask a grown-up to finish setting this up.",
      });
      document.getElementById("oops-title").textContent = "Ask a grown-up";
      document.getElementById("oops-retry").textContent = "Back to my books";
      state.retry = goToShelf;
      started = true;
      return;
    }
  } catch {
    location.replace("account.html");
    return;
  }

  const wanted = new URLSearchParams(location.search).get("book");
  if (wanted) {
    await openBook(wanted);
    started = true;
    return;
  }

  show("draw", { announcement: "Draw your hero.", spoken: "Draw your hero!" });
  started = true;
}

/** Open an approved book from the shelf. The reader is the same one the flow used to end in. */
async function openBook(bookId) {
  let book;
  try {
    book = await readBook(bookId);
  } catch {
    goToShelf();
    return;
  }
  if (book.review_state !== "approved") {
    goToShelf();
    return;
  }
  state.book = book;
  state.page = 0;
  state.drawing = book.drawing_ref;
  document.getElementById("read-title").textContent = book.story.title;
  /* A book survives the withdrawal of the drawing it was built from -- that is the point of
   * keeping it with `drawing_id` null -- so this is a real state, not a defensive branch.
   * `src = ""` resolves to the document URL, fetches the HTML, fails, and leaves a broken
   * image where the child's own picture used to be. `library.js` already guards its two
   * tiles the same way; the story is theirs to read either way, the picture is not. */
  const hero = document.getElementById("page-art");
  hero.hidden = !book.drawing_ref;
  if (book.drawing_ref) hero.src = book.drawing_ref;
  else hero.removeAttribute("src");
  renderPage({ silent: true });
  show("read", {
    announcement: `${book.story.title}. ${book.story.pages.length} pages.`,
    spoken: book.story.title,
  });
}

boot();
