/* The seam between the UI and the model stages.
 *
 * Every screen reads from here and from nowhere else. Today these functions answer from local
 * fixtures shaped exactly like the dataclasses in `src/primer/`, so the whole flow runs with no
 * backend. When `yip-api` lands (KAN-136, plan slice S9) only this file changes: each function
 * becomes a fetch against `/v1/...` and the shapes stay as they are.
 *
 * Shapes mirrored here, field for field:
 *   DrawingAnalysis  -> { description, characters: [Character] }   drawing/interface.py
 *   Character        -> { label, confidence, candidates: [{label, confidence}], body_type }
 *   Book             -> { subject, story: {title, pages}, illustrations, narration,
 *                         reading_level, consistency, safety: {flagged, reasons}, description }
 *                                                                  serving/book.py
 *
 * Nothing here sends the drawing, the child's name or any derived field to another origin. There
 * is no other origin.
 */

const BASE = null; // set to the yip-api origin once S9 exists; null means fixtures.

/** Fixtures keep the UI honest about latency: the real path is not instant. */
const think = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/* A child watching a spinner has no way to tell "slow" from "never". Every call here resolves
 * or rejects within a bounded time, so the UI always reaches a screen with a way out of it.
 * Generous, because the real path is a GPU queue: illustration alone measures 39-44s a page. */
const LIMIT_MS = 90_000;

function withinTime(work) {
  return Promise.race([
    work,
    new Promise((_, reject) =>
      setTimeout(() => reject(new Error("the request took too long")), LIMIT_MS),
    ),
  ]);
}

async function fixture(name) {
  const response = await fetch(`fixtures/${name}.json`);
  if (!response.ok) throw new Error(`fixture ${name} is missing`);
  return response.json();
}

/**
 * What did the child draw?
 *
 * Returns a DrawingAnalysis. `characters[0].candidates` is the ranked guess list the confirm
 * step turns into chips -- the recogniser is measured on top-5 precisely because the child picks
 * from a handful rather than being told one answer.
 *
 * @param {Blob} _drawing PNG bytes from the canvas. Never leaves the device while BASE is null.
 */
export async function analyse(_drawing) {
  if (BASE) throw new Error("not wired yet");
  return withinTime(think(900).then(() => fixture("analysis")));
}

/**
 * Build the book.
 *
 * Mirrors `serving.book.build_book`, including its refusal path: safety is checked twice, and a
 * refused request comes back as a Book with `safety.flagged` true, empty pages and nothing
 * generated past the refusal. The UI must render that, not treat it as an error.
 *
 * @param {{subject: string, characterName: string, likes: string[], ageMode: string,
 *          pages: number, avoid: string[]}} request
 */
export async function buildBook(request) {
  if (BASE) throw new Error("not wired yet");
  const book = await withinTime(think(2200).then(() => fixture("book")));
  // The writer is told what the child drew and what they named it; both stay in this tab.
  book.subject = { ...book.subject, label: request.subject };
  book.story.title = book.story.title.replaceAll("{name}", request.characterName || "Ziggy");
  book.story.pages = book.story.pages.map((page) =>
    page.replaceAll("{name}", request.characterName || "Ziggy"),
  );
  /* The parent's page count, honoured as far as a fixture can. Note there is no
   * `StoryRequest.pages` to pass it through -- `pages` on `Story` is the page *texts*, not a
   * count -- so S9 has to add a real field for this. Trimming here keeps the setting visible
   * instead of silently ignored, and the slider is capped at the age mode's own maximum. */
  if (request.pages) {
    book.story.pages = book.story.pages.slice(0, Math.max(2, request.pages));
  }
  return book;
}

/** Per-stage health for the developer surface. Measured numbers only; see fixtures/stages.json. */
export async function stages() {
  if (BASE) throw new Error("not wired yet");
  return fixture("stages");
}

/** The parent's settings. Local to this browser until S9 gives them somewhere to live. */
const SETTINGS_KEY = "primer.settings.v1";

export function loadSettings() {
  const stored = localStorage.getItem(SETTINGS_KEY);
  const defaults = {
    pages: 6,
    ageMode: "learn_to_read",
    avoid: ["scary monsters", "getting lost"],
    readAloud: false, // off by default: the audio promise is "nothing is recorded"
  };
  if (!stored) return defaults;
  try {
    return { ...defaults, ...JSON.parse(stored) };
  } catch {
    return defaults;
  }
}

export function saveSettings(settings) {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

export function forgetEverything() {
  localStorage.removeItem(SETTINGS_KEY);
  sessionStorage.clear();
}
