/* The seam between the UI and everything behind it.
 *
 * Every screen reads from here and from nowhere else. Until now these functions answered from
 * local fixtures; they now call `/v1/...` on the same origin, which the demo harness
 * (`tools/demo/`) serves over a seeded SQLite database with mock models. The route names are
 * `docs/briefs/app-database-and-bookshelf.md` section 11's, so when `yip-api` lands (KAN-136,
 * plan slice S9) it implements this list and this file does not change again.
 *
 * Shapes mirrored here, field for field:
 *   DrawingAnalysis  -> { description, characters: [Character] }   drawing/interface.py
 *   Character        -> { label, confidence, candidates: [{label, confidence}], body_type }
 *   Book             -> { subject, story: {title, pages}, illustrations, narration,
 *                         reading_level, consistency, safety: {flagged, reasons}, description }
 *                                                                  serving/book.py
 *
 * Nothing here sends the drawing, the child's nickname or any derived field to another origin.
 * There is no other origin: the CSP (`app/nginx.conf.template`, repeated by the demo server)
 * allows 'self' and nothing else, so an accidental third-party call fails at runtime rather than
 * waiting to be caught in review.
 */

const BASE = "/v1";

/* A child watching a spinner has no way to tell "slow" from "never". Every call here resolves
 * or rejects within a bounded time, so the UI always reaches a screen with a way out of it.
 * Generous, because the real path is a GPU queue: illustration alone measures 39-44s a page. */
const LIMIT_MS = 90_000;

/** Thrown with the server's machine-readable code, so a caller can switch on `no_consent`
 *  or `gate_closed` instead of matching on a sentence that may be reworded. */
export class ApiError extends Error {
  constructor(code, message, status) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

async function call(path, { method = "GET", body, limitMs = LIMIT_MS } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), limitMs);
  let response;
  try {
    response = await fetch(BASE + path, {
      method,
      signal: controller.signal,
      headers: body === undefined ? undefined : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      // Same-origin by default, but said out loud: the session and the gate are cookies.
      credentials: "same-origin",
    });
  } catch (error) {
    throw new ApiError("unreachable", "We could not reach the Primer.", 0);
  } finally {
    clearTimeout(timer);
  }
  const text = await response.text();
  const payload = text ? JSON.parse(text) : {};
  if (!response.ok) {
    throw new ApiError(payload.error || "error", payload.message || "Something went wrong.", response.status);
  }
  return payload;
}

/* --- accounts ------------------------------------------------------------------------ */

export const createAccount = (email, password) =>
  call("/accounts", { method: "POST", body: { email, password } });

export const verifyCode = (email, code) =>
  call("/accounts:verify", { method: "POST", body: { email, code } });

export const resendCode = (email) =>
  call("/accounts:resendCode", { method: "POST", body: { email } });

export const signIn = (email, password) =>
  call("/sessions", { method: "POST", body: { email, password } });

export const signOut = () => call("/sessions", { method: "DELETE" });

export const me = () => call("/me");

/* --- the parent gate ------------------------------------------------------------------
 *
 * The gate is an authentication step, not a navigation step: `openGate` returns a short-lived
 * session the server requires on every parent endpoint, so hiding the dashboard's URL is not
 * what protects it. `closeGate` is called when a child surface opens -- leaving for a child
 * drops the gate, and so does the TTL. */

export const openGate = (pin) => call("/gate:check", { method: "POST", body: { pin } });

/** Set or replace the PIN. Needs a signed-in session, never an open gate: a gate that is open
 *  could set the secret that opens it. */
export const setPin = (pin) => call("/gate/pin", { method: "PUT", body: { pin } });

export const closeGate = () => call("/gate", { method: "DELETE" });

/* --- children ------------------------------------------------------------------------- */

export const children = () => call("/children");

export const addChild = (profile) => call("/children", { method: "POST", body: profile });

export const editChild = (childId, fields) =>
  call(`/children/${childId}`, { method: "PATCH", body: fields });

export const deleteChild = (childId) => call(`/children/${childId}`, { method: "DELETE" });

/** Verifiable parental consent, recorded before anything about the child is processed. An
 *  address proved by a one-time code is not consent and is never treated as it. */
export const grantConsent = (childId, scopes) =>
  call(`/children/${childId}:grantConsent`, { method: "POST", body: { scopes } });

export const withdrawConsent = (childId) =>
  call(`/children/${childId}:withdrawConsent`, { method: "POST", body: {} });

/* --- the shelf and the book ------------------------------------------------------------ */

/** Approved books, plus the pending tiles. A pending entry carries no title and no thumbnail --
 *  only the child's own drawing -- because unreviewed generated text does not reach a child. */
export const library = (childId) => call(`/children/${childId}/books`);

/** The same shelf as a parent sees it: archived books included. Behind the gate, because a
 *  child's surface must not be able to ask for what a parent took off the shelf. */
export const wholeShelf = (childId) => call(`/children/${childId}/books?all=1`);

export const book = (bookId) => call(`/books/${bookId}`);

/**
 * What did the child draw?
 *
 * Returns a DrawingAnalysis plus the `drawing_id` the build needs. `characters[0].candidates` is
 * the ranked guess list the confirm step turns into chips -- the recogniser is measured on top-5
 * precisely because the child picks from a handful rather than being told one answer.
 *
 * `childId` rides in the query string so the server can refuse on consent *before* it reads the
 * drawing: buffering a child's drawing and then deleting it is still processing it.
 */
export const analyse = (childId, dataUrl) =>
  call(`/drawings?child_id=${encodeURIComponent(childId)}`, {
    method: "POST",
    body: { image: dataUrl },
  });

/**
 * Start a book. Returns `{ book_id }` immediately; poll `book(id)` until `status` is no longer
 * `building`. It is not awaited because it cannot be: six pages is four-plus GPU-minutes against
 * a 90-second client limit.
 */
export const buildBook = (childId, request) =>
  call(`/books?child_id=${encodeURIComponent(childId)}`, { method: "POST", body: request });

/* --- the review gate -------------------------------------------------------------------- */

export const reviews = () => call("/reviews");

/* One page's picture, made while the parent reviews (`serving/pictures.py`). Answers
 * `{page_index, image_ref, alt_text}`; a page already drawn answers at once. The server waits up
 * to 240 s for the illustrator, so this waits a little longer than that rather than the usual
 * limit, which would abandon a page the server is still paying for. Parent screen only: the
 * route needs the gate, and a child's screen never asks for a picture. */
const PICTURE_LIMIT_MS = 250_000;

export const illustratePage = (bookId, pageIndex) =>
  call(`/books/${bookId}/pages/${pageIndex}:illustrate`, { method: "POST", limitMs: PICTURE_LIMIT_MS });

export const approveBook = (bookId) => call(`/books/${bookId}:approve`, { method: "POST" });

export const requestChanges = (bookId, feedback) =>
  call(`/books/${bookId}:requestChanges`, { method: "POST", body: { feedback } });

export const archiveBook = (bookId) => call(`/books/${bookId}:archive`, { method: "POST" });

export const unarchiveBook = (bookId) => call(`/books/${bookId}:unarchive`, { method: "POST" });

export const rateBook = (bookId, rating) =>
  call(`/books/${bookId}/rating`, { method: "PUT", body: { rating } });

export const deleteBook = (bookId) => call(`/books/${bookId}`, { method: "DELETE" });

/* --- settings ---------------------------------------------------------------------------- */

export const settings = (childId) => call(`/children/${childId}/settings`);

export const saveSettings = (childId, values) =>
  call(`/children/${childId}/settings`, { method: "PUT", body: values });

/* --- the developer surface and the demo's mailbox ------------------------------------------ */

/** Per-stage health. Measured numbers only; see `app/fixtures/stages.json`. */
export const stages = () => call("/stages");

/** Demo-only: every message the product would have sent. Not a product surface. */
export const outbox = () => call("/outbox");

/* --- which child is on screen --------------------------------------------------------------
 *
 * A `child_id` is an opaque random UUID that carries nothing, which is the one reason it is
 * allowed in a URL at all. Nothing derived from a drawing, a nickname or a label ever goes here.
 */

export function currentChildId() {
  return new URLSearchParams(location.search).get("child") || sessionStorage.getItem("primer.child");
}

export function rememberChild(childId) {
  sessionStorage.setItem("primer.child", childId);
}

/** Paint a child's theme on the document. Presentation only -- see `app/css/themes.css`. */
export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme || "thistle";
}

export function forgetEverything() {
  sessionStorage.clear();
  localStorage.clear();
}
