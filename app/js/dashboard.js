/* The parent's dashboard: what needs reading, the children, and the consent decision.
 *
 * Everything on this page is behind the parent gate, and the gate is checked by the server on
 * every call. The dialog below is how the parent is *asked*; it is not what protects the page.
 * That distinction is the whole of the brief's section 7: a gate that only hides a URL leaves
 * every endpoint behind it open, and the ID token is already in the browser.
 *
 * The review queue is the product's safety story made visible. Nothing a model generated
 * reaches a child until a person has read it, so this list is the only door, and it shows the
 * actual page text rather than a summary of it.
 */

import {
  approveBook,
  archiveBook,
  addChild,
  children,
  deleteBook,
  deleteChild,
  editChild,
  grantConsent,
  illustratePage,
  me,
  openGate,
  setPin,
  rateBook,
  rememberChild,
  requestChanges,
  reviews,
  signOut,
  unarchiveBook,
  wholeShelf,
  withdrawConsent,
} from "./api.js";

const announce = document.getElementById("announce");
const gateDialog = document.getElementById("gate-dialog");
const consentDialog = document.getElementById("consent-dialog");

const AVATARS = {
  otter: "🦦",
  moth: "🦋",
  fox: "🦊",
  whale: "🐳",
  beetle: "🐞",
  owl: "🦉",
};

const THEMES = {
  moonrise: "Moonrise Observatory",
  reef: "Shallow Reef",
  fernback: "Fernback Valley",
  thistle: "Thistle Keep",
  lanternwood: "Lanternwood",
  starfield: "Twin Suns",
  puddleday: "Muddy Puddles",
  ballroom: "The Royal Ball",
  comicboom: "Comic Panel",
};

/* --- getting in ------------------------------------------------------------------------- */

async function start() {
  let who;
  try {
    who = await me();
  } catch {
    location.replace("account.html");
    return;
  }
  if (!who.verified) {
    location.replace("account.html");
    return;
  }
  document.getElementById("lede").textContent = `Signed in as ${who.email}.`;
  if (who.gate_open) {
    paint();
  } else {
    gateDialog.showModal();
  }
}

/* The first parent on a fresh account has no PIN, so the gate cannot be opened until one is
 * set. Rather than a second screen to find, the same dialog switches: the server answers
 * `no_pin` and this asks them to choose one. `PUT /v1/gate/pin` needs the session, not the
 * gate -- a gate that is open could otherwise set the secret that opens it. */
let settingPin = false;

function askForAPin() {
  settingPin = true;
  document.getElementById("gate-title").textContent = "Choose a PIN";
  document.getElementById("gate-prompt").textContent =
    "Four digits, for reaching the parent pages. Not one your child can watch you type.";
  document.getElementById("gate-submit").textContent = "Save it";
  document.getElementById("gate-confirm-field").hidden = false;
  document.getElementById("gate-confirm").value = "";
  document.getElementById("gate-pin").value = "";
  document.getElementById("gate-pin").focus();
}

/* Back to unlocking. Without this a failure after the PIN was saved leaves the dialog saying
 * "Choose a PIN" and "Save it" while it is in fact checking one. */
function askForTheGate() {
  settingPin = false;
  document.getElementById("gate-title").textContent = "Grown-ups only";
  document.getElementById("gate-prompt").textContent =
    "Type your PIN to reach the parent pages.";
  document.getElementById("gate-submit").textContent = "Unlock";
  document.getElementById("gate-confirm-field").hidden = true;
  document.getElementById("gate-confirm").value = "";
}

/* The server allows a PIN to be set only from a sign-in made in the last ten minutes, so a
 * parent who has been reading the page refuses here through no fault of their own. The message
 * says to sign in again, so the dialog has to offer it: its other exits are Save and the way
 * back to the child's books. */
function askThemToSignInAgain(message) {
  document.getElementById("gate-error").textContent = message;
  document.getElementById("gate-sign-in-again").hidden = false;
}

document.getElementById("gate-sign-in-again").addEventListener("click", async () => {
  await signOut().catch(() => {});
  location.replace("account.html");
});

document.getElementById("gate-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const error = document.getElementById("gate-error");
  error.textContent = "";
  const pin = document.getElementById("gate-pin").value;
  try {
    if (settingPin) {
      // Checked here and not by the server: the server has only one of the two entries.
      if (document.getElementById("gate-confirm").value !== pin) {
        error.textContent = "Those two are not the same. Try again.";
        return;
      }
      await setPin(pin);
      askForTheGate();
    }
    await openGate(pin);
  } catch (problem) {
    if (problem?.code === "no_pin") {
      askForAPin();
      return;
    }
    if (problem?.code === "sign_in_again") {
      askThemToSignInAgain(problem.message);
      return;
    }
    error.textContent = problem.message;
    return;
  }
  document.getElementById("gate-pin").value = "";
  gateDialog.close();
  paint();
});

document.getElementById("sign-out").addEventListener("click", async () => {
  await signOut().catch(() => {});
  location.replace("account.html");
});

/* --- painting ---------------------------------------------------------------------------- */

async function paint() {
  await Promise.all([paintReviews(), paintChildren()]);
}

/** A node, built without innerHTML: every value below is a parent's or a model's text. */
function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids.flat()) {
    if (kid != null) node.append(kid);
  }
  return node;
}

async function paintChildren() {
  const holder = document.getElementById("children");
  holder.textContent = "";
  const { children: kids } = await children();
  if (kids.length === 0) {
    holder.append(el("p", { className: "note" }, "No profiles yet. Add one below."));
    return;
  }
  for (const kid of kids) {
    const locked = kid.consent_state !== "active";
    const name = kid.nickname || `the ${kid.avatar}`;
    const card = el(
      "article",
      { className: "kid-card" },
      el(
        "div",
        { className: "kid-card-head" },
        el("span", { className: "avatar", ariaHidden: "true" }, AVATARS[kid.avatar] || "🦦"),
        el(
          "div",
          {},
          el("h3", {}, name),
          el("p", { className: "note" }, `${kid.age} years · ${THEMES[kid.theme] || kid.theme}`),
        ),
      ),
      el(
        "div",
        { className: "row" },
        locked
          ? el("span", { className: "tag tag-locked" }, "Drawing locked")
          : el("span", { className: "tag" }, `${kid.books.approved} on the shelf`),
        kid.books.pending > 0
          ? el("span", { className: "tag tag-wait" }, `${kid.books.pending} to read`)
          : null,
        kid.books.archived > 0
          ? el("span", { className: "tag" }, `${kid.books.archived} archived`)
          : null,
      ),
    );

    const theme = el(
      "select",
      { ariaLabel: `Theme for ${name}` },
      ...Object.entries(THEMES).map(([slug, label]) =>
        el("option", { value: slug, selected: slug === kid.theme }, label),
      ),
    );
    theme.addEventListener("change", async () => {
      await editChild(kid.child_id, { theme: theme.value });
      announce.textContent = `${name}'s theme is now ${THEMES[theme.value]}.`;
    });
    card.append(el("div", { className: "adult-field" }, el("label", {}, "Theme"), theme));

    const open = el("a", { className: "btn", href: `library.html?child=${encodeURIComponent(kid.child_id)}` }, "Open their books");
    open.addEventListener("click", () => rememberChild(kid.child_id));
    const plan = el("a", { className: "btn btn-quiet", href: `parent.html?child=${encodeURIComponent(kid.child_id)}` }, "Learning plan");

    const consentButton = locked
      ? el("button", { className: "btn btn-primary", type: "button" }, "Let them draw")
      : el("button", { className: "btn btn-quiet", type: "button" }, "Withdraw consent");
    consentButton.addEventListener("click", async () => {
      if (locked) {
        document.getElementById("consent-who").textContent = name;
        consentDialog.returnValue = "";
        consentDialog.showModal();
        consentDialog.addEventListener(
          "close",
          async () => {
            if (consentDialog.returnValue !== "grant") return;
            // Two scopes, and deliberately not the training one: the brief's default is that a
            // child's drawing is never copied into a corpus, and a tickbox nobody read is not
            // the place to change that.
            await grantConsent(kid.child_id, ["store_drawings"]);
            announce.textContent = `${name} can draw now.`;
            paint();
          },
          { once: true },
        );
      } else {
        await withdrawConsent(kid.child_id);
        announce.textContent = `Consent withdrawn for ${name}.`;
        paint();
      }
    });

    const remove = el("button", { className: "btn btn-danger", type: "button" }, "Delete profile");
    remove.addEventListener("click", async () => {
      if (!confirm(`Delete ${name}'s profile, their drawings and their books? This cannot be undone.`)) return;
      await deleteChild(kid.child_id);
      announce.textContent = "Profile deleted.";
      paint();
    });

    card.append(el("div", { className: "row" }, open, plan, consentButton, remove));
    card.append(shelfControls(kid, name));
    holder.append(card);
  }
}

let reviewTimer = null;

/* One page of a story under review: its words, and a place for its picture. */
function reviewPage(item, text, index) {
  const drawn = (item.illustrations ?? []).find((picture) => picture.page_index === index);
  const picture = el("img", {
    className: "review-picture",
    alt: drawn?.alt_text || `A picture for page ${index + 1}`,
    hidden: !drawn,
  });
  if (drawn) picture.src = drawn.image_ref;
  const status = el("span", { className: "note review-picture-status" }, "");
  const row = el("li", {}, el("span", {}, text, picture, status));
  row.dataset.page = String(index);
  return row;
}

/* Ask for each page's picture in turn, and show it as it arrives. One at a time, because the
 * illustrator draws one page at a time and a burst would only queue behind it. The approval
 * covers what the parent can see here, so a page whose picture failed says so rather than
 * looking finished. Pictures are only made on this screen, behind the gate: the child's reader
 * shows what is stored and never asks for more. */
async function drawPictures(item, body) {
  for (let index = 0; index < item.story.pages.length; index += 1) {
    const row = body.querySelector(`li[data-page="${index}"]`);
    if (!row || !row.isConnected) return;
    const picture = row.querySelector(".review-picture");
    const status = row.querySelector(".review-picture-status");
    if (!picture.hidden) continue;
    status.textContent = "Drawing a picture…";
    try {
      const made = await illustratePage(item.book_id, index);
      picture.src = made.image_ref;
      picture.alt = made.alt_text || picture.alt;
      picture.hidden = false;
      status.textContent = "";
    } catch (error) {
      if (error.code === "illustrator_unavailable" && error.message === "Pictures are not switched on.") {
        /* Off in this deployment: say it once, on the first page, and stop asking. */
        status.textContent = "Pictures are not switched on, so this story will show the drawing.";
        return;
      }
      if (error.code === "not_in_review" || error.code === "book_changed") return;
      status.textContent = "No picture for this page; it will show the drawing instead.";
    }
  }
}

async function paintReviews() {
  const holder = document.getElementById("reviews");
  holder.textContent = "";
  const { reviews: items } = await reviews();
  /* A rewrite finishes while the parent is looking at the queue. Without this they see "come
   * back in a moment" until they reload, which reads as the request having gone nowhere. */
  clearTimeout(reviewTimer);
  if (items.some((item) => item.status === "building")) {
    reviewTimer = setTimeout(paintReviews, 3000);
  }
  if (items.length === 0) {
    holder.append(
      el("p", { className: "note" }, "Nothing is waiting. You will get an email when there is."),
    );
    return;
  }
  for (const item of items) {
    const who = item.child.nickname || `the ${item.child.avatar}`;
    const building = item.status === "building";
    const card = el("article", { className: "adult-card" });

    card.append(
      el(
        "div",
        { className: "row row--between" },
        el("h3", {}, building ? `A story for ${who} is being rewritten` : `A story for ${who}`),
        el(
          "span",
          { className: "tag tag-wait" },
          item.revision > 0 ? `Round ${item.revision + 1} of 4` : "First draft",
        ),
      ),
    );

    if (building) {
      card.append(el("p", { className: "note" }, "Come back in a moment."));
      holder.append(card);
      continue;
    }

    const body = el(
      "div",
      { className: "review" },
      item.drawing_ref
        ? el("img", { className: "review-art", src: item.drawing_ref, alt: `${who}'s drawing` })
        : el("div", { className: "review-art" }),
      el(
        "div",
        {},
        el("h4", { className: "book-title" }, item.story.title),
        el("ol", { className: "review-pages" }, ...item.story.pages.map((page, index) => reviewPage(item, page, index))),
      ),
    );
    card.append(body);

    const feedback = el("textarea", {
      rows: 2,
      placeholder: "What would you like changed?",
      ariaLabel: "What would you like changed?",
    });

    const approve = el("button", { className: "btn btn-primary", type: "button" }, "Approve, put it on the shelf");
    approve.addEventListener("click", async () => {
      await approveBook(item.book_id);
      announce.textContent = "Approved.";
      paint();
    });

    const change = el(
      "button",
      { className: "btn", type: "button", disabled: item.revisions_left === 0 },
      item.revisions_left === 0 ? "No rounds left" : "Ask for a change",
    );
    change.addEventListener("click", async () => {
      if (!feedback.value.trim()) {
        feedback.focus();
        return;
      }
      await requestChanges(item.book_id, feedback.value.trim());
      announce.textContent = "Sent back to be rewritten.";
      paint();
    });

    const drop = el("button", { className: "btn btn-danger", type: "button" }, "Delete it");
    drop.addEventListener("click", async () => {
      if (!confirm("Delete this story and the drawing it came from?")) return;
      await deleteBook(item.book_id);
      paint();
    });

    card.append(
      el("div", { className: "adult-field" }, el("label", {}, "Changes"), feedback),
      el("div", { className: "row" }, approve, change, drop),
      el(
        "p",
        { className: "note" },
        `Reading level ${item.reading_level ?? "—"} · the drawing was read as "${item.subject?.label ?? "something"}"`,
      ),
    );
    holder.append(card);
    /* Only now, with the card on the page: `drawPictures` stops when a row is no longer
     * connected (the parent left or the queue repainted), so starting it before the card is
     * attached made it stop before the first page -- no picture asked for, and not even the
     * "not switched on" note. */
    drawPictures(item, body);
  }
}

/* --- adding a child ----------------------------------------------------------------------- */

document.getElementById("form-add").addEventListener("submit", async (event) => {
  event.preventDefault();
  const error = document.getElementById("add-error");
  error.textContent = "";
  try {
    await addChild({
      nickname: document.getElementById("add-nickname").value.trim(),
      age: Number(document.getElementById("add-age").value),
      avatar: document.getElementById("add-avatar").value,
      theme: document.getElementById("add-theme").value,
    });
  } catch (problem) {
    error.textContent = problem.message;
    return;
  }
  document.getElementById("add-nickname").value = "";
  announce.textContent = "Profile added. It cannot draw until you say so.";
  paint();
});

/* --- the parent's view of one child's shelf -------------------------------------------------
 *
 * Rate, archive and delete live here rather than on the child's library, and that placement is
 * the decision: they are a parent's controls over a child's things, and putting them on the
 * child's own surface would hand a four-year-old a button that removes their books.
 *
 * Loaded only when the parent opens the section. A dashboard with four children would otherwise
 * fetch four shelves to show four collapsed summaries.
 */

function shelfControls(kid, name) {
  const list = el("div", { className: "card-list card-list--tight" });
  const box = el(
    "details",
    {},
    el("summary", {}, `${name}'s bookshelf`),
    list,
  );
  box.addEventListener(
    "toggle",
    async () => {
      if (!box.open) return;
      list.textContent = "Loading…";
      const { books } = await wholeShelf(kid.child_id);
      const done = books.filter((b) => b.review_state === "approved" || b.review_state === "archived");
      list.textContent = "";
      if (done.length === 0) {
        list.append(el("p", { className: "note" }, "No finished books yet."));
        return;
      }
      for (const b of done) list.append(shelfRow(b));
    },
    { once: false },
  );
  return box;
}

function shelfRow(b) {
  const archived = b.review_state === "archived";
  const stars = el("div", { className: "stars", role: "group", ariaLabel: "Rating" });
  for (let n = 1; n <= 5; n += 1) {
    const star = el("button", {
      className: "star",
      type: "button",
      ariaLabel: `${n} star${n === 1 ? "" : "s"}`,
      textContent: n <= (b.rating || 0) ? "★" : "☆",
    });
    star.setAttribute("aria-pressed", String(n <= (b.rating || 0)));
    star.addEventListener("click", async () => {
      // Tapping the current rating clears it: a rating is optional, so there has to be a way back
      // to none without a separate control.
      await rateBook(b.book_id, b.rating === n ? null : n);
      paint();
    });
    stars.append(star);
  }

  const shelve = el(
    "button",
    { className: "btn btn-quiet", type: "button" },
    archived ? "Put it back" : "Archive",
  );
  shelve.addEventListener("click", async () => {
    await (archived ? unarchiveBook(b.book_id) : archiveBook(b.book_id));
    announce.textContent = archived ? "Back on the shelf." : "Taken off the shelf.";
    paint();
  });

  const drop = el("button", { className: "btn btn-danger", type: "button" }, "Delete");
  drop.addEventListener("click", async () => {
    if (!confirm(`Delete "${b.title}" and the drawing it came from?`)) return;
    await deleteBook(b.book_id);
    paint();
  });

  return el(
    "div",
    { className: "row row--between shelf-row" },
    el(
      "div",
      {},
      el("strong", {}, b.title || "Untitled"),
      el(
        "p",
        { className: "note" },
        archived ? "Off the shelf" : `${b.page_count} pages · on the shelf`,
      ),
    ),
    el("div", { className: "row" }, stars, shelve, drop),
  );
}

start();
