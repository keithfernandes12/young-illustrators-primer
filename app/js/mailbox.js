/* The demo's outbox. Not a product surface: there is nothing like this in `yip-api`.
 *
 * It exists so two things can be checked by looking rather than by trusting a comment: that the
 * one-time code is deliverable at all, and that the review notice carries nothing. If a nickname,
 * a story title or a book id ever appears in a message body here, the rule has been broken.
 */

import { outbox } from "./api.js";

const holder = document.getElementById("mail");

function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids.flat()) if (kid != null) node.append(kid);
  return node;
}

async function paint() {
  let mail;
  try {
    ({ mail } = await outbox());
  } catch {
    holder.textContent = "";
    holder.append(
      el(
        "p",
        { className: "note" },
        "Sign in first — the mailbox only shows your own messages. ",
        el("a", { href: "account.html" }, "Sign in"),
      ),
    );
    return;
  }

  holder.textContent = "";
  if (mail.length === 0) {
    holder.append(el("p", { className: "note" }, "Nothing sent yet."));
    return;
  }
  for (const message of mail) {
    holder.append(
      el(
        "article",
        { className: "adult-card" },
        el(
          "div",
          { className: "row row--between" },
          el("h2", {}, message.subject),
          el("span", { className: "tag" }, message.kind),
        ),
        el("pre", { className: "mail-body" }, message.body),
        el("p", { className: "note" }, message.sent_at),
      ),
    );
  }
}

paint();
setInterval(paint, 5000);
