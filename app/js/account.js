/* Create an account, prove the address with a one-time code, sign in.
 *
 * Three cards, one visible at a time. There is no router and no history entry per step, which is
 * deliberate: a half-finished signup in the back button is a half-finished signup someone can
 * land on with the wrong state.
 *
 * What this screen never does: it does not tell an anonymous caller whether an address already
 * has an account. `createAccount` answers the same way either way, and the copy here matches, so
 * the form cannot be used to find out who has signed up.
 */

import { createAccount, me, resendCode, signIn, verifyCode } from "./api.js";

const announce = document.getElementById("announce");
const cards = {
  signin: document.getElementById("card-signin"),
  create: document.getElementById("card-create"),
  code: document.getElementById("card-code"),
  link: document.getElementById("card-link"),
};

let pendingEmail = "";

/** Which instrument was used for the sign-up in progress, if there was one on this device. */
function sessionHow() {
  try {
    return JSON.parse(sessionStorage.getItem("primer.signup") || "{}").how;
  } catch {
    return undefined;
  }
}

function show(which, said) {
  for (const [name, card] of Object.entries(cards)) card.hidden = name !== which;
  announce.textContent = said;
  cards[which].querySelector("input")?.focus();
}

/** The screen that matches the instrument this server uses, and remember which it was. */
function waitForVerification(how, email, sent = true) {
  try {
    sessionStorage.setItem("primer.signup", JSON.stringify({ email, how }));
  } catch {
    /* A private window, or storage the browser refuses. Coming back to this page then shows
       the sign-in card instead of this one, which is survivable; failing the sign-up over it
       is not, because the account has already been made. */
  }
  if (how === "link") {
    document.getElementById("link-address").textContent = email;
    /* The gateway answers 201 with `verification_sent: false` when the account was made and the
     * mail failed. There is no resend route, so saying "we sent you a link" would leave the
     * parent waiting for something that is not coming. */
    document.getElementById("link-error").textContent = sent
      ? ""
      : "We could not send that email. Try signing in; if it refuses, ask for the link again later.";
    show("link", "Open the link we emailed you, then sign in.");
    return;
  }
  document.getElementById("code-address").textContent = email;
  show("code", "Enter the code we sent you.");
}

document.getElementById("go-create").addEventListener("click", () => show("create", "Create an account."));
document.getElementById("go-signin").addEventListener("click", () => show("signin", "Sign in."));

function fail(id, error) {
  document.getElementById(id).textContent = error.message || "Something went wrong.";
}

/* 1 · Sign in -------------------------------------------------------------------------- */

document.getElementById("form-signin").addEventListener("submit", async (event) => {
  event.preventDefault();
  document.getElementById("signin-error").textContent = "";
  const email = document.getElementById("signin-email").value.trim();
  const password = document.getElementById("signin-password").value;
  try {
    const result = await signIn(email, password);
    if (!result.verified) {
      // Signed in but unverified can do nothing at all, so the only useful screen is the one
      // that finishes verification. The harness answers this way; the real gateway refuses the
      // sign-in outright and the message it gives is shown below instead.
      pendingEmail = email;
      waitForVerification(sessionHow(), email);
      return;
    }
    location.href = "dashboard.html";
  } catch (error) {
    fail("signin-error", error);
  }
});

/* 2 · Create ---------------------------------------------------------------------------- */

document.getElementById("form-create").addEventListener("submit", async (event) => {
  event.preventDefault();
  document.getElementById("create-error").textContent = "";
  const email = document.getElementById("create-email").value.trim();
  const password = document.getElementById("create-password").value;
  try {
    const made = await createAccount(email, password);
    pendingEmail = email;
    // The address, and nothing else. This used to keep `{ email, password }` so that the
    // step after verification could sign in again without asking -- but the sign-in below
    // already happened, so the password bought nothing, and it was cleared on exactly one
    // path. Abandon the code screen and it stayed: a parent's password, in plain text, on
    // the shared family tablet the gate exists to defend, where that password *is* the
    // gate's secret.

    /* Signed in straight away, still unverified. Every endpoint except the code and the demo's
     * own mailbox refuses a parent whose address is not yet proved, so this grants nothing --
     * it is what makes the code readable in the mailbox, which in a real deployment would be
     * their actual inbox. A failure here means the address already had an account with another
     * password, and the code screen is still the right next step. */
    await signIn(email, password).catch(() => {});
    waitForVerification(made?.verification, email, made?.verification_sent !== false);
  } catch (error) {
    fail("create-error", error);
  }
});

/* 3 · The code --------------------------------------------------------------------------- */

document.getElementById("form-code").addEventListener("submit", async (event) => {
  event.preventDefault();
  document.getElementById("code-error").textContent = "";
  try {
    await verifyCode(pendingEmail, document.getElementById("code").value.trim());
  } catch (error) {
    fail("code-error", error);
    return;
  }
  // Verified. The session from the create step is still open and is now a verified one, so
  // there is nothing to sign in to again -- ask the server rather than keeping a credential
  // to replay. Only if that session is gone does the parent see the sign-in card.
  sessionStorage.removeItem("primer.signup");
  try {
    const who = await me();
    if (who.verified) {
      location.href = "dashboard.html";
      return;
    }
  } catch {
    /* no session: the create-step sign-in failed, so the card is the right next step */
  }
  show("signin", "Your address is verified. Sign in.");
});

document.getElementById("resend").addEventListener("click", async () => {
  document.getElementById("code-error").textContent = "";
  try {
    await resendCode(pendingEmail);
    announce.textContent = "Another code is on its way.";
    document.getElementById("code-error").textContent = "";
  } catch (error) {
    fail("code-error", error);
  }
});

/* Coming back to this page mid-signup.
 *
 * Reading the code means leaving: another app on a phone, another tab here. Keeping the pending
 * address only in a variable meant that coming back showed the sign-in card and the code screen
 * was unreachable, with an account created and no way to finish it. The address is the parent's
 * own, on the parent's own device, and it never reaches a child surface.
 */
const resuming = sessionStorage.getItem("primer.signup");
if (resuming) {
  const { email, how } = JSON.parse(resuming);
  pendingEmail = email;
  waitForVerification(how, email);
}

/* The link flow has nothing to submit: the parent opens the link in their mail, and the only
 * thing this page can do is try to sign in again. Signing in is what proves it was opened --
 * the server refuses an unverified account there, and that refusal is the message to show. */
document.getElementById("link-done").addEventListener("click", () => {
  sessionStorage.removeItem("primer.signup");
  show("signin", "Sign in.");
});

/* Already signed in and verified? Then this screen has nothing left to offer. */
(async () => {
  try {
    const who = await me();
    if (who.verified) location.replace("dashboard.html");
  } catch {
    /* not signed in, which is the normal case here */
  }
})();
