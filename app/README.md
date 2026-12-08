# The Primer's web app

Three surfaces, one static site. No build step, no dependencies, no Node.

| Page | Who | What |
|---|---|---|
| `account.html` | a parent | create an account, prove the address with a one-time code, sign in |
| `dashboard.html` | a parent | the review queue, the child profiles, consent, themes |
| `parent.html` | a parent | one child's learning plan: length, reading level, what to avoid, deletion |
| `library.html` | a child | their bookshelf, and the button that starts a new one |
| `index.html` | a child, 3–5 | draw a hero → confirm what it is → wait → the story goes for review |
| `dev.html` | the team | per-stage model health, from committed sources |
| `mailbox.html` | — | demo only: the mail the product would have sent |

## Why there is no framework

There is no Node toolchain on this project, so a Vite or Next app would be code nobody here could
build, lint or run. Plain HTML, CSS and ES modules can be opened, served and tested with what the
repo already has. The cost is no component model; the benefit is that the whole thing runs with
`python -m http.server`, deploys as static files, and pulls in no third-party code — which on a
children's product is a privacy property, not just a preference.

## Run it

**These files no longer work on their own.** `js/api.js` now calls `/v1/...` on its own origin,
so every page needs something answering those routes: the whole product — accounts, children,
consent, review — is server state, and there is no honest way to fake it in a browser tab. Until
`yip-api` exists (S9 / KAN-136), the thing that answers is the demo harness:

```bash
.venv/Scripts/python.exe -m tools.demo.seed --reset
.venv/Scripts/python.exe -m uvicorn tools.demo.server:app --port 8099
```

Then open <http://127.0.0.1:8099/account.html>. `tools/demo/README.md` has the sign-in details
and the list of everything it fakes. `.claude/launch.json` has it as the `demo` preview target.

**What this costs, said plainly:** the `Dockerfile` and `nginx.conf.template` here still build and
serve these files, and that image now serves a site whose every page stops at "we could not reach
the Primer". The static deploy was only ever useful while the app answered from fixtures. Point it
at `yip-api` when there is one, or deploy the harness alongside it if a hosted demo is wanted
sooner — but the harness is not production code and `tools/demo/README.md` says why.

The old `python -m http.server 5173 --directory app` (and the `app` entry in `launch.json`) now
serve the same dead site. They are kept because they are still the fastest way to check markup and
styling, which is all they were ever load-bearing for.

## Test it

The frontend is tested from Python, because that is the toolchain this repo has:

```bash
python -m pytest tests/app -q
```

Those tests enforce the rules in `.claude/skills/kids-ux/SKILL.md` that regress quietly — touch
target floors, icon buttons without labels, a request to another origin, child data reaching the
URL. Review the pages against the interface rules with the `web-design-guidelines` skill.

## The seam

`js/api.js` is the only file that knows where data comes from. It answers from `fixtures/`, shaped
field-for-field like the real dataclasses:

| Fixture | Mirrors |
|---|---|
| `fixtures/analysis.json` | `primer.drawing.interface.DrawingAnalysis` |
| `fixtures/book.json` | `primer.serving.book.Book` |
| `fixtures/stages.json` | the committed `CARD.md` figures the dev page shows |

`app/fonts/` holds Baloo 2 (latin subset, SIL OFL, licence included). It is served from our own
origin, never a font CDN: see the Content-Security-Policy in `nginx.conf.template`.

When `yip-api` exists (KAN-136, plan slice S9), set `BASE` in `js/api.js` to its origin and each
function becomes a `fetch`. No other file changes.

## Deploy to Cloud Run — not yet

**The recipe below does not produce a working site, and is kept only so the next person does
not write it again.** The image is `nginx:alpine` plus the static files, and since the demo
harness every screen calls `/v1/...`, which nginx has nothing to answer with. Deploying it
gets you seven pages that all stop at "we could not reach the Primer". It becomes a real
recipe when `yip-api` exists (plan slice S9) and the files are served beside it or behind the
same origin. Build it locally if you want to check the headers; do not `gcloud run deploy` it.

```bash
docker build -t yip-app app/
docker run --rm -p 8080:8080 -e PORT=8080 yip-app       # check http://localhost:8080/healthz
```

```bash
gcloud run deploy yip-app \
  --source app/ \
  --region us-central1 \
  --project "$YIP_SHARED_PROJECT" \
  --allow-unauthenticated \
  --no-traffic
```

`--no-traffic` deploys a revision without sending it any. Promoting a revision, like every other
traffic change, is a person's call (`.claude/hooks/guard_cloud.py`, and the `deploy-cloud-run`
skill's canary steps).

**Not yet deployed.** S1 (the GCP foundation in Terraform) has not been built, so no service,
Artifact Registry repository or IAM binding exists for this to land in. The commands above are the
path, not a record of something that has run.

`nginx.conf.template` sets a Content-Security-Policy restricting the app to its own origin, so an
accidental font CDN or analytics beacon fails at runtime rather than quietly shipping a child's
data. `Permissions-Policy` denies the microphone outright until read-aloud is actually built.

## What is deliberately missing

Narration audio (stage 7, KAN-43, unowned), the 5–8 reader (`story` builds only `learn_to_read`),
character consistency across pages (scored by KAN-105 on `main`, but no book has a parent-approved reference to score against), painted
illustrations (the reader shows the child's own drawing and says so), and sign-in. Each is marked
in the UI where a user would look for it, rather than faked.
