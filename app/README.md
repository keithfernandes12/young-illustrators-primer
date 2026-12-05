# The Primer's web app

Three surfaces, one static site. No build step, no dependencies, no Node.

| Page | Who | What |
|---|---|---|
| `index.html` | a child, 3–5 | draw a hero → confirm what it is → wait → read the story |
| `parent.html` | a parent | story settings, what to avoid, read-aloud, privacy and deletion |
| `dev.html` | the team | per-stage model health, from committed sources |

## Why there is no framework

There is no Node toolchain on this project, so a Vite or Next app would be code nobody here could
build, lint or run. Plain HTML, CSS and ES modules can be opened, served and tested with what the
repo already has. The cost is no component model; the benefit is that the whole thing runs with
`python -m http.server`, deploys as static files, and pulls in no third-party code — which on a
children's product is a privacy property, not just a preference.

## Run it

```bash
python -m http.server 5173 --directory app
```

Then open <http://localhost:5173>. `.claude/launch.json` has the same thing as a preview target.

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

## Deploy to Cloud Run

The image is `nginx:alpine` plus the static files; it reads `$PORT`, which Cloud Run sets.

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
character consistency across pages (`Illustrator.consistency()` raises on `main`), painted
illustrations (the reader shows the child's own drawing and says so), and sign-in. Each is marked
in the UI where a user would look for it, rather than faked.
