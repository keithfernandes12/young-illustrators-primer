<p align="center">
  <img src="docs/assets/logo.svg" alt="Young Illustrator's Primer logo: Pip, a glowing owl, over a crayon line" width="140">
</p>

<h1 align="center">Young Illustrator's Primer</h1>

<p align="center"><b>Your child draws the hero. The Primer writes the book.</b></p>

<p align="center">
  <a href="https://youtu.be/6fG-Nu0MHcY">
    <img src="docs/assets/readme/demo-poster.jpg" alt="Play the 23-second demo on YouTube: Young Illustrator's Primer, your child draws the hero, the Primer writes the book" width="720">
  </a>
  <br>
  <sub>▶ <a href="https://youtu.be/6fG-Nu0MHcY"><b>Watch the 23-second demo on YouTube</b></a>
  · ▶ <a href="https://www.youtube.com/watch?v=mnXSdwuxdCY"><b>Watch the full product walkthrough</b></a></sub>
</p>

---

Every day, children draw heroes. **Young Illustrator's Primer turns that drawing into a picture book
that teaches them to read.** The child draws a character, taps to confirm what it is, and Pip the owl
writes a short story starring it, pitched at the child's reading level and built around words their
parent wants them to learn. The drawing appears on every page, and each word lights up as it is read
aloud.

**A grown-up reads every story first.** Nothing reaches the child's bookshelf until a parent approves
it.

## How it works

| 1. Draw | 2. Confirm | 3. Parent approves | 4. Read along |
|---|---|---|---|
| <img src="docs/assets/readme/child-draw.png" alt="Draw your hero: a crayon cat on the drawing panel" width="200"> | <img src="docs/assets/readme/child-confirm.png" alt="Who is this? Picture chips with the recogniser's guesses" width="200"> | <img src="docs/assets/readme/parent-review.png" alt="Parent dashboard: the new story page by page, with Approve" width="200"> | <img src="docs/assets/readme/child-reader.png" alt="The reader, with the word being read aloud lit up" width="200"> |
| Big picture buttons, nothing to type | A fine-tuned SigLIP 2 model guesses; the child's tap decides | Safety checks before and after writing, then a parent reads it | The child's drawing on every page, read aloud word by word |

## Under the hood

- **Models:** SigLIP 2 drawing recogniser (fine-tuned, top-5 0.944 on Quick, Draw!), Qwen2.5 story
  writer, Stable Diffusion 1.5 + ControlNet illustrator, CLIP character-consistency check, Whisper
  read-aloud speech.
- **MLOps:** Airflow, DVC and Great Expectations for data; MLflow tracking and registry; Fairlearn
  bias slices for every model; GitHub Actions CI; Google Cloud (Cloud Run, Vertex AI, Cloud Storage).

## Try the demo

Python 3.11+, no cloud account needed:

```bash
pip install -e ".[demo]"
python -m tools.demo.seed --reset
python -m uvicorn tools.demo.server:app --port 8099
```

Open <http://127.0.0.1:8099/account.html> and sign in with the demo account in
[`tools/demo/README.md`](tools/demo/README.md). The demo runs the real app with fictional data and
stand-ins for the models.

## Learn more

- **[Deep dive](docs/deep-dive.md):** every screen, each model's data and metrics, safety and privacy,
  and the MLOps loop.
- **[Data pipeline reference](docs/data-pipeline.md):** sources, validation, Airflow, DVC versions,
  bias reports, tests, and how to reproduce the pipeline on your machine.
- **[Project summary](docs/project_scoping_tldr.md)** · **[Contributing (AGENTS.md)](AGENTS.md)**

---

<p align="center">
  Built for IE 7374 MLOps by Rutvij Surti · Kush Patel · Keith Fernandes · Rishi Parekh · Diya Kaswa · Adit Vakil
</p>
