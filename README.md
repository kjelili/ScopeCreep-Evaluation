# Scope Creep Detector — Evaluation Instrument

**Frozen evaluation copy (v2.4.0)** of the Scope Creep Detector, used to
generate the empirical results in Chapter 6 of the thesis *Exploring ways
to mitigate scope creep through the applications of Artificial
Intelligence*. This repository exists for supervisors and examiners: it
holds the ablation kit, the labelled benchmark, and everything needed to
reproduce the reported numbers.

> The practitioner-facing app lives in a separate repository
> ([ScopeCreep-WebApp](https://github.com/kjelili/ScopeCreep-WebApp) →
> <https://scope-creep-web-app.vercel.app>) and continues to evolve with
> pilot feedback. **This copy is version-pinned** so that evaluation
> results remain reproducible against the exact artefact that produced
> them.

---

## 🔬 What this instrument measures

| Study | Mechanism | Thesis § |
|---|---|---|
| Ablation (component contribution) | `scripts/ablation.py`: keyword baseline, no-retrieval (top_k=0), retrieval depth k=1/3/5 | 6.5 |
| Cross-model comparison (RQ1) | `--models openai,anthropic,gemini`; retrieval held constant on OpenAI embeddings | 6.6 |
| Evidence grounding fidelity (FR6) | grounding rate + evidence-basis (conflict / omission / none) per condition | 6.7 |
| AI-vs-practitioner agreement | PM review layer in the app; dual-layer CSV export (`pm_*` columns) | 6.6.1 |

## 📊 Reproducing the Chapter 6 tables

1. Deploy this repository to Vercel (or run locally:
   `pip install -r requirements.txt && uvicorn app.main:app`).
   Set `OPENAI_API_KEY`, and `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` for
   the cross-model runs. **Enable Vercel Deployment Protection** — this
   instance is not for public use.
2. Review the ground-truth labels in `test_data/labelled_test_emails.csv`
   (30 emails; labelling protocol per thesis §6.3 — inter-rater checks
   apply before results are quoted).
3. Run:

```bash
python scripts/ablation.py \
    --base https://<your-eval-deployment>.vercel.app \
    --scope "test_data/Scope Document.pdf" \
    --emails test_data/labelled_test_emails.csv \
    --models openai,anthropic,gemini \
    --conditions demo,noret,k1,full,k5 \
    --out ablation_results
```

`ablation_results/summary.csv` contains one row per condition — precision,
recall, F1, accuracy, flag rate, grounding rate, evidence-basis counts,
responding model version, runtime — plus per-condition row files for
error analysis. See [docs/ABLATION.md](docs/ABLATION.md) for condition
definitions and interpretation guidance.

## ✅ Verification status of this snapshot

- 55 backend tests + 17 privacy-scrub tests passing (`python -m pytest
  tests/ -v` · `node --test tests/scrubber.test.mjs`)
- Provider-split test: the embedder never judges, the judge never embeds
- Full build history with per-step verification evidence:
  [docs/BUILD_LOG.md](docs/BUILD_LOG.md)
- Requirements traceability (FR1–FR7 / NFR1–NFR6):
  [docs/TRACEABILITY.md](docs/TRACEABILITY.md)

## 📁 Contents

```
app/          the artefact (identical pipeline to the practitioner app, v2.4.0)
scripts/      ablation.py — the evaluation runner
test_data/    scope document, sample emails, labelled benchmark (30 emails)
tests/        72-test suite
docs/         architecture, API, ablation guide, build log, traceability
```

## ⚠️ Reproducibility caveats (declared)

Temperature is 0 for all models; only OpenAI supports a fixed seed, so
run-to-run variance across vendors carries that footnote. Model versions
are logged per result row; provider-side model drift over time is a
documented threat to exact reproduction and the reason this instrument is
frozen at v2.4.0.
