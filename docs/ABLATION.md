# Ablation Evaluation (thesis §6.5)

Attribute performance to components by switching one off at a time and
measuring against the labelled benchmark.

## Conditions

| Condition | What is removed | What it tests | Thesis § |
|---|---|---|---|
| `demo` | the LLM (keyword/heuristic baseline) | is an LLM needed at all? | 6.5.1 |
| `noret` | retrieval (top_k = 0, no scope context) | does RAG grounding contribute? | 6.5.2–6.5.3 |
| `k1` | two of three retrieved fragments | sensitivity to retrieval depth | 6.5.3 |
| `full` | nothing — reference configuration | baseline for comparison | 6.1 |
| `k5` | nothing; adds two fragments | does more context help or dilute? | 6.5.3 |

Retrieval embeddings are identical (OpenAI) in every live condition and
model, so differences isolate the ablated component.

## Ground truth

`test_data/labelled_test_emails.csv` holds 30 emails (25 from the sample
project + 5 clearly in-scope additions to strengthen the negative class)
with a `label` column (yes/no). **Review and, where needed, correct these
labels before quoting results — the labelling protocol (§6.3) is the
researcher's, and inter-rater checks apply.** PM review exports
(pm_verdict) are a second source of ground truth.

## Running

```bash
python scripts/ablation.py \
    --base https://scope-creep-web-app.vercel.app \
    --scope "test_data/Scope Document.pdf" \
    --emails test_data/labelled_test_emails.csv \
    --models openai,anthropic,gemini \
    --conditions demo,noret,k1,full,k5 \
    --out ablation_results
```

Outputs `ablation_results/summary.csv` (one row per condition: precision,
recall, F1, accuracy, flag rate, grounding rate, evidence-basis counts,
model version, runtime) plus per-condition row files for error analysis.
The demo baseline runs once (model-independent). Costs: each live
condition sends every email once; k>0 conditions reuse one set of
embeddings per model.

## Reading the results

The architectural claim is supported if `full` beats `noret` on grounding
rate (it must — noret has nothing to cite) AND on precision/F1; if noret
matches full on F1, grounding earns its keep only via evidence quality,
which is itself a defensible finding (report both). `demo` calibrates how
much of the task is solvable without any AI. k1/k5 versus full justifies
the §5.4 top-3 choice. Note run-to-run variance caveats: only OpenAI
supports a seed.
