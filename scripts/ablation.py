#!/usr/bin/env python3
"""
Ablation runner for the Scope Creep Detector (thesis Chapter 6, §6.5).

Runs the labelled benchmark set through the deployed API under each
ablation condition and writes per-condition metrics: precision, recall,
F1, accuracy, flag rate, grounding rate and evidence-basis distribution.

Conditions
  demo    keyword/heuristic baseline (ablates the LLM, §6.5.1)
  noret   LLM with NO retrieved scope context, top_k=0 (§6.5.2/6.5.3)
  k1      LLM + retrieval, top_k=1
  full    LLM + retrieval, top_k=3   (the reference configuration)
  k5      LLM + retrieval, top_k=5

Usage
  python scripts/ablation.py \
      --base https://scope-creep-web-app.vercel.app \
      --scope "test_data/Scope Document.pdf" \
      --emails test_data/labelled_test_emails.csv \
      --models openai \
      --conditions demo,noret,k1,full,k5 \
      --out ablation_results

The emails CSV needs email_body and label columns (label: yes/no ground
truth — review the labels yourself first; they are YOUR §6.3 protocol).
OpenAI key comes from the server (OPENAI_API_KEY on the deployment) or
--api-key. Comparator models need their server keys configured.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import httpx

BATCH = 8
CONDITIONS = {          # name -> (mode_override, top_k)
    "demo": ("demo", 3),
    "noret": (None, 0),
    "k1": (None, 1),
    "full": (None, 3),
    "k5": (None, 5),
}


def upload_scope(client, base, path):
    with open(path, "rb") as fh:
        r = client.post(f"{base}/api/scope",
                        files={"file": (Path(path).name, fh)})
    r.raise_for_status()
    d = r.json()
    print(f"scope: {d['count']} sections ({d['characters']} chars)")
    return d["chunks"]


def load_emails(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    for r in rows:
        if r.get("label", "").strip().lower() not in ("yes", "no"):
            sys.exit(f"Missing/invalid label for: {r['email_body'][:60]!r}")
    print(f"emails: {len(rows)} labelled "
          f"({sum(r['label'].strip().lower()=='yes' for r in rows)} yes)")
    return rows


def run_condition(client, base, chunks, emails, mode, top_k,
                  api_key, embeddings_cache):
    results = []
    embeddings = embeddings_cache.get("emb") if top_k > 0 else None
    for i in range(0, len(emails), BATCH):
        body = {"scope_chunks": chunks, "mode": mode, "top_k": top_k,
                "emails": [{"index": i + k, "email_body": e["email_body"]}
                           for k, e in enumerate(emails[i:i + BATCH])]}
        if api_key and mode != "demo":
            body["api_key"] = api_key
        if mode != "demo" and top_k > 0:
            if embeddings is not None:
                body["scope_embeddings"] = embeddings
            else:
                body["include_embeddings"] = True
        r = client.post(f"{base}/api/analyze-batch", json=body, timeout=120)
        if r.status_code != 200:
            sys.exit(f"API error {r.status_code}: {r.text[:300]}")
        d = r.json()
        if d.get("scope_embeddings") and embeddings is None:
            embeddings = d["scope_embeddings"]
            embeddings_cache["emb"] = embeddings
        results.extend(d["results"])
        print(f"  {min(i + BATCH, len(emails))}/{len(emails)}", end="\r")
        time.sleep(0.3)
    print()
    return sorted(results, key=lambda x: x["index"])


def metrics(emails, results):
    tp = fp = fn = tn = errors = 0
    flagged = grounded = 0
    basis = {"conflict": 0, "omission": 0, "none": 0}
    for e, r in zip(emails, results):
        truth = e["label"].strip().lower() == "yes"
        pred = r["scope_creep"] == "yes"
        if r["scope_creep"] == "error":
            errors += 1
            continue
        if pred:
            flagged += 1
            if r.get("grounded"):
                grounded += 1
            basis[r.get("evidence_basis", "none")] = \
                basis.get(r.get("evidence_basis", "none"), 0) + 1
        tp += pred and truth
        fp += pred and not truth
        fn += (not pred) and truth
        tn += (not pred) and (not truth)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "errors": errors,
            "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(f1, 3), "accuracy": round(acc, 3),
            "flag_rate": round(flagged / max(len(results), 1), 3),
            "grounding_rate": round(grounded / flagged, 3) if flagged else None,
            "basis_conflict": basis.get("conflict", 0),
            "basis_omission": basis.get("omission", 0),
            "basis_none": basis.get("none", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--scope", required=True)
    ap.add_argument("--emails", required=True)
    ap.add_argument("--models", default="openai",
                    help="comma list: openai,anthropic,gemini")
    ap.add_argument("--conditions", default="demo,noret,k1,full,k5")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--out", default="ablation_results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    # trust_env=False: talk to the API directly, ignoring proxy env vars
    client = httpx.Client(timeout=120, trust_env=False)

    health = client.get(f"{args.base}/api/health").json()
    print(f"target: {args.base} (v{health['version']})")

    chunks = upload_scope(client, args.base, args.scope)
    emails = load_emails(args.emails)

    summary = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        cache = {}
        for cond in [c.strip() for c in args.conditions.split(",") if c.strip()]:
            mode_override, top_k = CONDITIONS[cond]
            mode = mode_override or model
            if cond == "demo" and model != args.models.split(",")[0].strip():
                continue  # demo baseline is model-independent; run once
            tag = f"{cond}" if mode == "demo" else f"{model}_{cond}"
            print(f"\n== condition: {tag} (mode={mode}, top_k={top_k}) ==")
            t0 = time.time()
            results = run_condition(client, args.base, chunks, emails,
                                    mode, top_k, args.api_key, cache)
            m = metrics(emails, results)
            m.update({"condition": tag, "mode": mode, "top_k": top_k,
                      "seconds": round(time.time() - t0, 1),
                      "model_version": next((r.get("model") for r in results
                                             if r.get("model")), "")})
            summary.append(m)
            with open(out / f"rows_{tag}.csv", "w", newline="",
                      encoding="utf-8") as fh:
                cols = ["index", "email_body", "label", "scope_creep",
                        "risk_level", "reference_scope_line",
                        "evidence_basis", "grounded", "grounding_score",
                        "justification", "model", "error"]
                w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                for e, r in zip(emails, results):
                    w.writerow({**r, "label": e["label"]})
            errs = [r.get("error", "") for r in results
                    if r.get("scope_creep") == "error"]
            if errs:
                print(f"  {len(errs)} error(s); first: {errs[0][:200]}")
            print(f"  P={m['precision']} R={m['recall']} F1={m['f1']} "
                  f"grounding={m['grounding_rate']}")

    cols = ["condition", "mode", "top_k", "model_version", "tp", "fp", "fn",
            "tn", "errors", "precision", "recall", "f1", "accuracy",
            "flag_rate", "grounding_rate", "basis_conflict",
            "basis_omission", "basis_none", "seconds"]
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)

    print("\n== SUMMARY ==")
    hdr = f"{'condition':<22}{'P':>7}{'R':>7}{'F1':>7}{'ground':>8}"
    print(hdr + "\n" + "-" * len(hdr))
    for m in summary:
        g = m["grounding_rate"] if m["grounding_rate"] is not None else "-"
        print(f"{m['condition']:<22}{m['precision']:>7}{m['recall']:>7}"
              f"{m['f1']:>7}{g:>8}")
    print(f"\nwritten to {out}/ (summary.csv + per-condition row files)")


if __name__ == "__main__":
    main()
