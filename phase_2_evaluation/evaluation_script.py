"""
evaluation_script.py
--------------------
Computes BLEU-1 and ROUGE-L scores for all generated responses in
`generated_responses.json` against a set of reference answers defined in
`prompt_templates.json`.

Scores are averaged across all five reference answers per generated response
(multi-reference evaluation), which is standard practice when several valid
reference paraphrases are available.

Usage:
    python evaluation_script.py
    python evaluation_script.py --responses generated_responses.json \
                                --templates prompt_templates.json \
                                --output evaluation_results.json

Inputs:
    generated_responses.json  — 40 generated text responses grouped by strategy
    prompt_templates.json     — contains the list of 5 reference answers

Outputs:
    evaluation_results.json   — per-response BLEU-1 and ROUGE-L scores plus
                                group-level averages
    (stdout)                  — formatted summary table

Dependencies:
    pip install nltk rouge-score
"""

import json
import argparse
import re
import math
from pathlib import Path
from collections import Counter


# ─────────────────────────────────────────────────────────────────────────────
# BLEU-1 implementation (no external tokenizer required)
# ─────────────────────────────────────────────────────────────────────────────

def simple_tokenize(text: str) -> list[str]:
    """
    Lowercase and split on whitespace/punctuation without requiring NLTK punkt.
    Sufficient for BLEU-1 (unigram) evaluation.
    """
    return re.findall(r"\b\w+\b", text.lower())


def bleu1_score(hypothesis: str, references: list[str]) -> float:
    """
    Compute BLEU-1 (unigram BLEU) with multi-reference support and
    brevity penalty.

    Args:
        hypothesis  : the generated text string.
        references  : list of reference text strings.

    Returns:
        BLEU-1 score in [0, 1].
    """
    hyp_tokens = simple_tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0

    # Build a clipped unigram count: for each token in the hypothesis, the
    # maximum count it can contribute is the maximum count across all references.
    hyp_counts = Counter(hyp_tokens)
    max_ref_counts: Counter = Counter()
    for ref in references:
        ref_counts = Counter(simple_tokenize(ref))
        for token, count in ref_counts.items():
            max_ref_counts[token] = max(max_ref_counts[token], count)

    clipped = sum(
        min(count, max_ref_counts.get(token, 0))
        for token, count in hyp_counts.items()
    )
    precision = clipped / len(hyp_tokens)

    # Brevity penalty: penalise hypotheses shorter than the closest reference.
    ref_lengths = [len(simple_tokenize(r)) for r in references]
    closest_ref_len = min(ref_lengths, key=lambda r: abs(r - len(hyp_tokens)))
    if len(hyp_tokens) >= closest_ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - closest_ref_len / len(hyp_tokens))

    return bp * precision


# ─────────────────────────────────────────────────────────────────────────────
# ROUGE-L implementation (longest common subsequence)
# ─────────────────────────────────────────────────────────────────────────────

def lcs_length(x: list, y: list) -> int:
    """Dynamic programming LCS length for two token lists."""
    m, n = len(x), len(y)
    # Space-optimised: only keep two rows
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(curr[j - 1], prev[j])
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


def rouge_l_score(hypothesis: str, references: list[str]) -> float:
    """
    Compute ROUGE-L F1 with multi-reference support.
    Takes the maximum F1 across all references.

    Args:
        hypothesis  : the generated text string.
        references  : list of reference text strings.

    Returns:
        ROUGE-L F1 score in [0, 1].
    """
    hyp_tokens = simple_tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0

    best_f1 = 0.0
    for ref in references:
        ref_tokens = simple_tokenize(ref)
        if not ref_tokens:
            continue
        lcs = lcs_length(hyp_tokens, ref_tokens)
        precision = lcs / len(hyp_tokens)
        recall = lcs / len(ref_tokens)
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)

    return best_f1


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation pipeline
# ─────────────────────────────────────────────────────────────────────────────

def extract_final_answer(text: str) -> str:
    """
    For Chain-of-Thought responses, extract only the FINAL ANSWER section
    if present, to avoid penalising the reasoning preamble with BLEU/ROUGE.
    Falls back to the full text if no section marker is found.
    """
    pattern = r"(?:FINAL ANSWER|final answer)[:\s]*(.*)"
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def score_response(
    text: str,
    references: list[str],
    is_cot: bool = False,
) -> dict[str, float]:
    """
    Compute BLEU-1 and ROUGE-L for a single generated response.

    Args:
        text       : raw generated text.
        references : list of reference answer strings.
        is_cot     : if True, extract only the FINAL ANSWER section first.

    Returns:
        dict with keys 'bleu1' and 'rouge_l'.
    """
    eval_text = extract_final_answer(text) if is_cot else text
    return {
        "bleu1":   round(bleu1_score(eval_text, references), 4),
        "rouge_l": round(rouge_l_score(eval_text, references), 4),
    }


def evaluate_group(
    responses: list[dict],
    references: list[str],
    is_cot: bool = False,
) -> tuple[list[dict], dict[str, float]]:
    """
    Score every response in a group and compute group-level averages.

    Args:
        responses  : list of response dicts with at least a 'text' key.
        references : reference answer strings.
        is_cot     : passed through to score_response.

    Returns:
        (scored_responses, averages) where averages has 'bleu1' and 'rouge_l'.
    """
    scored = []
    for resp in responses:
        scores = score_response(resp["text"], references, is_cot=is_cot)
        scored.append({**resp, **scores})

    avg_bleu1   = sum(r["bleu1"]   for r in scored) / len(scored)
    avg_rouge_l = sum(r["rouge_l"] for r in scored) / len(scored)

    averages = {
        "bleu1":   round(avg_bleu1,   4),
        "rouge_l": round(avg_rouge_l, 4),
        "n":       len(scored),
    }
    return scored, averages


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(
    responses_path: str = "generated_responses.json",
    templates_path: str = "prompt_templates.json",
    output_path:    str = "evaluation_results.json",
) -> None:
    """
    Load inputs, score all 40 responses, print a summary table, and write
    detailed results to JSON.

    Args:
        responses_path : path to generated_responses.json.
        templates_path : path to prompt_templates.json (contains references).
        output_path    : path where evaluation_results.json will be written.
    """
    print("=" * 65)
    print("  Phase 2 Evaluation — BLEU-1 and ROUGE-L Scoring")
    print("=" * 65)

    # ── Load inputs ───────────────────────────────────────────────────────
    responses  = json.loads(Path(responses_path).read_text(encoding="utf-8"))
    templates  = json.loads(Path(templates_path).read_text(encoding="utf-8"))

    references = [r["text"] for r in templates["reference_answers"]]
    print(f"\n  References      : {len(references)}")
    print(f"  Metric 1        : BLEU-1 (unigram, multi-reference, with brevity penalty)")
    print(f"  Metric 2        : ROUGE-L (LCS F1, best-of-references)")
    print(f"  CoT evaluation  : FINAL ANSWER section extracted before scoring")

    # ── Score each group ──────────────────────────────────────────────────
    groups = {
        "zero_shot":         (responses.get("zero_shot",         []), False),
        "few_shot":          (responses.get("few_shot",          []), False),
        "chain_of_thought":  (responses.get("chain_of_thought",  []), True),
        "cot_low_temp":      (responses.get("cot_low_temp",      []), True),
        "cot_high_temp":     (responses.get("cot_high_temp",     []), True),
    }

    results = {}
    for group_name, (group_responses, is_cot) in groups.items():
        if not group_responses:
            print(f"  ⚠ No responses found for group '{group_name}', skipping.")
            continue
        scored, averages = evaluate_group(group_responses, references, is_cot=is_cot)
        results[group_name] = {
            "responses": scored,
            "averages":  averages,
        }

    # ── Print summary table ───────────────────────────────────────────────
    labels = {
        "zero_shot":        "Zero-Shot      (temp=0.7, n=10)",
        "few_shot":         "Few-Shot       (temp=0.7, n=10)",
        "chain_of_thought": "Chain-of-Thought (temp=0.7, n=10)",
        "cot_low_temp":     "CoT Low-Temp   (temp=0.2, n=5) ",
        "cot_high_temp":    "CoT High-Temp  (temp=0.9, n=5) ",
    }

    print(f"\n  {'Strategy':<42} {'BLEU-1':>8} {'ROUGE-L':>9}")
    print("  " + "-" * 62)
    for key, label in labels.items():
        if key in results:
            avg = results[key]["averages"]
            print(f"  {label:<42} {avg['bleu1']:>8.4f} {avg['rouge_l']:>9.4f}")

    # Best group
    sorted_by_rouge = sorted(
        [(k, results[k]["averages"]["rouge_l"]) for k in results],
        key=lambda x: x[1], reverse=True
    )
    best_group = sorted_by_rouge[0][0]
    print(f"\n  Best strategy by ROUGE-L: {best_group} "
          f"({results[best_group]['averages']['rouge_l']:.4f})")

    # Temperature comparison
    if "cot_low_temp" in results and "cot_high_temp" in results:
        lt = results["cot_low_temp"]["averages"]["rouge_l"]
        ht = results["cot_high_temp"]["averages"]["rouge_l"]
        winner = "Low-Temp" if lt >= ht else "High-Temp"
        print(f"  Temperature winner (ROUGE-L): {winner} "
              f"(low={lt:.4f}, high={ht:.4f})")

    # ── Write detailed JSON output ────────────────────────────────────────
    output = {
        "metadata": {
            "references_used": len(references),
            "metrics": ["BLEU-1", "ROUGE-L"],
            "cot_extraction": "FINAL ANSWER section extracted before scoring",
        },
        "group_averages": {k: v["averages"] for k, v in results.items()},
        "per_response_scores": {k: v["responses"] for k, v in results.items()},
    }
    Path(output_path).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n  Detailed results written → {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate generated responses with BLEU-1 and ROUGE-L.")
    parser.add_argument("--responses", default="generated_responses.json")
    parser.add_argument("--templates", default="prompt_templates.json")
    parser.add_argument("--output",    default="evaluation_results.json")
    args = parser.parse_args()
    main(args.responses, args.templates, args.output)
