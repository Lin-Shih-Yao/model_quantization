"""
WikiText-2 Open-Ended Continuation Task (Loading, Reference Metrics & Side-by-Side Prep).
"""

import random
from datasets import load_dataset


def _is_valid_paragraph(text: str, min_words: int) -> bool:
    """Filters out blank lines, Wikipedia headings, and short fragments."""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("=") and stripped.endswith("="):
        return False
    return len(stripped.split()) >= min_words


def load_samples(
    limit: int | None = 100,
    seed: int = 42,
    prefix_words: int = 64,
    ref_words: int = 64,
) -> list[dict]:
    """Loads WikiText-2 test paragraphs split into prefix prompt and reference continuation."""
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    min_words = prefix_words + ref_words

    valid_indices = [
        idx for idx, row in enumerate(ds) if _is_valid_paragraph(row["text"], min_words)
    ]
    if limit is not None and limit > 0 and limit < len(valid_indices):
        rng = random.Random(seed)
        valid_indices = sorted(rng.sample(valid_indices, limit))

    samples = []
    for idx in valid_indices:
        words = ds[idx]["text"].strip().split()
        prefix_text = " ".join(words[:prefix_words])
        ref_text = " ".join(words[prefix_words : prefix_words + ref_words])
        samples.append(
            {
                "id": f"wikitext_{idx}",
                "prompt": (
                    "Continue the following Wikipedia-style passage naturally and coherently. "
                    "Output only the continuation text without repeating the prompt.\n\n"
                    f"{prefix_text}"
                ),
                "raw_prompt": prefix_text,
                "ground_truth": ref_text,
            }
        )
    return samples


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Computes word-level Longest Common Subsequence length in O(len(b)) space."""
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for tok_a in a:
        prev = 0
        for j, tok_b in enumerate(b, start=1):
            temp = dp[j]
            dp[j] = prev + 1 if tok_a == tok_b else max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def _rouge_l_f1(prediction: str, reference: str) -> float:
    pred_toks = prediction.lower().split()
    ref_toks = reference.lower().split()
    if not pred_toks or not ref_toks:
        return 0.0
    lcs = _lcs_length(pred_toks, ref_toks)
    if lcs == 0:
        return 0.0
    prec = lcs / len(pred_toks)
    rec = lcs / len(ref_toks)
    return 2.0 * prec * rec / (prec + rec)


def _distinct_n(text: str, n: int = 2) -> float:
    toks = text.lower().split()
    if len(toks) < n:
        return 0.0
    ngrams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def _has_excessive_garbage(text: str, threshold: float = 0.2) -> bool:
    if not text:
        return False
    bad = sum(1 for ch in text if ord(ch) > 127 or (ord(ch) < 32 and ch not in "\n\t\r"))
    return (bad / len(text)) > threshold


def analyze_records(records: list[dict]) -> dict:
    """Computes reference-based overlap and mutually exclusive outcome buckets over WikiText records."""
    rouge_sum = 0.0
    distinct_sum = 0.0
    short_count = 0
    garbage_count = 0
    repetitive_count = 0
    coherent_count = 0

    for r in records:
        pred = r.get("prediction") or ""
        gold = r.get("ground_truth") or ""
        rouge_sum += _rouge_l_f1(pred, gold)
        d2 = _distinct_n(pred, n=2)
        distinct_sum += d2

        is_short = len(pred.split()) < 5
        is_garbage = _has_excessive_garbage(pred)
        if is_short:
            short_count += 1
        elif is_garbage:
            garbage_count += 1
        elif d2 < 0.5:
            repetitive_count += 1
        else:
            coherent_count += 1

    total = max(len(records), 1)
    counts = {
        "coherent_heuristic": coherent_count,
        "repetitive": repetitive_count,
        "empty_or_short": short_count,
        "garbage": garbage_count,
    }
    rates = {
        "avg_rouge_l_f1": round(rouge_sum / total, 4),
        "avg_distinct_2": round(distinct_sum / total, 4),
        "coherent_heuristic_rate": round(coherent_count / total, 4),
        "repetitive_rate": round(repetitive_count / total, 4),
        "empty_or_short_rate": round(short_count / total, 4),
        "garbage_rate": round(garbage_count / total, 4),
    }
    return {"total": len(records), "counts": counts, "rates": rates}


def score_records(records: list[dict]) -> dict:
    """Computes automatic continuation metrics over WikiText records."""
    analysis = analyze_records(records)
    rates = analysis["rates"]
    return {
        "primary_metric": "rouge_l_f1",
        "primary_value": rates["avg_rouge_l_f1"],
        "secondary_metrics": {
            "distinct_2": rates["avg_distinct_2"],
            "coherent_heuristic_rate": rates["coherent_heuristic_rate"],
            "repetitive_rate": rates["repetitive_rate"],
            "empty_or_short_rate": rates["empty_or_short_rate"],
            "garbage_rate": rates["garbage_rate"],
        },
    }
