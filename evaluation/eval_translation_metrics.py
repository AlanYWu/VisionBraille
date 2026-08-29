"""
Translation quality metrics: chrF++, CER, TER.

Reads generated_predictions.jsonl (same format as eval_bleu_predict.py),
computes corpus-level and per-sample chrF++, CER, and TER scores, and
merges results into predictions_score.json.

Dependencies:
    pip install sacrebleu jiwer

Usage (standalone):
    python evaluation/eval_translation_metrics.py <predictions_jsonl>

Usage (from run_testing.sh):
    Called automatically after eval_bleu_predict.py for translation tests.
"""

import json
import os
import sys
import time

import fire
from sacrebleu.metrics import CHRF, TER as SacreTER
from jiwer import cer as compute_cer


def extract_cn(text: str) -> str:
    """Keep only the part after '对应的中文内容是:\\n'.
    Falls back to the whole string if the tag is missing.
    Same logic as eval_bleu_predict.py.
    """
    return text.lower().split("对应的中文内容是:\n")[-1].strip()


def compute_metrics_sample(ref_text: str, hyp_text: str, chrf_scorer, ter_scorer):
    """Compute chrF++, CER, TER for a single sample."""
    # Handle empty predictions
    if not hyp_text:
        return {"chrf++": 0.0, "cer": 100.0, "ter": 100.0}

    # chrF++ (sacrebleu expects lists)
    chrf_score = chrf_scorer.sentence_score(hyp_text, [ref_text]).score

    # CER (jiwer)
    cer_score = compute_cer(ref_text, hyp_text) * 100  # convert to percentage

    # TER (sacrebleu)
    ter_score = ter_scorer.sentence_score(hyp_text, [ref_text]).score

    return {
        "chrf++": round(chrf_score, 4),
        "cer": round(cer_score, 4),
        "ter": round(ter_score, 4),
    }


def main(filename: str):
    start_time = time.time()

    # Initialize scorers
    chrf_scorer = CHRF(word_order=2)  # word_order=2 makes it chrF++
    ter_scorer = SacreTER()

    # Read predictions
    samples = []
    refs = []
    hyps = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            ref_text = extract_cn(sample["label"])
            hyp_text = extract_cn(sample["predict"])
            samples.append(sample)
            refs.append(ref_text)
            hyps.append(hyp_text)

    if not samples:
        print("No samples found in predictions file.")
        return

    # Compute per-sample scores
    per_sample_scores = []
    for ref, hyp in zip(refs, hyps):
        scores = compute_metrics_sample(ref, hyp, chrf_scorer, ter_scorer)
        per_sample_scores.append(scores)

    # Compute corpus-level scores
    corpus_chrf = chrf_scorer.corpus_score(hyps, [refs]).score
    corpus_ter = ter_scorer.corpus_score(hyps, [refs]).score

    # Corpus-level CER: total edit distance / total reference length.
    # jiwer.cer with list inputs aggregates this way — robust to outliers
    # (runaway generations with short refs) unlike mean of per-sample CERs.
    corpus_cer = compute_cer(refs, hyps) * 100

    corpus_scores = {
        "chrf++": round(corpus_chrf, 4),
        "cer": round(corpus_cer, 4),
        "ter": round(corpus_ter, 4),
    }

    # Print results
    for metric, value in corpus_scores.items():
        print(f"{metric}: {value:.4f}")

    # Save per-sample detailed results
    output_dir = os.path.dirname(filename)
    detailed_path = os.path.join(output_dir, "detailed_translation_metrics.json")
    detailed_records = []
    for sample, scores in zip(samples, per_sample_scores):
        record = {
            "label": sample["label"],
            "predict": sample["predict"],
        }
        record.update(scores)
        detailed_records.append(record)

    with open(detailed_path, "w", encoding="utf-8") as f:
        json.dump(detailed_records, f, ensure_ascii=False, indent=2)

    # Merge corpus-level scores into predictions_score.json
    score_file = os.path.join(output_dir, "predictions_score.json")
    existing_scores = {}
    if os.path.exists(score_file):
        try:
            with open(score_file, "r", encoding="utf-8") as f:
                existing_scores = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass

    existing_scores.update(corpus_scores)
    with open(score_file, "w", encoding="utf-8") as f:
        json.dump(existing_scores, f, indent=4)

    print(f"\nDone in {time.time() - start_time:.3f}s.")
    print(f"Corpus scores merged into {score_file}")
    print(f"Per-sample scores saved to {detailed_path}")


if __name__ == "__main__":
    fire.Fire(main)
