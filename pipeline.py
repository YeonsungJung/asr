#!/usr/bin/env python3
"""
Multilingual Voice Router - ASR Pipeline with Score-Maximization

Score = (1 - ErrorRate) - β * Cost
- ErrorRate: WER for en/es/fr, CER for ja/ko (CJK tokenization issue)
- β = 0.0001: Cost penalty (relative to $50 max budget)
- LangAcc: Reported separately (not in score - LangID model is fixed)
"""
import json
import random
import math
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import soundfile as sf
from tqdm import tqdm
from jiwer import wer, cer

from config import Config, MODEL_PRICING
from language_id import create_language_identifier
from transcriber import create_transcriber
from evaluator import TextNormalizer

# =============================================================================
# Constants
# =============================================================================
DATA_DIR = Path("data")
LANGUAGES = ["en", "es", "fr", "ja", "ko"]
CER_LANGUAGES = {"ja", "ko"}
WER_LANGUAGES = {"en", "es", "fr"}
MAX_BUDGET_USD = 50.0


# =============================================================================
# Data Loading
# =============================================================================
def load_samples():
    with open(DATA_DIR / "metadata.json", "r", encoding="utf-8") as f:
        return json.load(f).get("samples", [])


def split_samples(samples, test_ratio=0.2):
    by_lang = defaultdict(list)
    for s in samples:
        by_lang[s["language"]].append(s)

    train, test = [], []
    for lang_samples in by_lang.values():
        random.shuffle(lang_samples)
        idx = int(len(lang_samples) * (1 - test_ratio))
        train.extend(lang_samples[:idx])
        test.extend(lang_samples[idx:])

    random.shuffle(train)
    random.shuffle(test)
    return train, test


# =============================================================================
# Standardized Output Format
# =============================================================================
@dataclass
class TranscriptResult:
    id: str
    dataset: str
    audio_path: str
    lang_pred: str
    lang_conf: float
    transcript_raw: str
    transcript_normalized: str
    model_chosen: str
    prompt_template_id: str
    usage: dict
    estimated_cost_usd: float
    latency_ms: float
    lang_true: str = ""
    reference: str = ""
    wer_score: float = 0.0
    cer_score: float = 0.0


# =============================================================================
# UCB1 Bandit
# =============================================================================
class UCBBandit:
    def __init__(self, n_arms):
        self.n = n_arms
        self.counts = [0] * n_arms
        self.values = [0.0] * n_arms
        self.total = 0

    def select(self, explore=True):
        self.total += 1
        for i in range(self.n):
            if self.counts[i] == 0:
                return i
        if not explore:
            return max(range(self.n), key=lambda i: self.values[i])
        ucb = [self.values[i] + math.sqrt(2 * math.log(self.total) / self.counts[i])
               for i in range(self.n)]
        return max(range(self.n), key=lambda i: ucb[i])

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

    def best(self):
        if max(self.counts) == 0:
            return 0
        return max(range(self.n), key=lambda i: self.values[i] if self.counts[i] > 0 else -1)


# =============================================================================
# Per-Language Optimizer
# =============================================================================
class LanguageOptimizer:
    PROMPTS = {
        "en": ["Transcribe this English audio with proper punctuation.",
               "Please transcribe the English speech verbatim.",
               "Convert this English audio to text precisely."],
        "es": ["Transcribe este audio en español con puntuación.",
               "Por favor, transcribe el audio en español.",
               "Convierte este audio español a texto."],
        "fr": ["Transcris cet audio en français avec ponctuation.",
               "Veuillez transcrire l'audio français.",
               "Convertis cet audio français en texte."],
        "ja": ["この音声を正確に文字起こししてください。",
               "日本語音声を文字に起こしてください。",
               "この音声をテキストに変換してください。"],
        "ko": ["이 오디오를 정확하게 받아쓰기하세요.",
               "한국어 음성을 텍스트로 변환하세요.",
               "이 음성을 받아쓰기해 주세요."],
    }
    THRESHOLDS = [round(i * 0.05, 2) for i in range(1, 20)]

    def __init__(self, lang):
        self.lang = lang
        self.prompts = self.PROMPTS.get(lang, self.PROMPTS["en"])
        self.prompt_bandit = UCBBandit(len(self.prompts))
        self.threshold_scores = defaultdict(list)
        self.threshold = 0.7

    def select(self, explore=True):
        idx = self.prompt_bandit.select(explore)
        return self.prompts[idx], idx

    def update(self, prompt_idx, score, threshold):
        self.prompt_bandit.update(prompt_idx, score)
        self.threshold_scores[threshold].append(score)

    def update_threshold(self):
        best, best_avg = 0.7, -float("inf")
        for t, scores in self.threshold_scores.items():
            if scores and sum(scores)/len(scores) > best_avg:
                best_avg = sum(scores)/len(scores)
                best = t
        self.threshold = best

    def best_config(self):
        return {"prompt": self.prompts[self.prompt_bandit.best()],
                "prompt_idx": self.prompt_bandit.best(),
                "threshold": self.threshold}


# =============================================================================
# Self-Consistency Reranker
# =============================================================================
class SelfConsistencyReranker:
    def __init__(self, transcriber):
        self.transcriber = transcriber

    def rerank(self, audio_path, model, prompts, lang, k=3):
        candidates = []
        for i in range(min(k, len(prompts))):
            try:
                r = self.transcriber.transcribe(audio_path, model, prompts[i], lang)
                candidates.append({"text": r.get("transcript_raw", ""), "idx": i})
            except:
                pass

        if len(candidates) <= 1:
            return candidates[0] if candidates else {"text": "", "idx": 0}

        scores = []
        for i, c in enumerate(candidates):
            overlap = sum(self._overlap(c["text"], o["text"]) for j, o in enumerate(candidates) if i != j)
            scores.append(overlap / (len(candidates) - 1))
        return candidates[max(range(len(candidates)), key=lambda i: scores[i])]

    def _overlap(self, a, b):
        if not a or not b:
            return 0
        sa, sb = set(a.lower()), set(b.lower())
        return len(sa & sb) / len(sa | sb) if sa | sb else 0


# =============================================================================
# Inference
# =============================================================================
def run_inference(samples, config, optimizers, explore=True, use_sc=False):
    if not config.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")

    lang_id = create_language_identifier()
    normalizer = TextNormalizer()

    # Phase 1: Language ID (batch processing for speed)
    print("Loading audio...")
    audio_data = []
    valid_samples = []
    for sample in tqdm(samples, desc="Load"):
        try:
            audio, sr = sf.read(sample["audio_path"])
            audio_data.append(audio)
            valid_samples.append(sample)
        except Exception as e:
            print(f"Load error {sample['id']}: {e}")

    print("Running LangID batch inference...")
    lang_results = lang_id.identify_batch(audio_data, batch_size=config.langid_batch_size)

    prepared = []
    for sample, (lang_pred, lang_conf) in zip(valid_samples, lang_results):
        opt = optimizers.get(lang_pred, optimizers.get("en"))
        prompt, prompt_idx = opt.select(explore)
        model = config.fallback_model if lang_conf < opt.threshold else config.default_model
        prepared.append({
            "sample": sample, "lang_pred": lang_pred, "lang_conf": lang_conf,
            "model": model, "prompt": prompt, "prompt_idx": prompt_idx,
            "prompts": opt.prompts
        })

    # Phase 2: Transcription (parallel - API calls)
    def transcribe_one(item, transcriber, use_sc):
        sample = item["sample"]
        try:
            if use_sc and random.random() < 0.15:
                sc = SelfConsistencyReranker(transcriber)
                sc_result = sc.rerank(sample["audio_path"], item["model"], item["prompts"], item["lang_pred"], k=3)
                transcript, prompt_idx = sc_result["text"], sc_result["idx"]
            else:
                result = transcriber.transcribe(sample["audio_path"], item["model"], item["prompt"], item["lang_pred"])
                transcript = result.get("transcript_raw", "")
                prompt_idx = item["prompt_idx"]

            duration = sample.get("duration", 10)
            cost = MODEL_PRICING.get(item["model"], 0.0001) * (duration / 60)

            return TranscriptResult(
                id=sample["id"], dataset="common_voice", audio_path=sample["audio_path"],
                lang_pred=item["lang_pred"], lang_conf=item["lang_conf"],
                transcript_raw=transcript,
                transcript_normalized=normalizer.normalize(transcript, item["lang_pred"]),
                model_chosen=item["model"], prompt_template_id=f"{item['lang_pred']}_{prompt_idx}",
                usage={}, estimated_cost_usd=cost, latency_ms=0,
                lang_true=sample["language"], reference=sample["reference"],
            )
        except Exception as e:
            print(f"Transcribe error {sample['id']}: {e}")
            return None

    results = []
    transcriber = create_transcriber(config.openrouter_api_key)

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = {executor.submit(transcribe_one, item, transcriber, use_sc): item for item in prepared}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Transcribe"):
            result = future.result()
            if result:
                results.append(result)

    transcriber.close()
    return results


# =============================================================================
# Metrics
# =============================================================================
def compute_metrics(results, config, optimizers=None):
    """Compute metrics. LangAcc reported separately (not in score - LangID model is fixed)."""
    normalizer = TextNormalizer()
    total_cost, lang_correct, error_sum = 0, 0, 0
    by_lang = defaultdict(lambda: {"wer": [], "cer": [], "error": [], "count": 0})

    for r in results:
        ref = normalizer.normalize(r.reference, r.lang_true)
        hyp = normalizer.normalize(r.transcript_raw, r.lang_pred)

        try:
            r.wer_score = wer(ref, hyp) if ref and hyp else 1.0
            r.cer_score = cer(ref, hyp) if ref and hyp else 1.0
        except:
            r.wer_score, r.cer_score = 1.0, 1.0

        primary_error = r.cer_score if r.lang_true in CER_LANGUAGES else r.wer_score
        error_sum += primary_error
        total_cost += r.estimated_cost_usd
        if r.lang_true == r.lang_pred:
            lang_correct += 1

        by_lang[r.lang_true]["wer"].append(r.wer_score)
        by_lang[r.lang_true]["cer"].append(r.cer_score)
        by_lang[r.lang_true]["error"].append(primary_error)
        by_lang[r.lang_true]["count"] += 1

        # Bandit update: exclude LangAcc during training (LangID model is fixed)
        if optimizers and r.lang_pred in optimizers:
            opt = optimizers[r.lang_pred]
            err = r.cer_score if r.lang_pred in CER_LANGUAGES else r.wer_score
            score = (1 - err) - config.beta * (r.estimated_cost_usd / 0.01)
            prompt_idx = int(r.prompt_template_id.split("_")[-1]) if "_" in r.prompt_template_id else 0
            opt.update(prompt_idx, score, opt.threshold)

    n = len(results)
    avg_error = error_sum / n if n else 1
    lang_acc = lang_correct / n if n else 0
    cost_ratio = min(total_cost / MAX_BUDGET_USD, 1.0)

    # Score excludes LangAcc (LangID model is fixed, not optimizable)
    final_score = (1 - avg_error) - config.beta * cost_ratio

    for lang, data in by_lang.items():
        data["avg_wer"] = sum(data["wer"]) / len(data["wer"]) if data["wer"] else 1
        data["avg_cer"] = sum(data["cer"]) / len(data["cer"]) if data["cer"] else 1
        data["avg_error"] = sum(data["error"]) / len(data["error"]) if data["error"] else 1
        data["metric"] = "CER" if lang in CER_LANGUAGES else "WER"

    return {
        "total_samples": n, "avg_error": avg_error,
        "avg_wer": sum(by_lang[l]["avg_wer"] for l in WER_LANGUAGES if l in by_lang) / len(WER_LANGUAGES),
        "avg_cer": sum(by_lang[l]["avg_cer"] for l in CER_LANGUAGES if l in by_lang) / len(CER_LANGUAGES),
        "lang_accuracy": lang_acc, "total_cost_usd": total_cost,
        "final_score": final_score, "by_language": dict(by_lang)
    }


def save_results(results, metrics, output_dir, prefix="eval"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / f"{prefix}_clips.json", "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
    with open(output_dir / f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved to {output_dir}/{prefix}_*.json")


# =============================================================================
# Report Generation
# =============================================================================
def generate_report(config, optimizers, history, final_metrics):
    report = {
        "generated_at": datetime.now().isoformat(),
        "1_architecture_workflow": {
            "description": "Agentic loop for ASR optimization",
            "steps": [
                "1. Load audio → 2. Language ID (SpeechBrain) → 3. Confidence check",
                "4. Prompt selection (UCB1) → 5. Transcription (OpenRouter)",
                "6. Scoring → 7. Update bandit/threshold → 8. Self-consistency (optional)"
            ],
            "models": {"default": config.default_model, "fallback": config.fallback_model}
        },
        "2_routing_policy": {
            "rules": [
                "conf < threshold → fallback_model, else → default_model",
                "UCB1 bandit selects best prompt per language",
                "Each language has independent threshold"
            ],
            "learned_configs": {lang: opt.best_config() for lang, opt in optimizers.items()}
        },
        "3_evaluation_protocol": {
            "splits": "80% train / 20% test (stratified)",
            "metrics": {"en/es/fr": "WER", "ja/ko": "CER"},
            "score_formula": f"(1 - ErrorRate) - {config.beta}*(Cost/${MAX_BUDGET_USD})",
            "note": "LangAcc reported separately (not in score - LangID model is fixed)"
        },
        "4_optimization_history": history[-5:] if len(history) >= 5 else history,
        "5_final_results": final_metrics
    }

    report_path = Path(config.output_dir) / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"Report: {report_path}")
    return report


# =============================================================================
# Main Pipeline
# =============================================================================
def run(iterations=10):
    config = Config()

    print("=" * 60)
    print("MULTILINGUAL VOICE ROUTER")
    print("=" * 60)
    print(f"Score = (1 - ErrorRate) - {config.beta}*CostRatio")
    print(f"  ErrorRate: WER(en/es/fr), CER(ja/ko)\n")

    samples = load_samples()
    train, test = split_samples(samples)
    print(f"Data: {len(train)} train, {len(test)} test\n")

    optimizers = {lang: LanguageOptimizer(lang) for lang in LANGUAGES}
    history = []
    best_score = -float("inf")
    total_cost = 0.0

    # Training loop
    print("OPTIMIZATION")
    print("-" * 60)
    for i in range(iterations):
        for lang, opt in optimizers.items():
            opt.threshold = LanguageOptimizer.THRESHOLDS[(i + hash(lang)) % len(LanguageOptimizer.THRESHOLDS)]

        results = run_inference(train, config, optimizers, explore=True, use_sc=(i % 3 == 0))
        if not results:
            continue

        metrics = compute_metrics(results, config, optimizers)
        for opt in optimizers.values():
            opt.update_threshold()

        score = metrics["final_score"]
        iter_cost = metrics["total_cost_usd"]
        total_cost += iter_cost

        history.append({
            "iter": i+1, "score": score, "error": metrics["avg_error"],
            "wer": metrics["avg_wer"], "cer": metrics["avg_cer"],
            "lang_acc": metrics["lang_accuracy"],
            "iter_cost": iter_cost, "total_cost": total_cost,
            "thresholds": {l: opt.threshold for l, opt in optimizers.items()}
        })

        marker = " ★" if score > best_score else ""
        print(f"[{i+1}/{iterations}] Score={score:.4f} Error={metrics['avg_error']:.4f} "
              f"(LangAcc={metrics['lang_accuracy']:.4f}) Total=${total_cost:.4f}{marker}")
        best_score = max(best_score, score)

    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    results = run_inference(test, config, optimizers, explore=False)
    metrics = compute_metrics(results, config)
    total_cost += metrics["total_cost_usd"]
    save_results(results, metrics, config.output_dir, "final")
    generate_report(config, optimizers, history, metrics)

    print(f"\nFinal Score: {metrics['final_score']:.4f}")
    print(f"Error: {metrics['avg_error']:.4f} (WER={metrics['avg_wer']:.4f}, CER={metrics['avg_cer']:.4f})")
    print(f"LangAcc: {metrics['lang_accuracy']:.4f}")
    print(f"Total Cost: ${total_cost:.4f}")

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", "-n", type=int, default=10)
    args = parser.parse_args()
    run(args.iterations)
