"""Evaluation harness for ASR system."""
import json
import csv
import re
import unicodedata
from pathlib import Path
from dataclasses import dataclass, asdict
from jiwer import wer, cer


class TextNormalizer:
    """Simple text normalizer for WER calculation."""

    def normalize(self, text: str, lang: str = "en") -> str:
        """Basic text normalization."""
        if not text:
            return ""
        # Unicode normalization
        text = unicodedata.normalize("NFKC", text)
        # Lowercase
        text = text.lower()
        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def normalize_for_wer(self, text: str, lang: str = "en") -> str:
        """Normalize text for WER calculation."""
        return self.normalize(text, lang)


@dataclass
class EvalResult:
    """Single evaluation result."""
    id: str
    dataset: str
    audio_path: str
    lang_true: str
    lang_pred: str
    lang_conf: float
    transcript_raw: str
    transcript_normalized: str
    reference: str
    reference_normalized: str
    model_chosen: str
    prompt_template_id: str
    wer_score: float
    cer_score: float
    latency_ms: float
    estimated_cost_usd: float
    lang_correct: bool
    usage: str  # Token usage info from API (JSON string)


class Evaluator:
    """Evaluate ASR system performance."""

    def __init__(self, config):
        self.config = config
        self.normalizer = TextNormalizer()
        self.results = []

    def evaluate_sample(self, sample: dict, prediction: dict) -> EvalResult:
        """Evaluate single sample."""
        # Normalize texts for comparison
        lang = sample["language"]
        ref_norm = self.normalizer.normalize_for_wer(sample["reference"], lang)
        hyp_norm = self.normalizer.normalize_for_wer(prediction["transcript_raw"], lang)

        # Calculate metrics
        wer_score = wer(ref_norm, hyp_norm) if ref_norm and hyp_norm else 1.0
        cer_score = cer(ref_norm, hyp_norm) if ref_norm and hyp_norm else 1.0

        # Estimate cost
        duration_min = sample.get("duration", 10) / 60
        cost = prediction.get("cost_per_min", 0.01) * duration_min

        # Convert usage dict to JSON string for CSV storage
        usage = prediction.get("usage", {})
        usage_str = json.dumps(usage) if usage else "{}"

        result = EvalResult(
            id=sample["id"],
            dataset="common_voice",
            audio_path=sample["audio_path"],
            lang_true=sample["language"],
            lang_pred=prediction.get("lang_pred", ""),
            lang_conf=prediction.get("lang_conf", 0),
            transcript_raw=prediction["transcript_raw"],
            transcript_normalized=self.normalizer.normalize(prediction["transcript_raw"], lang),
            reference=sample["reference"],
            reference_normalized=ref_norm,
            model_chosen=prediction["model_used"],
            prompt_template_id=prediction.get("prompt_template", "default"),
            wer_score=wer_score,
            cer_score=cer_score,
            latency_ms=prediction.get("latency_ms", 0),
            estimated_cost_usd=cost,
            lang_correct=(sample["language"] == prediction.get("lang_pred", "")),
            usage=usage_str
        )

        self.results.append(result)
        return result

    def compute_metrics(self) -> dict:
        """Compute aggregate metrics."""
        if not self.results:
            return {}

        total = len(self.results)
        lang_correct = sum(1 for r in self.results if r.lang_correct)
        total_cost = sum(r.estimated_cost_usd for r in self.results)

        # Per-language metrics
        by_language = {}
        for r in self.results:
            lang = r.lang_true
            if lang not in by_language:
                by_language[lang] = {"wer": [], "cer": [], "count": 0}
            by_language[lang]["wer"].append(r.wer_score)
            by_language[lang]["cer"].append(r.cer_score)
            by_language[lang]["count"] += 1

        # Calculate averages
        avg_wer = sum(r.wer_score for r in self.results) / total
        avg_cer = sum(r.cer_score for r in self.results) / total
        lang_acc = lang_correct / total

        for lang, data in by_language.items():
            data["avg_wer"] = sum(data["wer"]) / len(data["wer"])
            data["avg_cer"] = sum(data["cer"]) / len(data["cer"])

        # Compute final score
        score = self._compute_score(avg_wer, lang_acc, total_cost)

        return {
            "total_samples": total,
            "avg_wer": avg_wer,
            "avg_cer": avg_cer,
            "lang_accuracy": lang_acc,
            "total_cost_usd": total_cost,
            "final_score": score,
            "by_language": by_language
        }

    def _compute_score(self, wer: float, lang_acc: float, cost: float) -> float:
        """Compute final score: (1-WER) + α*LangAcc - β*Cost."""
        alpha = self.config.alpha
        beta = self.config.beta
        return (1 - wer) + alpha * lang_acc - beta * (cost / 0.01)

    def save_results(self, output_dir: str, prefix: str = "eval"):
        """Save results to CSV and JSON."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Save detailed results to CSV
        csv_path = Path(output_dir) / f"{prefix}_results.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            if self.results:
                writer = csv.DictWriter(f, fieldnames=asdict(self.results[0]).keys())
                writer.writeheader()
                for r in self.results:
                    writer.writerow(asdict(r))

        # Save summary to JSON
        metrics = self.compute_metrics()
        json_path = Path(output_dir) / f"{prefix}_summary.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        print(f"Results saved to {csv_path} and {json_path}")
        return metrics


def create_evaluator(config) -> Evaluator:
    """Factory function for evaluator."""
    return Evaluator(config)
