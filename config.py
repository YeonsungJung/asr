"""Configuration for Multilingual Voice Router."""
import os
from dataclasses import dataclass, field

@dataclass
class Config:
    # API settings
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Dataset settings
    languages: list = field(default_factory=lambda: ["en", "es", "fr", "ja", "ko"])
    samples_per_language: int = 200
    data_dir: str = "data"
    output_dir: str = "outputs"

    # Model routing settings
    default_model  = "google/gemini-2.5-flash-lite"
    fallback_model = "google/gemini-2.5-flash"

    language_confidence_threshold: float = 0.7

    # Scoring weights
    alpha: float = 0.    # Language accuracy weight
    beta: float = 0.0001  # Cost penalty weight (relative to $50 max budget)

    # Audio settings
    max_audio_duration: int = 15  # seconds
    sample_rate: int = 16000

    # Parallel processing
    max_workers: int = 128  # Parallel API calls
    langid_batch_size: int = 128  # Batch size for LangID inference

# Model pricing (USD per minute of audio, approximate)
# Based on OpenRouter pricing for audio input
MODEL_PRICING = {
    "google/gemini-2.5-flash-lite": 0.00005,  # Cheapest option
    "google/gemini-2.5-flash": 0.0002,        # Better quality
}

# Language-specific model preferences (default routing)
LANGUAGE_MODEL_MAP = {
    "default": "google/gemini-2.5-flash-lite",
}
