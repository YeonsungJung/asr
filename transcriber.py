"""OpenRouter ASR transcription module."""
import base64
import time
import httpx
import soundfile as sf
from pathlib import Path
from io import BytesIO

class OpenRouterTranscriber:
    """Transcribe audio using OpenRouter API."""

    def __init__(self, api_key: str, base_url: str = "https://openrouter.ai/api/v1"):
        self.api_key = api_key
        self.base_url = base_url
        self.client = httpx.Client(timeout=60.0)

    def transcribe(self, audio_path: str, model: str, prompt_template: str = None,
                   language_hint: str = None) -> dict:
        """
        Transcribe audio file using OpenRouter.
        Returns dict with transcript and metadata.
        """
        start_time = time.time()

        # Load and encode audio
        audio_b64, duration = self._encode_audio(audio_path)

        # Build prompt
        if prompt_template:
            prompt = prompt_template.format(language=language_hint or "unknown")
        else:
            prompt = self._default_prompt(language_hint)

        # Make API request
        response = self._call_api(model, audio_b64, prompt)
        latency = (time.time() - start_time) * 1000

        # Parse response
        transcript = response.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = response.get("usage", {})

        return {
            "transcript_raw": transcript,
            "model_used": model,
            "usage": usage,
            "latency_ms": latency,
            "duration_sec": duration,
            "prompt_template": prompt_template or "default"
        }

    def _encode_audio(self, audio_path: str) -> tuple:
        """Encode audio file to base64."""
        data, sr = sf.read(audio_path)
        duration = len(data) / sr

        # Convert to WAV bytes
        buffer = BytesIO()
        sf.write(buffer, data, sr, format="WAV")
        audio_bytes = buffer.getvalue()
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        return audio_b64, duration

    def _default_prompt(self, language: str = None) -> str:
        """Generate default transcription prompt."""
        lang_hint = f" The audio is in {language}." if language else ""
        return f"Transcribe this audio accurately.{lang_hint} Include proper punctuation and capitalization."

    def _call_api(self, model: str, audio_b64: str, prompt: str) -> dict:
        """Make OpenRouter API call."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_b64, "format": "wav"}
                    }
                ]
            }]
        }

        resp = self.client.post(f"{self.base_url}/chat/completions",
                                headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()

    def close(self):
        self.client.close()


def create_transcriber(api_key: str) -> OpenRouterTranscriber:
    """Factory function for transcriber."""
    return OpenRouterTranscriber(api_key)
