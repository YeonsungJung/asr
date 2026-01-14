"""Language identification module with multi-GPU support."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Lazy imports for optional dependencies
_torch = None
_classifiers = {}  # device -> classifier


def _load_speechbrain(device_id=None):
    """Lazy load SpeechBrain model with multi-GPU support."""
    global _torch, _classifiers

    if _torch is None:
        import torch
        # Patch for torchaudio compatibility
        import torchaudio
        if not hasattr(torchaudio, 'list_audio_backends'):
            torchaudio.list_audio_backends = lambda: ['soundfile']
        _torch = torch

    torch = _torch

    # Determine device
    if device_id is not None and torch.cuda.is_available():
        device = f"cuda:{device_id}"
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        device = "cpu"

    # Load model for this device if not already loaded
    if device not in _classifiers:
        from speechbrain.inference.classifiers import EncoderClassifier
        _classifiers[device] = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa",
            savedir=f"models/lang_id_{device.replace(':', '_')}",
            run_opts={"device": device}
        )
        print(f"LangID model loaded on {device}")

    return torch, _classifiers[device], device


def get_num_gpus():
    """Get number of available GPUs."""
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except:
        return 0


class LanguageIdentifier:
    """Identify spoken language from audio using SpeechBrain (multi-GPU)."""

    def __init__(self):
        self.lang_map = {
            "en": "en", "es": "es", "fr": "fr", "ja": "ja", "ko": "ko",
            "English": "en", "Spanish": "es", "French": "fr",
            "Japanese": "ja", "Korean": "ko"
        }
        self._use_fallback = False
        self.num_gpus = get_num_gpus()

    def identify(self, audio: np.ndarray, sample_rate: int = 16000) -> tuple:
        """Identify language from audio. Returns: (language_code, confidence)"""
        try:
            torch, classifier, device = _load_speechbrain()
            signal = torch.tensor(audio).float().unsqueeze(0).to(device)

            with torch.no_grad():
                prediction = classifier.classify_batch(signal)

            scores = prediction[0].squeeze()
            pred_idx = prediction[1].item()
            pred_label = prediction[3][0]
            confidence = torch.softmax(scores, dim=0)[pred_idx].item()

            lang_code = self._map_language(pred_label)
            return lang_code, confidence

        except Exception as e:
            self._use_fallback = True
            return "en", 0.5

    def identify_batch(self, audio_list: list, batch_size: int = 32) -> list:
        """Batch identify languages with multi-GPU support."""
        if not audio_list:
            return []

        try:
            num_gpus = self.num_gpus
            if num_gpus <= 1:
                # Single GPU or CPU path
                return self._identify_batch_single(audio_list, batch_size)

            # Multi-GPU: split data across GPUs
            print(f"Using {num_gpus} GPUs for LangID")
            chunk_size = (len(audio_list) + num_gpus - 1) // num_gpus
            chunks = [audio_list[i:i + chunk_size] for i in range(0, len(audio_list), chunk_size)]

            # Process each chunk on a different GPU in parallel
            results = [None] * len(chunks)

            def process_chunk(args):
                idx, chunk, gpu_id = args
                return idx, self._identify_batch_on_device(chunk, batch_size, gpu_id)

            with ThreadPoolExecutor(max_workers=num_gpus) as executor:
                futures = [executor.submit(process_chunk, (i, chunk, i))
                          for i, chunk in enumerate(chunks)]
                for future in futures:
                    idx, chunk_results = future.result()
                    results[idx] = chunk_results

            # Flatten results in order
            return [r for chunk in results for r in chunk]

        except Exception as e:
            print(f"Multi-GPU error: {e}, falling back to single GPU")
            return self._identify_batch_single(audio_list, batch_size)

    def _identify_batch_on_device(self, audio_list: list, batch_size: int, gpu_id: int) -> list:
        """Run batch inference on specific GPU."""
        try:
            torch, classifier, device = _load_speechbrain(gpu_id)

            results = []
            for i in range(0, len(audio_list), batch_size):
                batch = audio_list[i:i + batch_size]

                max_len = max(len(a) for a in batch)
                padded = [np.pad(a, (0, max_len - len(a))) for a in batch]
                signals = torch.tensor(np.stack(padded)).float().to(device)

                with torch.no_grad():
                    prediction = classifier.classify_batch(signals)

                scores = prediction[0]
                pred_indices = prediction[1]
                pred_labels = prediction[3]

                probs = torch.softmax(scores, dim=1)
                for j in range(len(batch)):
                    idx = pred_indices[j].item()
                    conf = probs[j, idx].item()
                    lang = self._map_language(pred_labels[j])
                    results.append((lang, conf))

            return results

        except Exception as e:
            return [("en", 0.5) for _ in audio_list]

    def _identify_batch_single(self, audio_list: list, batch_size: int) -> list:
        """Single GPU/CPU batch inference."""
        try:
            torch, classifier, device = _load_speechbrain()

            results = []
            for i in range(0, len(audio_list), batch_size):
                batch = audio_list[i:i + batch_size]

                max_len = max(len(a) for a in batch)
                padded = [np.pad(a, (0, max_len - len(a))) for a in batch]
                signals = torch.tensor(np.stack(padded)).float().to(device)

                with torch.no_grad():
                    prediction = classifier.classify_batch(signals)

                scores = prediction[0]
                pred_indices = prediction[1]
                pred_labels = prediction[3]

                probs = torch.softmax(scores, dim=1)
                for j in range(len(batch)):
                    idx = pred_indices[j].item()
                    conf = probs[j, idx].item()
                    lang = self._map_language(pred_labels[j])
                    results.append((lang, conf))

            return results

        except Exception as e:
            self._use_fallback = True
            return [("en", 0.5) for _ in audio_list]

    def _map_language(self, label: str) -> str:
        """Map model output to standard language code."""
        label_clean = label.split(":")[0].strip() if ":" in label else label
        return self.lang_map.get(label_clean, label_clean[:2].lower())


def create_language_identifier() -> LanguageIdentifier:
    """Factory function for language identifier."""
    return LanguageIdentifier()
