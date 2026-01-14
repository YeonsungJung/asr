# Multilingual Voice Router

Agentic ASR system with language-aware routing and online optimization.

## Overview

```
Audio → LangID → Confidence Router → ASR API → Score → Bandit Update
         ↑              ↓                              ↓
    SpeechBrain    cheap/expensive              UCB1 + Threshold
                      model                      Optimization
```

| Component | Description |
|-----------|-------------|
| **Language ID** | SpeechBrain ECAPA-TDNN (multi-GPU batch inference) |
| **Routing** | Confidence-based model selection (cheap vs quality) |
| **Optimization** | UCB1 bandit for prompts, grid search for thresholds |
| **Metrics** | WER (en/es/fr), CER (ja/ko) |

## Quick Start

```bash
export OPENROUTER_API_KEY=your_key
./run.sh 10  # 10 optimization iterations
```

## What's Implemented

- [x] 5-language support (en, es, fr, ja, ko)
- [x] Confidence-based model routing
- [x] Per-language UCB1 prompt optimization
- [x] Per-language threshold tuning
- [x] Self-consistency reranking
- [x] Multi-GPU LangID inference
- [x] Parallel API calls (128 workers)

## TODO

- [ ] **Trainable LangID** - Fine-tune language identification on domain data
- [ ] **RL Fine-tuning** - RLHF/DPO with transcription reward signal

## Score Formula

```
Score = (1 - ErrorRate) - β × Cost
```

## License

Apache 2.0
