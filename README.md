# SimPO Model Inference

> Generate text responses from SimPO-trained language models using the HuggingFace transformers pipeline.

## Overview

### What is this?
This workflow loads a language model that has been fine-tuned with [SimPO](https://github.com/princeton-nlp/SimPO) (Simple Preference Optimization) and generates text responses to user prompts. It wraps the HuggingFace transformers text-generation pipeline with sensible defaults for SimPO model checkpoints.

### Why use this?
SimPO-trained models are preference-optimized language models that produce higher-quality responses aligned with human preferences. This workflow provides a clean, configurable interface for running inference with these models — handling model loading, prompt formatting, and generation in a structured way rather than writing boilerplate each time.

### When to use this?
Use this workflow when you need to:
- Test or demo a SimPO-trained model checkpoint
- Generate responses from any of the released SimPO model variants
- Integrate SimPO model inference into a downstream application
- Run batch inference over a set of prompts

**Example use cases:**
- Quick evaluation of a newly trained SimPO checkpoint
- Generating responses for qualitative analysis
- Building a demo or prototype using a SimPO model
- Batch processing a list of prompts from a file

---

## Quick Start

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA support
- ~18 GB VRAM for 9B parameter models in bfloat16

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-princeton-nlp-simpo-model-inference.git
cd workflow-princeton-nlp-simpo-model-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Interactive: generate a single response
python scripts/run_inference.py --prompt "What's the difference between llamas and alpacas?"

# Using a config file
python scripts/run_inference.py --config config/default.yaml

# Batch mode: process prompts from a file
python scripts/run_inference.py --input prompts.txt --output results.jsonl
```

---

## Project Structure

```
workflow-princeton-nlp-simpo-model-inference/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default inference configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py             # Model and pipeline loading
│   ├── inference/
│   │   ├── __init__.py
│   │   └── generator.py          # Text generation logic
│   └── utils/
│       ├── __init__.py
│       └── config.py             # Configuration loading utilities
├── scripts/
│   └── run_inference.py          # Main entry point
└── .gitignore
```

**Why this structure?**
This is an inference workflow, so the code is organized around the two core concerns: model loading (`src/models/`) and text generation (`src/inference/`). Configuration is separated into `config/` to make it easy to swap settings without editing code. The `scripts/` directory provides a clear entry point that ties everything together.

---

## Configuration

### Config File (`config/default.yaml`)

```yaml
model:
  model_id: "princeton-nlp/gemma-2-9b-it-SimPO"
  torch_dtype: "bfloat16"
  device: "cuda"

generation:
  do_sample: false
  max_new_tokens: 200
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.model_id` | HuggingFace model ID or local path | `princeton-nlp/gemma-2-9b-it-SimPO` |
| `model.torch_dtype` | Model precision (`bfloat16`, `float16`, `float32`) | `bfloat16` |
| `model.device` | Device for inference (`cuda`, `cpu`, `auto`) | `cuda` |
| `generation.do_sample` | Enable sampling (False = greedy decoding) | `false` |
| `generation.max_new_tokens` | Maximum tokens to generate | `200` |
| `generation.temperature` | Sampling temperature (only when `do_sample: true`) | `1.0` |
| `generation.top_p` | Nucleus sampling threshold (only when `do_sample: true`) | `1.0` |

---

## Detailed Usage

### Single Prompt

```bash
python scripts/run_inference.py --prompt "Explain quantum computing in simple terms."
```

### Custom Model

```bash
python scripts/run_inference.py \
  --model princeton-nlp/Llama-3-Instruct-8B-SimPO \
  --prompt "Write a haiku about machine learning."
```

### Batch Inference

Create a text file with one prompt per line:

```
What is the capital of France?
Explain photosynthesis briefly.
Write a short poem about the ocean.
```

Then run:

```bash
python scripts/run_inference.py --input prompts.txt --output results.jsonl
```

Output is written as JSON Lines, one result per line.

### Sampling Mode

```bash
python scripts/run_inference.py \
  --prompt "Tell me a joke." \
  --do-sample \
  --temperature 0.7 \
  --max-new-tokens 150
```

### Available SimPO Models

| Model | Base | HuggingFace ID |
|-------|------|----------------|
| Gemma-2 9B IT SimPO | Gemma-2 9B Instruct | `princeton-nlp/gemma-2-9b-it-SimPO` |
| Llama-3 8B Instruct SimPO | Llama-3 8B Instruct | `princeton-nlp/Llama-3-Instruct-8B-SimPO` |
| Mistral 7B Instruct SimPO | Mistral 7B Instruct v0.2 | `princeton-nlp/Mistral-7B-Instruct-v0.2-SimPO` |

---

## References

- [SimPO Paper (arXiv:2405.14734)](https://arxiv.org/abs/2405.14734) — Yu Meng, Mengzhou Xia, Danqi Chen
- [SimPO GitHub Repository](https://github.com/princeton-nlp/SimPO)
- [HuggingFace Transformers Pipelines](https://huggingface.co/docs/transformers/main_classes/pipelines)
- [SimPO Model Collection on HuggingFace](https://huggingface.co/princeton-nlp)

---

## License

Apache 2.0 — see the [original SimPO repository](https://github.com/princeton-nlp/SimPO) for details.
