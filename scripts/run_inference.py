#!/usr/bin/env python3
"""Run inference with a SimPO-trained model.

Usage:
    # Single prompt
    python scripts/run_inference.py --prompt "What is quantum computing?"

    # With a config file
    python scripts/run_inference.py --config config/default.yaml --prompt "Hello!"

    # Batch mode from file
    python scripts/run_inference.py --input prompts.txt --output results.jsonl

    # Custom model and generation settings
    python scripts/run_inference.py \\
        --model princeton-nlp/Llama-3-Instruct-8B-SimPO \\
        --prompt "Write a haiku." \\
        --do-sample --temperature 0.7 --max-new-tokens 150
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.loader import load_pipeline
from src.inference.generator import generate, generate_batch
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Input modes (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--prompt",
        type=str,
        help="Single prompt to generate a response for.",
    )
    input_group.add_argument(
        "--input",
        type=str,
        help="Path to a text file with one prompt per line for batch inference.",
    )

    # Output
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write results as JSON Lines. If not set, prints to stdout.",
    )

    # Config
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file (default: built-in defaults).",
    )

    # Model overrides
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HuggingFace model ID or local path (overrides config).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: 'cuda', 'cpu', or 'auto' (overrides config).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bfloat16", "float16", "float32"],
        default=None,
        help="Model precision (overrides config).",
    )

    # Generation overrides
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate (overrides config).",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        default=None,
        help="Enable sampling instead of greedy decoding.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (overrides config).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling threshold (overrides config).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config and apply CLI overrides
    config = load_config(args.config)

    if args.model is not None:
        config["model"]["model_id"] = args.model
    if args.device is not None:
        config["model"]["device"] = args.device
    if args.dtype is not None:
        config["model"]["torch_dtype"] = args.dtype
    if args.max_new_tokens is not None:
        config["generation"]["max_new_tokens"] = args.max_new_tokens
    if args.do_sample is not None:
        config["generation"]["do_sample"] = args.do_sample
    if args.temperature is not None:
        config["generation"]["temperature"] = args.temperature
    if args.top_p is not None:
        config["generation"]["top_p"] = args.top_p

    # Load model
    logger.info("Starting SimPO model inference")
    pipe = load_pipeline(
        model_id=config["model"]["model_id"],
        torch_dtype=config["model"]["torch_dtype"],
        device=config["model"]["device"],
    )

    gen_kwargs = {
        "max_new_tokens": config["generation"]["max_new_tokens"],
        "do_sample": config["generation"]["do_sample"],
        "temperature": config["generation"]["temperature"],
        "top_p": config["generation"]["top_p"],
    }

    # Single prompt mode
    if args.prompt:
        response = generate(pipe, args.prompt, **gen_kwargs)

        if args.output:
            _write_jsonl(args.output, [{"prompt": args.prompt, "response": response}])
            logger.info("Result written to %s", args.output)
        else:
            print(response)

    # Batch mode
    elif args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            logger.error("Input file not found: %s", args.input)
            sys.exit(1)

        prompts = [
            line.strip()
            for line in input_path.read_text().splitlines()
            if line.strip()
        ]
        logger.info("Loaded %d prompts from %s", len(prompts), args.input)

        responses = generate_batch(pipe, prompts, **gen_kwargs)
        results = [
            {"prompt": p, "response": r}
            for p, r in zip(prompts, responses)
        ]

        if args.output:
            _write_jsonl(args.output, results)
            logger.info("Results written to %s", args.output)
        else:
            for result in results:
                print(json.dumps(result, ensure_ascii=False))

    logger.info("Inference complete")


def _write_jsonl(path: str, records: list) -> None:
    """Write a list of dicts as JSON Lines."""
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
