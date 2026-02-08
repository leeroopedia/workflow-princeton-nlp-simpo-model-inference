"""Text generation using a loaded SimPO model pipeline.

Handles prompt formatting into OpenAI chat message format and calls the
HuggingFace text-generation pipeline to produce responses.
"""

import logging
from typing import Dict, List, Optional

from transformers import Pipeline

logger = logging.getLogger(__name__)


def format_prompt(prompt: str) -> List[Dict[str, str]]:
    """Format a user prompt into OpenAI chat message format.

    The pipeline's chat template handling converts this into the model-specific
    token format (e.g., Gemma or Llama-3 chat format) including special tokens.

    Args:
        prompt: The user's natural language prompt.

    Returns:
        A list of message dicts with 'role' and 'content' keys.
    """
    return [{"role": "user", "content": prompt}]


def generate(
    pipeline: Pipeline,
    prompt: str,
    max_new_tokens: int = 200,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> str:
    """Generate a text response for a single prompt.

    Args:
        pipeline: A loaded text-generation pipeline.
        prompt: The user prompt string.
        max_new_tokens: Maximum number of tokens to generate.
        do_sample: Whether to use sampling. False means greedy decoding.
        temperature: Sampling temperature (only used when do_sample=True).
        top_p: Nucleus sampling threshold (only used when do_sample=True).

    Returns:
        The generated assistant response as a string.
    """
    messages = format_prompt(prompt)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    logger.debug("Generating with params: %s", gen_kwargs)
    outputs = pipeline(messages, **gen_kwargs)

    # The pipeline returns the full conversation; extract the last message
    generated_text = outputs[0]["generated_text"]

    # If the output is a list of messages, get the assistant's response
    if isinstance(generated_text, list):
        for msg in reversed(generated_text):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return msg["content"]
        # Fallback: return the last message content
        return generated_text[-1]["content"] if generated_text else ""

    # If the output is a plain string, return it directly
    return generated_text


def generate_batch(
    pipeline: Pipeline,
    prompts: List[str],
    max_new_tokens: int = 200,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> List[str]:
    """Generate text responses for a batch of prompts.

    Args:
        pipeline: A loaded text-generation pipeline.
        prompts: List of user prompt strings.
        max_new_tokens: Maximum number of tokens to generate.
        do_sample: Whether to use sampling. False means greedy decoding.
        temperature: Sampling temperature (only used when do_sample=True).
        top_p: Nucleus sampling threshold (only used when do_sample=True).

    Returns:
        List of generated response strings, one per input prompt.
    """
    results = []
    for i, prompt in enumerate(prompts):
        logger.info("Generating response %d/%d", i + 1, len(prompts))
        response = generate(
            pipeline=pipeline,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )
        results.append(response)
    return results
