"""
Unified Text Generation & Inference Engine
Provides reusable generation functions (Chat template, sampling, throughput) across all supported LLM architectures.
"""

import time
import torch
from transformers import StoppingCriteria, StoppingCriteriaList


class ExactLoopStoppingCriteria(StoppingCriteria):
    """Stops greedy generation early only when an exact token cycle repeats consecutively."""

    def __init__(self, prompt_len: int, cycle_len: int = 16, min_repeats: int = 4):
        if prompt_len < 0:
            raise ValueError(f"prompt_len must be >= 0, got {prompt_len}")
        if cycle_len < 1:
            raise ValueError(f"cycle_len must be >= 1, got {cycle_len}")
        if min_repeats < 2:
            raise ValueError(f"min_repeats must be >= 2, got {min_repeats}")
        self.prompt_len = prompt_len
        self.cycle_len = cycle_len
        self.min_repeats = min_repeats

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs):
        if input_ids.ndim != 2 or input_ids.shape[0] == 0:
            return False
        window = self.cycle_len * self.min_repeats
        if input_ids.shape[1] - self.prompt_len < window:
            return False
        batch = input_ids.shape[0]
        tail = input_ids[:, -window:].reshape(batch, self.min_repeats, self.cycle_len)
        stopped = torch.all(tail[:, 1:] == tail[:, :1], dim=(1, 2))
        if batch == 1:
            return bool(stopped[0].item())
        return stopped


def generate_response(
    model,
    tokenizer,
    prompt: str,
    device: str = "mps",
    max_new_tokens: int = 50,
    temperature: float = 0.0,
    top_p: float = 1.0,
    do_sample: bool = False,
    system_prompt: str | None = None,
    enable_loop_stop: bool = True,
) -> dict:
    """
    Unified text generation function.
    Automatically applies model's official chat_template if available.

    Returns:
        dict: {
            "response": str,
            "input_tokens": int,
            "output_tokens": int,
            "latency_sec": float,
            "tokens_per_sec": float,
        }
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    # 1. Apply official chat template or fall back to raw text
    if getattr(tokenizer, "chat_template", None) is not None:
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        formatted_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

    # 2. Tokenize inputs and transfer to device
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    input_len = inputs.input_ids.shape[1]

    # 3. Autoregressive generation
    start_time = time.time()
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    if do_sample and temperature > 0:
        gen_kwargs.update({
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
        })
    else:
        gen_kwargs["do_sample"] = False
        loop_criteria = ExactLoopStoppingCriteria(prompt_len=input_len) if enable_loop_stop else None
        if loop_criteria is not None:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_criteria])

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    elapsed_time = time.time() - start_time

    # 4. Decode newly generated tokens
    generated_tokens = outputs[0][input_len:]
    num_generated = len(generated_tokens)
    response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    stopped_by_loop = bool(loop_criteria(outputs, None)) if (not do_sample and enable_loop_stop) else False

    throughput = num_generated / elapsed_time if elapsed_time > 0 else 0.0

    return {
        "response": response_text,
        "input_tokens": input_len,
        "output_tokens": num_generated,
        "latency_sec": elapsed_time,
        "tokens_per_sec": throughput,
        "stopped_by_loop": stopped_by_loop,
    }
