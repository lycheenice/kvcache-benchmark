#!/usr/bin/env python3
"""Prepare codex_swebenchpro dataset for Mooncake Store benchmarking.

Converts ShareGPT format (from: human/gpt, value) to OpenAI format
(role: user/assistant, content), truncates conversations to fit within
max_model_len, and selects trials with the most turns.
"""
import argparse
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer


def load_raw_dataset(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def convert_sharegpt_to_openai(conversations: list[dict]) -> list[dict]:
    """Convert ShareGPT format to OpenAI messages format."""
    messages = []
    for msg in conversations:
        if msg["from"] == "human":
            messages.append({"role": "user", "content": msg["value"]})
        elif msg["from"] == "gpt":
            messages.append({"role": "assistant", "content": msg["value"]})
    return messages


def count_human_turns(messages: list[dict]) -> int:
    return sum(1 for m in messages if m["role"] == "user")


def truncate_to_token_limit(
    messages: list[dict], tokenizer, max_tokens: int
) -> list[dict]:
    """Truncate messages to fit within max_tokens.

    Computes cumulative token count. Cuts at the last complete
    user-assistant pair that fits. Always keeps at least the first pair.
    """
    cumulative = 0
    last_good_end = 2  # at least first user + first assistant

    for i, msg in enumerate(messages):
        n_tokens = len(tokenizer.encode(msg["content"], add_special_tokens=False))
        cumulative += n_tokens
        if cumulative > max_tokens:
            break
        # Record cut points at assistant messages (end of a complete pair)
        if msg["role"] == "assistant":
            last_good_end = i + 1

    return messages[:last_good_end]


def main():
    parser = argparse.ArgumentParser(description="Prepare SWE-bench dataset")
    parser.add_argument(
        "--input",
        default="data/codex_swebenchpro_traces/codex_swebenchpro.json",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", default="/mnt/afs/models/Qwen/Qwen3-8B")
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--min-human-turns", type=int, default=10)
    parser.add_argument("--max-trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True
    )

    print(f"Loading dataset from {args.input}...")
    raw_data = load_raw_dataset(args.input)
    print(f"  Total trials: {len(raw_data)}")

    # Convert and truncate each trial
    candidates = []
    for idx, item in enumerate(raw_data):
        messages = convert_sharegpt_to_openai(item["conversations"])
        truncated = truncate_to_token_limit(
            messages, tokenizer, args.max_model_len
        )
        human_turns = count_human_turns(truncated)

        if human_turns >= args.min_human_turns:
            # Compute actual token count
            total_tokens = sum(
                len(tokenizer.encode(m["content"], add_special_tokens=False))
                for m in truncated
            )
            candidates.append(
                {
                    "idx": idx,
                    "human_turns": human_turns,
                    "total_tokens": total_tokens,
                    "messages": truncated,
                }
            )

    print(f"  Trials with >= {args.min_human_turns} turns: {len(candidates)}")

    # Select top trials by turn count
    candidates.sort(key=lambda x: -x["human_turns"])
    selected = candidates[: args.max_trials]

    # Build output dataset
    output_data = []
    for rank, cand in enumerate(selected):
        output_data.append(
            {
                "id": f"SWEBENCH_{rank:03d}",
                "messages": cand["messages"],
            }
        )

    # Save
    with open(args.output, "w") as f:
        json.dump(output_data, f)

    # Print statistics
    turn_counts = [c["human_turns"] for c in selected]
    token_counts = [c["total_tokens"] for c in selected]
    # First message (system prompt) token count
    first_msg_tokens = [
        len(
            tokenizer.encode(
                s["messages"][0]["content"], add_special_tokens=False
            )
        )
        for s in output_data
    ]

    print(f"\n{'='*60}")
    print(f"Dataset prepared: {args.output}")
    print(f"{'='*60}")
    print(f"  Selected trials: {len(selected)}")
    print(f"  Human turns per trial:")
    print(f"    min={min(turn_counts)}, max={max(turn_counts)}, "
          f"mean={statistics.mean(turn_counts):.1f}, "
          f"median={statistics.median(turn_counts):.0f}")
    print(f"  Total tokens per trial:")
    print(f"    min={min(token_counts)}, max={max(token_counts)}, "
          f"mean={statistics.mean(token_counts):.0f}")
    print(f"  First message (system prompt) tokens:")
    print(f"    min={min(first_msg_tokens)}, max={max(first_msg_tokens)}, "
          f"mean={statistics.mean(first_msg_tokens):.0f}")
    print(f"  Total requests: {sum(turn_counts)}")
    print(f"  Shared prefix: ~{first_msg_tokens[0]} tokens across all trials")


if __name__ == "__main__":
    main()
