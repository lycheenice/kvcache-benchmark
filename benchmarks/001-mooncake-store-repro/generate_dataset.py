#!/usr/bin/env python3
"""Generate multi-turn agentic conversation datasets for benchmarking.

Creates ShareGPT-format JSON with configurable:
  - Global prefix (shared system prompt across all conversations)
  - Per-conversation prefix (unique context per conversation)
  - Per-turn input tokens (new user input each turn)
  - Per-turn output tokens (assistant response length)

Usage:
    python generate_dataset.py --tokenizer /path/to/tokenizer \
        --num-conversations 50 --num-turns 30 \
        --global-prefix-tokens 4096 --per-turn-input-tokens 1024 \
        --per-turn-output-tokens 256 \
        --output dataset.json
"""
import argparse
import json
import random
import string


def generate_random_text(n_tokens_approx: int, tokenizer) -> str:
    """Generate random-ish text that tokenizes to approximately n_tokens."""
    # Each word is ~1.3 tokens on average; generate words with random content
    n_words = int(n_tokens_approx / 1.3)
    words = []
    for _ in range(n_words):
        length = random.randint(3, 12)
        word = ''.join(random.choices(string.ascii_lowercase, k=length))
        words.append(word)
    text = ' '.join(words)
    # Trim to exact token count
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) > n_tokens_approx:
        tokens = tokens[:n_tokens_approx]
    return tokenizer.decode(tokens)


def generate_conversation(
    conv_id: str,
    global_prefix: str,
    conv_prefix: str,
    num_turns: int,
    per_turn_input_tokens: int,
    per_turn_output_tokens: int,
    tokenizer,
) -> list[dict]:
    """Generate a single multi-turn conversation."""
    messages = []

    # First user turn includes global prefix + conversation prefix
    first_turn_content = (
        f"{global_prefix}\n\n"
        f"Session context: {conv_prefix}\n\n"
        f"Please process the following request (conversation {conv_id}, turn 1): "
    )
    # Pad to desired token count
    current_tokens = len(tokenizer.encode(first_turn_content, add_special_tokens=False))
    remaining = per_turn_input_tokens - current_tokens
    if remaining > 0:
        padding = generate_random_text(remaining, tokenizer)
        first_turn_content += padding

    messages.append({"role": "user", "content": first_turn_content})

    # Subsequent turns
    for turn in range(1, num_turns):
        # Assistant response (placeholder - server will generate actual content)
        asst_text = f"Response {turn}: " + "Result: " * (per_turn_output_tokens // 5)
        asst_tokens = tokenizer.encode(asst_text, add_special_tokens=False)
        if len(asst_tokens) > per_turn_output_tokens:
            asst_text = tokenizer.decode(asst_tokens[:per_turn_output_tokens])
        messages.append({"role": "assistant", "content": asst_text})

        # Next user turn
        user_text = (
            f"Tool output for conversation {conv_id}, turn {turn + 1}: "
        )
        current_tokens = len(tokenizer.encode(user_text, add_special_tokens=False))
        remaining = per_turn_input_tokens - current_tokens
        if remaining > 0:
            padding = generate_random_text(remaining, tokenizer)
            user_text += padding

        messages.append({"role": "user", "content": user_text})

    # Final assistant response
    asst_text = f"Final response: " + "Done. " * (per_turn_output_tokens // 5)
    messages.append({"role": "assistant", "content": asst_text})

    return messages


def main():
    parser = argparse.ArgumentParser(description="Generate multi-turn agentic datasets")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer model path")
    parser.add_argument("--num-conversations", type=int, default=50)
    parser.add_argument("--num-turns", type=int, default=30,
                        help="Number of user turns per conversation")
    parser.add_argument("--global-prefix-tokens", type=int, default=4096,
                        help="Token length of shared system prefix")
    parser.add_argument("--conv-prefix-tokens", type=int, default=0,
                        help="Token length of per-conversation prefix (0 = skip)")
    parser.add_argument("--per-turn-input-tokens", type=int, default=1024,
                        help="New input tokens per user turn")
    parser.add_argument("--per-turn-output-tokens", type=int, default=256,
                        help="Output tokens per assistant turn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="Output JSON file path")
    args = parser.parse_args()

    random.seed(args.seed)

    from transformers import AutoTokenizer
    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    # Generate global prefix (shared across all conversations)
    print(f"Generating global prefix ({args.global_prefix_tokens} tokens)...")
    global_prefix = generate_random_text(args.global_prefix_tokens, tokenizer)

    conversations = []
    total_input_tokens = 0
    total_output_tokens = 0

    for i in range(args.num_conversations):
        conv_id = f"CONV_{i:04d}"

        # Per-conversation prefix
        if args.conv_prefix_tokens > 0:
            conv_prefix = generate_random_text(args.conv_prefix_tokens, tokenizer)
        else:
            conv_prefix = conv_id

        messages = generate_conversation(
            conv_id=conv_id,
            global_prefix=global_prefix,
            conv_prefix=conv_prefix,
            num_turns=args.num_turns,
            per_turn_input_tokens=args.per_turn_input_tokens,
            per_turn_output_tokens=args.per_turn_output_tokens,
            tokenizer=tokenizer,
        )

        # Calculate token stats
        for msg in messages:
            n_tokens = len(tokenizer.encode(msg["content"], add_special_tokens=False))
            if msg["role"] == "user":
                total_input_tokens += n_tokens
            else:
                total_output_tokens += n_tokens

        conversations.append({"id": conv_id, "messages": messages})

        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{args.num_conversations} conversations")

    # Save dataset
    with open(args.output, 'w') as f:
        json.dump(conversations, f)

    # Print stats
    avg_input_per_turn = total_input_tokens / (args.num_conversations * args.num_turns)
    print(f"\nDataset generated:")
    print(f"  Conversations: {args.num_conversations}")
    print(f"  Turns per conv: {args.num_turns}")
    print(f"  Total requests: {args.num_conversations * args.num_turns}")
    print(f"  Global prefix: {args.global_prefix_tokens} tokens")
    print(f"  Avg input/turn: {avg_input_per_turn:.0f} tokens")
    print(f"  Total input tokens: {total_input_tokens:,}")
    print(f"  Total output tokens: {total_output_tokens:,}")
    print(f"  Saved to: {args.output}")


if __name__ == "__main__":
    main()
