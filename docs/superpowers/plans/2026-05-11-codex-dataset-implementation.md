# Codex Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the three missing scripts from the Codex Dataset Implementation Design spec: model-configurable data preparation, Prometheus metrics scraper, and KV transfer log parser.

**Architecture:** Three independent Python CLI scripts under `benchmarks/004-validation/`. `prepare_codex_dataset.py` converts Codex agent traces to ShareGPT format with model-aware truncation. `scrape_metrics.py` polls vLLM `/metrics` endpoints and writes counter deltas as JSONL. `parse_kv_transfer_logs.py` extracts KV Transfer metrics from vLLM logs into CSV. All three share a common config file (`config/model_profiles.json` for truncation profiles, no shared Python code between them).

**Tech Stack:** Python 3, `transformers` (tokenizer), `requests` (HTTP scrape), stdlib `argparse`/`json`/`re`/`csv`. No external dependencies beyond what's already in the venv.

---

### Task 1: Project scaffolding — directory and model_profiles.json

**Files:**
- Create: `benchmarks/004-validation/config/model_profiles.json`
- Create: `benchmarks/004-validation/scripts/__init__.py` (empty)

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p benchmarks/004-validation/config
mkdir -p benchmarks/004-validation/scripts
mkdir -p benchmarks/004-validation/data
touch benchmarks/004-validation/scripts/__init__.py
```

- [ ] **Step 2: Write model_profiles.json**

```json
{
  "Qwen3-8B": {
    "max_position_embeddings": 40960,
    "reserved_for_output": 4096,
    "max_input_tokens": 36864,
    "tokenizer_path": "/mnt/afs/models/Qwen/Qwen3-8B",
    "truncation_mode": "keep_recent",
    "min_turns": 3
  },
  "Qwen3-32B": {
    "max_position_embeddings": 131072,
    "reserved_for_output": 8192,
    "max_input_tokens": 122880,
    "tokenizer_path": "/mnt/afs/models/Qwen/Qwen3-32B",
    "truncation_mode": "keep_recent",
    "min_turns": 5
  },
  "DeepSeek-V3": {
    "max_position_embeddings": 131072,
    "reserved_for_output": 8192,
    "max_input_tokens": 122880,
    "tokenizer_path": "/mnt/afs/models/DeepSeek/DeepSeek-V3",
    "truncation_mode": "keep_recent",
    "min_turns": 5
  }
}
```

- [ ] **Step 3: Validate JSON**

```bash
python3 -c "import json; json.load(open('benchmarks/004-validation/config/model_profiles.json')); print('OK')"
```

- [ ] **Step 4: Commit**

```bash
git add benchmarks/004-validation/
git commit -m "feat: add 004-validation scaffolding and model_profiles.json

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 2: prepare_codex_dataset.py — data loading and format conversion

**Files:**
- Create: `benchmarks/004-validation/prepare_codex_dataset.py`
- Create: `benchmarks/004-validation/tests/test_prepare_codex_dataset.py`

- [ ] **Step 1: Write the failing test for loading and conversion**

```python
# benchmarks/004-validation/tests/test_prepare_codex_dataset.py
import json
import sys
import tempfile
from pathlib import Path

# Add parent dir to path so we can import the script under test
sys.path.insert(0, str(Path(__file__).parent.parent))

import prepare_codex_dataset as mod


def test_load_raw_dataset():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([
            {"conversations": [
                {"from": "human", "value": "<permissions instructions>\nFilesystem sandboxing.\n</permissions instructions>\n<skills_instructions>\nSkills here.\n</skills_instructions>\n<environment_context>\n  <cwd>/app</cwd>\n</environment_context>\n\n\"# Title: Fix bug\n\n## Description\n\nThe bug is ...\""},
                {"from": "gpt", "value": "Lorem ipsum dolor sit amet."},
                {"from": "human", "value": "Command: /bin/bash -lc 'ls'\nOutput:\nfile1.txt\nfile2.txt"},
                {"from": "gpt", "value": "Lorem ipsum dolor sit amet, consectetur."},
            ]}
        ], f)
        tmp_path = f.name

    data = mod.load_raw_dataset(tmp_path)
    assert len(data) == 1
    assert len(data[0]["conversations"]) == 4
    assert data[0]["conversations"][0]["from"] == "human"
    Path(tmp_path).unlink()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py::test_load_raw_dataset -v
```
Expected: FAIL with `ModuleNotFoundError: No module named 'prepare_codex_dataset'`

- [ ] **Step 3: Write minimal implementation — load_raw_dataset and convert_sharegpt_to_openai**

```python
#!/usr/bin/env python3
"""Prepare Codex SWE-bench Pro traces for vLLM multi-turn benchmark.

Converts Codex agent trace format (from: human/gpt, value) to ShareGPT
OpenAI format (role: user/assistant/system, content), with model-aware
context truncation.
"""
import json
from pathlib import Path
from typing import Any


def load_raw_dataset(path: str) -> list[dict]:
    """Load the raw Codex traces JSON file."""
    with open(path) as f:
        return json.load(f)


def extract_system_and_task(turn0_value: str) -> tuple[str, str]:
    """Split Turn 0 into system prompt and task description.

    The boundary is </environment_context> — everything before/including
    it becomes the system prompt; everything after becomes the first user
    message (task description).
    """
    boundary = "</environment_context>"
    idx = turn0_value.find(boundary)
    if idx == -1:
        # Fallback: no environment_context found, treat entire message as user
        return "", turn0_value

    system_part = turn0_value[: idx + len(boundary)]
    task_part = turn0_value[idx + len(boundary) :].strip()
    # Strip leading quote artifact (JSON-encoded content may start with ")
    if task_part.startswith('"'):
        task_part = task_part[1:]
    if task_part.endswith('"'):
        task_part = task_part[:-1]
    return system_part, task_part


def convert_codex_to_openai(conversations: list[dict]) -> list[dict]:
    """Convert Codex trace format to OpenAI messages format.

    Turn 0 is split into system prompt + first user message.
    GPT responses (lorem ipsum) are kept as assistant placeholders.
    """
    if not conversations:
        return []

    messages = []

    # Turn 0: split into system + first user message
    turn0 = conversations[0]
    if turn0["from"] != "human":
        raise ValueError(f"Expected first turn to be 'human', got '{turn0['from']}'")

    system_prompt, task_desc = extract_system_and_task(turn0["value"])
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if task_desc:
        messages.append({"role": "user", "content": task_desc})

    # Remaining turns: simple mapping
    for turn in conversations[1:]:
        if turn["from"] == "human":
            messages.append({"role": "user", "content": turn["value"]})
        elif turn["from"] == "gpt":
            messages.append({"role": "assistant", "content": turn["value"]})
        else:
            raise ValueError(f"Unknown role '{turn['from']}'")

    return messages
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py::test_load_raw_dataset -v
```
Expected: PASS

- [ ] **Step 5: Add test for convert_codex_to_openai**

```python
def test_convert_codex_to_openai_basic():
    convs = [
        {"from": "human", "value": "<permissions instructions>\nfs access\n</permissions instructions>\n<skills_instructions>\nskills\n</skills_instructions>\n<environment_context>\n  <cwd>/app</cwd>\n</environment_context>\n\n\"# Title: Fix bug\n\n## Description\n\nSomething broken."},
        {"from": "gpt", "value": "Lorem ipsum dolor."},
        {"from": "human", "value": "Command: ls\nOutput:\nfile.txt"},
        {"from": "gpt", "value": "Lorem ipsum amet."},
    ]
    messages = mod.convert_codex_to_openai(convs)

    assert len(messages) == 5  # system + user + assistant + user + assistant
    assert messages[0]["role"] == "system"
    assert "</environment_context>" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "# Title: Fix bug" in messages[1]["content"]
    assert "permissions" not in messages[1]["content"]  # system parts removed
    assert messages[2]["role"] == "assistant"
    assert messages[3]["role"] == "user"
    assert "Command: ls" in messages[3]["content"]
    assert messages[4]["role"] == "assistant"


def test_convert_codex_to_openai_no_env_context():
    """Fallback: if no environment_context tag, entire Turn 0 becomes user."""
    convs = [
        {"from": "human", "value": "# Fix this bug\n\nIt crashes when X happens."},
        {"from": "gpt", "value": "Lorem ipsum."},
    ]
    messages = mod.convert_codex_to_openai(convs)
    assert len(messages) == 2  # user + assistant, no system
    assert messages[0]["role"] == "user"
    assert "Fix this bug" in messages[0]["content"]


def test_convert_empty_raises():
    messages = mod.convert_codex_to_openai([])
    assert messages == []
```

- [ ] **Step 6: Run all tests**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py -v
```
Expected: 4 PASS

- [ ] **Step 7: Commit**

```bash
git add benchmarks/004-validation/prepare_codex_dataset.py benchmarks/004-validation/tests/
git commit -m "feat: add prepare_codex_dataset.py with load and convert

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 3: prepare_codex_dataset.py — model profile loading and truncation

**Files:**
- Modify: `benchmarks/004-validation/prepare_codex_dataset.py`
- Modify: `benchmarks/004-validation/tests/test_prepare_codex_dataset.py`

- [ ] **Step 1: Write failing test for profile loading**

Add to `tests/test_prepare_codex_dataset.py`:

```python
def test_load_model_profile_known():
    profile = mod.load_model_profile("Qwen3-8B")
    assert profile["max_position_embeddings"] == 40960
    assert profile["truncation_mode"] == "keep_recent"


def test_infer_profile_from_config():
    """Auto-derive profile when model not in profiles.json."""
    # Use the real Qwen3-8B config on disk
    model_path = "/mnt/afs/models/Qwen/Qwen3-8B"
    profile = mod.infer_profile_from_config(model_path)
    assert profile["max_position_embeddings"] == 40960
    assert profile["reserved_for_output"] >= 2048
    assert profile["max_input_tokens"] == profile["max_position_embeddings"] - profile["reserved_for_output"]
    assert profile["truncation_mode"] == "keep_recent"
    assert profile["min_turns"] == 3


def test_resolve_truncation_params_from_model_name():
    params = mod.resolve_truncation_params(
        model="Qwen3-8B", model_path=None, max_input_tokens=None, truncation_mode=None
    )
    assert params["max_input_tokens"] == 36864


def test_resolve_truncation_params_cli_override():
    params = mod.resolve_truncation_params(
        model="Qwen3-8B", model_path=None, max_input_tokens=16384, truncation_mode="keep_bookends"
    )
    assert params["max_input_tokens"] == 16384  # CLI overrides profile
    assert params["truncation_mode"] == "keep_bookends"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py::test_load_model_profile_known -v
```
Expected: FAIL with `AttributeError: module 'prepare_codex_dataset' has no attribute 'load_model_profile'`

- [ ] **Step 3: Write profile loading and truncation functions**

Append to `prepare_codex_dataset.py`:

```python
from transformers import AutoConfig, AutoTokenizer

PROFILES_PATH = Path(__file__).resolve().parent / "config" / "model_profiles.json"


def load_model_profile(model_name: str) -> dict:
    """Load a named model profile from config/model_profiles.json."""
    with open(PROFILES_PATH) as f:
        profiles = json.load(f)
    if model_name not in profiles:
        raise KeyError(
            f"Unknown model '{model_name}'. Available: {list(profiles.keys())}. "
            f"Use --model-path for auto-derivation."
        )
    return dict(profiles[model_name])


def infer_profile_from_config(model_path: str) -> dict:
    """Auto-derive a profile from a model's config.json."""
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    max_pos = getattr(config, "max_position_embeddings", 131072)
    reserved = max(2048, int(max_pos * 0.1))
    return {
        "max_position_embeddings": max_pos,
        "reserved_for_output": reserved,
        "max_input_tokens": max_pos - reserved,
        "tokenizer_path": model_path,
        "truncation_mode": "keep_recent",
        "min_turns": 3,
    }


def resolve_truncation_params(
    model: str | None = None,
    model_path: str | None = None,
    max_input_tokens: int | None = None,
    truncation_mode: str | None = None,
) -> dict:
    """Resolve truncation parameters from model profile, model config, or CLI."""
    if model:
        profile = load_model_profile(model)
    elif model_path:
        profile = infer_profile_from_config(model_path)
    else:
        raise ValueError("Must specify --model or --model-path")

    if max_input_tokens is not None:
        profile["max_input_tokens"] = max_input_tokens
    if truncation_mode is not None:
        profile["truncation_mode"] = truncation_mode
    return profile


def _tokenize(tokenizer, text: str) -> int:
    """Return token count of text using the given tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))
```

- [ ] **Step 4: Run profile tests to verify they pass**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py::test_load_model_profile_known tests/test_prepare_codex_dataset.py::test_resolve_truncation_params_from_model_name tests/test_prepare_codex_dataset.py::test_resolve_truncation_params_cli_override -v
```
Expected: 3 PASS (skip test_infer_profile_from_config if model not available)

- [ ] **Step 5: Write failing test for truncation**

```python
class MockTokenizer:
    """Deterministic tokenizer for testing truncation logic.
    Encodes each character as 1 token.
    """
    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))


def _make_messages(num_pairs):
    """Create alternating user/assistant messages for testing."""
    msgs = []
    for i in range(num_pairs):
        msgs.append({"role": "user", "content": f"user_turn_{i}_" + "x" * 50})
        msgs.append({"role": "assistant", "content": f"assistant_turn_{i}_" + "y" * 50})
    return msgs


def test_truncate_keep_recent():
    """keep_recent: keeps the last N turns that fit, plus first message(s)."""
    messages = _make_messages(20)  # 40 messages, ~60 chars each ≈ 60 tokens each
    tokenizer = MockTokenizer()

    truncated = mod.truncate_conversation(
        messages, tokenizer, max_input_tokens=600, mode="keep_recent", min_turns=2
    )
    # 600 / ~60 = ~10 messages = 5 pairs
    assert len(truncated) >= 4  # at least min_turns*2
    assert len(truncated) <= len(messages)
    # First message must be preserved
    assert truncated[0]["content"] == messages[0]["content"]
    # The last messages should be preserved
    assert truncated[-1]["content"] == messages[-1]["content"]
    assert truncated[-2]["content"] == messages[-2]["content"]


def test_truncate_keep_recent_with_system():
    """keep_recent with system prompt: keeps system + first user + recent turns."""
    messages = [
        {"role": "system", "content": "SYSTEM_" + "x" * 100},
        {"role": "user", "content": "first_user_" + "x" * 100},
    ] + _make_messages(20)
    tokenizer = MockTokenizer()

    truncated = mod.truncate_conversation(
        messages, tokenizer, max_input_tokens=600, mode="keep_recent", min_turns=2
    )
    # System and first user must both be present
    assert truncated[0]["role"] == "system"
    assert truncated[1]["role"] == "user"
    assert truncated[0]["content"] == messages[0]["content"]
    assert truncated[1]["content"] == messages[1]["content"]
    # Latest messages preserved
    assert truncated[-1]["content"] == messages[-1]["content"]


def test_truncate_keep_bookends():
    """keep_bookends: always keeps first message + last 2 turns."""
    messages = [
        {"role": "system", "content": "SYSTEM_" + "x" * 500},
    ] + _make_messages(20)  # 1 + 40 messages
    tokenizer = MockTokenizer()

    truncated = mod.truncate_conversation(
        messages, tokenizer, max_input_tokens=600, mode="keep_bookends", min_turns=2
    )
    # First message (system) must be present
    assert truncated[0]["role"] == "system"
    assert truncated[0]["content"] == messages[0]["content"]
    # Last two messages (assistant + user) must be present
    assert truncated[-1] == messages[-1]
    assert truncated[-2] == messages[-2]


def test_truncate_strict_pair():
    """strict_pair: cuts at complete user-assistant pair boundary, front-to-back."""
    messages = _make_messages(20)
    tokenizer = MockTokenizer()

    truncated = mod.truncate_conversation(
        messages, tokenizer, max_input_tokens=600, mode="strict_pair", min_turns=2
    )
    # Must end on an assistant message (complete pair)
    assert truncated[-1]["role"] == "assistant"
    # The beginning must be preserved
    assert truncated[0] == messages[0]


def test_truncate_respects_min_turns():
    """Even if over max_input_tokens, keep at least min_turns*2 messages."""
    messages = _make_messages(10)
    tokenizer = MockTokenizer()

    truncated = mod.truncate_conversation(
        messages, tokenizer, max_input_tokens=10, mode="keep_recent", min_turns=3
    )
    # min_turns=3 means at least 6 messages
    assert len(truncated) >= 6


def test_truncate_short_conversation():
    """If conversation fits, return as-is."""
    messages = _make_messages(3)  # 6 short messages
    tokenizer = MockTokenizer()

    truncated = mod.truncate_conversation(
        messages, tokenizer, max_input_tokens=100000, mode="keep_recent", min_turns=2
    )
    assert truncated == messages
```

- [ ] **Step 6: Run truncation tests to verify they fail**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py -k "truncate" -v
```
Expected: 6 FAIL with `AttributeError: module 'prepare_codex_dataset' has no attribute 'truncate_conversation'`

- [ ] **Step 7: Write truncation implementation**

Append to `prepare_codex_dataset.py`:

```python
def truncate_conversation(
    messages: list[dict],
    tokenizer,
    max_input_tokens: int,
    mode: str = "keep_recent",
    min_turns: int = 3,
) -> list[dict]:
    """Truncate a conversation to fit within max_input_tokens.

    Args:
        messages: List of {"role": ..., "content": ...} dicts.
        tokenizer: HuggingFace tokenizer or object with .encode(text) method.
        max_input_tokens: Maximum total tokens allowed.
        mode: "keep_recent", "keep_bookends", or "strict_pair".
        min_turns: Minimum number of user+assistant pairs to retain.

    Returns:
        Truncated messages list.
    """
    if not messages:
        return []

    token_counts = [_tokenize(tokenizer, m["content"]) for m in messages]

    if sum(token_counts) <= max_input_tokens:
        return list(messages)

    min_messages = min_turns * 2  # each turn = user + assistant

    if mode == "keep_recent":
        return _truncate_keep_recent(messages, token_counts, max_input_tokens, min_messages)
    elif mode == "keep_bookends":
        return _truncate_keep_bookends(messages, token_counts, max_input_tokens, min_messages)
    elif mode == "strict_pair":
        return _truncate_strict_pair(messages, token_counts, max_input_tokens)
    else:
        raise ValueError(f"Unknown truncation mode: {mode}")


def _truncate_keep_recent(
    messages: list[dict],
    token_counts: list[int],
    max_tokens: int,
    min_messages: int,
) -> list[dict]:
    """Keep the most recent messages that fit, plus the first message(s).

    If messages[0] is a system role, also keeps messages[1] (first user)
    to maintain correct role alternation.
    """
    # Determine which prefix messages must always be kept
    must_keep = [0]
    if messages[0]["role"] == "system" and len(messages) > 1:
        must_keep.append(1)  # first user message after system prompt

    must_keep_n = sum(token_counts[i] for i in must_keep)
    remaining = max_tokens - must_keep_n

    # Build from the back, after the must-keep prefix
    start_from = max(must_keep) + 1
    kept_indices = list(must_keep)
    total = 0
    for i in range(len(messages) - 1, start_from - 1, -1):
        n = token_counts[i]
        if total + n > remaining and len(kept_indices) >= min_messages:
            break
        kept_indices.append(i)
        total += n

    kept_indices.sort()
    return [messages[i] for i in kept_indices]


def _truncate_keep_bookends(
    messages: list[dict],
    token_counts: list[int],
    max_tokens: int,
    min_messages: int,
) -> list[dict]:
    """Keep first message + last 2 turns. Fill middle from the back."""
    if len(messages) <= 4:
        return list(messages)

    first = (0, token_counts[0])
    last_four = list(range(max(1, len(messages) - 4), len(messages)))

    # Reserve space for first + last 4
    reserved = first[1] + sum(token_counts[i] for i in last_four)
    remaining = max_tokens - reserved

    middle = []
    middle_total = 0
    for i in range(len(messages) - 5, 0, -1):
        n = token_counts[i]
        if middle_total + n > remaining:
            break
        middle.append(i)
        middle_total += n

    indices = [0] + sorted(middle) + last_four
    return [messages[i] for i in indices]


def _truncate_strict_pair(
    messages: list[dict],
    token_counts: list[int],
    max_tokens: int,
) -> list[dict]:
    """Cut at the last complete user-assistant pair that fits, front-to-back."""
    cumulative = 0
    last_good_end = 2  # at least first user + first assistant

    for i, n in enumerate(token_counts):
        cumulative += n
        if cumulative > max_tokens:
            break
        if messages[i]["role"] == "assistant":
            last_good_end = i + 1

    return messages[:last_good_end]
```

- [ ] **Step 8: Run all truncation tests**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py -k "truncate" -v
```
Expected: 6 PASS

- [ ] **Step 9: Run all tests**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py -v
```
Expected: all tests PASS (skip test_infer_profile_from_config if model unavailable)

- [ ] **Step 10: Commit**

```bash
git add benchmarks/004-validation/prepare_codex_dataset.py benchmarks/004-validation/tests/
git commit -m "feat: add model profile loading and truncation to prepare_codex_dataset.py

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 4: prepare_codex_dataset.py — CLI and main pipeline

**Files:**
- Modify: `benchmarks/004-validation/prepare_codex_dataset.py`
- Modify: `benchmarks/004-validation/tests/test_prepare_codex_dataset.py`

- [ ] **Step 1: Write failing integration test for the full pipeline**

```python
def test_full_pipeline_synthetic_input(tmp_path):
    """End-to-end test with a small synthetic Codex trace."""
    import subprocess

    input_data = [
        {"conversations": [
            {"from": "human", "value": "<permissions instructions>\nfs\n</permissions instructions>\n<skills_instructions>\nskills\n</skills_instructions>\n<environment_context>\n  <cwd>/app</cwd>\n</environment_context>\n\n\"# Title: Fix bug\n\n## Description\n\nThe bug is ...\""},
            {"from": "gpt", "value": "Lorem ipsum dolor sit amet."},
            {"from": "human", "value": "Command: ls\nOutput:\nfile1.txt"},
            {"from": "gpt", "value": "Lorem ipsum dolor."},
            {"from": "human", "value": "Command: cat file1.txt\nOutput:\nhello world"},
            {"from": "gpt", "value": "Lorem ipsum amet."},
            {"from": "human", "value": "Command: rm file1.txt\nOutput:\n"},
            {"from": "gpt", "value": "Lorem ipsum sit."},
        ]},
        {"conversations": [
            {"from": "human", "value": "<permissions instructions>\nfs\n</permissions instructions>\n<skills_instructions>\nskills\n</skills_instructions>\n<environment_context>\n  <cwd>/app</cwd>\n</environment_context>\n\n\"# Title: Add feature\n\n## Description\n\nAdd new API."},
            {"from": "gpt", "value": "Lorem ipsum dolor."},
            {"from": "human", "value": "Command: pwd\nOutput:\n/app"},
            {"from": "gpt", "value": "Lorem ipsum amet."},
        ]}
    ]

    input_file = tmp_path / "test_input.json"
    output_file = tmp_path / "test_output.json"
    with open(input_file, "w") as f:
        json.dump(input_data, f)

    # Run the script
    result = subprocess.run(
        [
            sys.executable, "-m", "prepare_codex_dataset",
            "--input", str(input_file),
            "--output", str(output_file),
            "--model", "Qwen3-8B",
            "--max-trials", "2",
            "--subset", "random",
            "--seed", "42",
        ],
        capture_output=True, text=True, cwd=str(Path(__file__).parent.parent),
    )
    assert result.returncode == 0, f"Script failed:\n{result.stderr}"

    # Verify output
    with open(output_file) as f:
        output = json.load(f)

    assert len(output) == 2
    for item in output:
        assert "id" in item
        assert "messages" in item
        assert len(item["messages"]) >= 2
        # First message should be system
        assert item["messages"][0]["role"] == "system"
        # Roles must alternate: system -> user -> assistant -> user -> ...
        roles = [m["role"] for m in item["messages"]]
        # After system, everything should alternate user/assistant starting with user
        rest_roles = roles[1:]
        for j, role in enumerate(rest_roles):
            expected = "user" if j % 2 == 0 else "assistant"
            assert role == expected, f"Role mismatch at position {j+1}: expected {expected}, got {role}"


def test_full_pipeline_min_turns_filter():
    """Trials with too few turns should be filtered out."""
    import subprocess
    import tempfile

    # Create a trial with only 2 turns (1 user+assistant pair)
    input_data = [
        {"conversations": [
            {"from": "human", "value": "<permissions instructions>\nfs\n</permissions instructions>\n<skills_instructions>\nskills\n</skills_instructions>\n<environment_context>\n  <cwd>/app</cwd>\n</environment_context>\n\n\"# Title: Tiny fix\n\n## Description\n\nSimple."},
            {"from": "gpt", "value": "Lorem."},
        ]}
    ]

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(input_data, f)
        input_path = f.name

    output_path = input_path.replace(".json", "_out.json")
    result = subprocess.run(
        [sys.executable, "-m", "prepare_codex_dataset",
         "--input", input_path, "--output", output_path,
         "--model", "Qwen3-8B", "--max-trials", "10"],
        capture_output=True, text=True,
        cwd=str(Path(__file__).parent.parent),
    )
    # 1 user turn means after conversion: system + user + assistant = 3 messages
    # That's 1 user turn (task desc) + 1 assistant = 1 complete turn
    # min_turns=3 means this gets filtered out
    assert result.returncode == 0
    with open(output_path) as f:
        output = json.load(f)
    assert len(output) == 0  # filtered out

    Path(input_path).unlink()
    Path(output_path).unlink()
```

- [ ] **Step 2: Run integration test to verify it fails**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py::test_full_pipeline_synthetic_input -v
```
Expected: FAIL (module not runnable as `-m` yet)

- [ ] **Step 3: Write CLI and main()**

Append to `prepare_codex_dataset.py`:

```python
import argparse
import random
import statistics


def count_user_turns(messages: list[dict]) -> int:
    """Count user turns (excludes system messages)."""
    return sum(1 for m in messages if m["role"] == "user")


def validate_messages(messages: list[dict]) -> list[str]:
    """Validate message list. Returns list of error messages (empty = valid)."""
    errors = []
    if not messages:
        errors.append("Empty messages list")
        return errors

    # Check roles alternate correctly
    roles = [m["role"] for m in messages]

    # First message can be system or user
    if roles[0] not in ("system", "user"):
        errors.append(f"First message must be system or user, got '{roles[0]}'")

    # After system, the rest must alternate user/assistant starting with user
    if roles[0] == "system":
        expected = "user"
        start = 1
    else:
        expected = "user"
        start = 0

    for i in range(start, len(roles)):
        if roles[i] != expected:
            errors.append(f"Message {i}: expected '{expected}', got '{roles[i]}'")
        expected = "assistant" if expected == "user" else "user"

    # No empty content
    for i, m in enumerate(messages):
        if not m["content"].strip():
            errors.append(f"Message {i} has empty content")

    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Codex SWE-bench Pro traces for vLLM multi-turn benchmark"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to codex_swebenchpro.json"
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to output ShareGPT-formatted JSON"
    )
    parser.add_argument(
        "--model", default=None,
        help="Model name (looked up in config/model_profiles.json)"
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Path to model for auto-deriving profile from config.json"
    )
    parser.add_argument(
        "--max-input-tokens", type=int, default=None,
        help="Override max_input_tokens from profile"
    )
    parser.add_argument(
        "--truncation-mode", default=None,
        choices=["keep_recent", "keep_bookends", "strict_pair"],
        help="Override truncation mode from profile"
    )
    parser.add_argument(
        "--max-trials", type=int, default=50,
        help="Maximum number of trials to include"
    )
    parser.add_argument(
        "--subset", default="random",
        choices=["random", "longest", "shortest"],
        help="Trial selection strategy"
    )
    parser.add_argument(
        "--filter-plan-updates", action="store_true",
        help="Filter out 'Plan updated' messages"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for subset selection"
    )
    args = parser.parse_args()

    # Resolve parameters
    params = resolve_truncation_params(
        model=args.model,
        model_path=args.model_path,
        max_input_tokens=args.max_input_tokens,
        truncation_mode=args.truncation_mode,
    )

    print(f"Loading tokenizer from {params['tokenizer_path']}...")
    tokenizer = AutoTokenizer.from_pretrained(
        params["tokenizer_path"], trust_remote_code=True
    )

    print(f"Loading dataset from {args.input}...")
    raw_data = load_raw_dataset(args.input)
    print(f"  Total trials: {len(raw_data)}")

    # Convert, truncate, validate
    candidates = []
    for idx, item in enumerate(raw_data):
        messages = convert_codex_to_openai(item["conversations"])

        if args.filter_plan_updates:
            messages = [
                m for m in messages
                if not (m["role"] == "user" and m["content"].strip() == "Plan updated")
            ]

        truncated = truncate_conversation(
            messages, tokenizer,
            max_input_tokens=params["max_input_tokens"],
            mode=params["truncation_mode"],
            min_turns=params["min_turns"],
        )

        errors = validate_messages(truncated)
        if errors:
            print(f"  Trial {idx}: validation failed: {errors[:3]}")
            continue

        user_turns = count_user_turns(truncated)
        if user_turns < params["min_turns"]:
            continue

        total_tokens = sum(
            _tokenize(tokenizer, m["content"]) for m in truncated
        )
        candidates.append({
            "idx": idx,
            "user_turns": user_turns,
            "total_tokens": total_tokens,
            "messages": truncated,
        })

    print(f"  Valid trials: {len(candidates)}")

    # Subset selection
    random.seed(args.seed)
    if args.subset == "longest":
        candidates.sort(key=lambda x: -x["user_turns"])
    elif args.subset == "shortest":
        candidates.sort(key=lambda x: x["user_turns"])
    else:  # random
        random.shuffle(candidates)

    selected = candidates[: args.max_trials]

    # Build output
    output_data = []
    for rank, cand in enumerate(selected):
        output_data.append({
            "id": f"SWEBENCH_{rank:03d}",
            "messages": cand["messages"],
        })

    with open(args.output, "w") as f:
        json.dump(output_data, f)

    # Stats
    turn_counts = [c["user_turns"] for c in selected]
    token_counts = [c["total_tokens"] for c in selected]
    first_msg_tokens = [
        _tokenize(tokenizer, s["messages"][0]["content"])
        for s in output_data
    ]

    print(f"\n{'='*60}")
    print(f"Dataset prepared: {args.output}")
    print(f"{'='*60}")
    print(f"  Model: {args.model or args.model_path}")
    print(f"  Truncation: mode={params['truncation_mode']}, "
          f"max_input_tokens={params['max_input_tokens']}")
    print(f"  Selected trials: {len(selected)}")
    print(f"  User turns per trial:")
    print(f"    min={min(turn_counts)}, max={max(turn_counts)}, "
          f"mean={statistics.mean(turn_counts):.1f}, "
          f"median={statistics.median(turn_counts):.0f}")
    print(f"  Total tokens per trial:")
    print(f"    min={min(token_counts)}, max={max(token_counts)}, "
          f"mean={statistics.mean(token_counts):.0f}")
    if first_msg_tokens:
        print(f"  First message tokens (system prompt):")
        print(f"    min={min(first_msg_tokens)}, max={max(first_msg_tokens)}, "
              f"mean={statistics.mean(first_msg_tokens):.0f}")
    print(f"  Total user requests: {sum(turn_counts)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run integration test**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_prepare_codex_dataset.py::test_full_pipeline_synthetic_input tests/test_prepare_codex_dataset.py::test_full_pipeline_min_turns_filter -v
```
Expected: 2 PASS

- [ ] **Step 5: Smoke test with real data (small subset)**

```bash
cd benchmarks/004-validation && python prepare_codex_dataset.py \
    --input ../../data/codex_swebenchpro_traces/codex_swebenchpro.json \
    --output data/smoke_test_5trials.json \
    --model Qwen3-8B \
    --max-trials 5 \
    --subset random \
    --seed 42
```
Expected: Output confirms ~5 trials selected, stats printed.

- [ ] **Step 6: Commit**

```bash
git add benchmarks/004-validation/prepare_codex_dataset.py \
        benchmarks/004-validation/tests/test_prepare_codex_dataset.py \
        benchmarks/004-validation/data/.gitkeep
git commit -m "feat: add CLI and main pipeline to prepare_codex_dataset.py

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 5: scripts/scrape_metrics.py — Prometheus metrics scraper

**Files:**
- Create: `benchmarks/004-validation/scripts/scrape_metrics.py`
- Create: `benchmarks/004-validation/tests/test_scrape_metrics.py`

- [ ] **Step 1: Write failing test for Prometheus text parser**

```python
# benchmarks/004-validation/tests/test_scrape_metrics.py
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import scrape_metrics as mod


PROMETHEUS_SAMPLE = """# HELP vllm:mooncake_store_operation_total Number of Mooncake store communication operations.
# TYPE vllm:mooncake_store_operation_total counter
vllm:mooncake_store_operation_total{engine="0",model_name="Qwen3-8B",operation="lookup_exists",status="ok"} 1234.0
vllm:mooncake_store_operation_total{engine="0",model_name="Qwen3-8B",operation="lookup_exists",status="error"} 5.0
vllm:mooncake_store_operation_total{engine="0",model_name="Qwen3-8B",operation="load_get",status="ok"} 567.0
vllm:mooncake_store_operation_total{engine="0",model_name="Qwen3-8B",operation="save_put",status="ok"} 89.0
vllm:mooncake_store_operation_total{engine="0",model_name="Qwen3-8B",operation="save_exists",status="ok"} 1234.0
# HELP vllm:mooncake_store_operation_bytes_total Number of bytes transferred by Mooncake store operations.
# TYPE vllm:mooncake_store_operation_bytes_total counter
vllm:mooncake_store_operation_bytes_total{engine="0",model_name="Qwen3-8B",operation="load_get",status="ok"} 1.048576e+09
vllm:mooncake_store_operation_bytes_total{engine="0",model_name="Qwen3-8B",operation="save_put",status="ok"} 5.24288e+08
# HELP some_other_metric Not relevant
# TYPE some_other_metric gauge
some_other_metric 42.0
"""


def test_parse_prometheus_counters():
    counters = mod.parse_mooncake_metrics(PROMETHEUS_SAMPLE)
    assert "lookup_exists" in counters
    assert counters["lookup_exists"]["ok"] == 1234.0
    assert counters["lookup_exists"]["error"] == 5.0
    assert counters["load_get"]["ok"] == 567.0
    assert counters["save_put"]["ok"] == 89.0
    assert counters["save_exists"]["ok"] == 1234.0


def test_parse_prometheus_bytes():
    bytes_counters = mod.parse_mooncake_byte_metrics(PROMETHEUS_SAMPLE)
    assert bytes_counters["load_get"]["ok"] == 1_048_576_000.0
    assert bytes_counters["save_put"]["ok"] == 524_288_000.0


def test_compute_delta():
    prev = {"lookup_exists": {"ok": 100}, "load_get": {"ok": 50}}
    curr = {"lookup_exists": {"ok": 134}, "load_get": {"ok": 78}}
    delta = mod.compute_counter_delta(prev, curr)
    assert delta["lookup_exists"]["ok"] == 34
    assert delta["load_get"]["ok"] == 28


def test_compute_delta_new_operation():
    prev = {"lookup_exists": {"ok": 100}}
    curr = {"lookup_exists": {"ok": 134}, "load_get": {"ok": 5}}
    delta = mod.compute_counter_delta(prev, curr)
    assert delta["lookup_exists"]["ok"] == 34
    assert delta["load_get"]["ok"] == 5  # new operation, treat as delta
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_scrape_metrics.py -v
```
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write scrape_metrics.py**

```python
#!/usr/bin/env python3
"""Scrape Mooncake Store Prometheus metrics from vLLM instances.

Polls /metrics endpoints at a configurable interval and writes counter
deltas and histogram snapshots as JSONL for later analysis.
"""
import argparse
import json
import re
import signal
import sys
import time
from datetime import datetime
from typing import Any

import requests

MOONCAKE_METRIC_PREFIXES = [
    "vllm:mooncake_store_operation_total",
    "vllm:mooncake_store_operation_keys_total",
    "vllm:mooncake_store_operation_bytes_total",
    "vllm:mooncake_store_operation_failed_keys_total",
    "vllm:mooncake_store_operation_time_seconds",
]

# Regex to parse Prometheus metric lines
# Matches: metric_name{label1="val1",label2="val2"} value
METRIC_LINE_RE = re.compile(
    r'^(vllm:mooncake_store_\w+)\{.*?operation="(\w+)".*?status="(\w+)".*?\}\s+([0-9.e+\-]+)'
)


def parse_mooncake_metrics(text: str) -> dict[str, dict[str, float]]:
    """Parse Prometheus text format, extracting mooncake_store counters.

    Returns: {operation: {status: value}}
    """
    counters: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:mooncake_store_operation_total{"):
            continue
        m = METRIC_LINE_RE.match(line)
        if not m:
            continue
        _metric_name, operation, status, value = m.groups()
        if operation not in counters:
            counters[operation] = {}
        counters[operation][status] = float(value)
    return counters


def parse_mooncake_byte_metrics(text: str) -> dict[str, dict[str, float]]:
    """Parse Prometheus text format, extracting mooncake_store byte counters."""
    byte_re = re.compile(
        r'^vllm:mooncake_store_operation_bytes_total\{.*?operation="(\w+)".*?status="(\w+)".*?\}\s+([0-9.e+\-]+)'
    )
    counters: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        m = byte_re.match(line)
        if not m:
            continue
        operation, status, value = m.groups()
        if operation not in counters:
            counters[operation] = {}
        counters[operation][status] = float(value)
    return counters


def parse_mooncake_histograms(text: str) -> dict[str, dict[str, int]]:
    """Parse Prometheus histogram _bucket lines for mooncake_store operation times.

    Returns: {operation: {le_value: cumulative_count}}
    """
    hist_re = re.compile(
        r'^vllm:mooncake_store_operation_time_seconds_bucket\{.*?operation="(\w+)".*?le="([0-9.e+\-]+)".*?\}\s+([0-9.e+\-]+)'
    )
    histograms: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        m = hist_re.match(line)
        if not m:
            continue
        operation, le_val, count = m.groups()
        if operation not in histograms:
            histograms[operation] = {}
        histograms[operation][le_val] = int(float(count))
    return histograms


def compute_counter_delta(
    prev: dict[str, dict[str, float]],
    curr: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Compute delta between two counter snapshots.

    If prev is empty (first scrape), returns curr as-is.
    """
    delta: dict[str, dict[str, float]] = {}
    for op, statuses in curr.items():
        delta[op] = {}
        for status, value in statuses.items():
            prev_val = prev.get(op, {}).get(status, 0.0)
            delta[op][status] = value - prev_val
    return delta


def scrape_port(port: int, timeout: float = 5.0) -> dict[str, Any]:
    """Scrape a single vLLM instance's /metrics endpoint.

    Returns dict with counters, bytes, and histograms.
    """
    url = f"http://127.0.0.1:{port}/metrics"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    text = resp.text

    return {
        "counters": parse_mooncake_metrics(text),
        "bytes": parse_mooncake_byte_metrics(text),
        "histograms": parse_mooncake_histograms(text),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Scrape Mooncake Store Prometheus metrics from vLLM"
    )
    parser.add_argument(
        "--ports", required=True,
        help="Comma-separated list of vLLM ports (e.g. 8192,8193,8194)"
    )
    parser.add_argument(
        "--interval", type=float, default=5.0,
        help="Scrape interval in seconds (default: 5)"
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to output JSONL file"
    )
    args = parser.parse_args()

    ports = [int(p.strip()) for p in args.ports.split(",")]
    print(f"Scraping ports {ports} every {args.interval}s → {args.output}")

    # Baseline counter values (cumulative)
    prev_gauges: dict[int, dict] = {p: {"counters": {}, "bytes": {}} for p in ports}

    running = True

    def handle_signal(signum, frame):
        nonlocal running
        print(f"\nReceived signal {signum}, shutting down...")
        running = False

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    with open(args.output, "w") as f:
        while running:
            ts = time.time()
            for port in ports:
                try:
                    data = scrape_port(port)
                except Exception as e:
                    print(f"  [{datetime.now().isoformat()}] port {port}: ERROR {e}")
                    continue

                # Compute counter deltas
                counters_delta = compute_counter_delta(
                    prev_gauges[port]["counters"], data["counters"]
                )
                bytes_delta = compute_counter_delta(
                    prev_gauges[port]["bytes"], data["bytes"]
                )

                # Update baseline
                prev_gauges[port]["counters"] = data["counters"]
                prev_gauges[port]["bytes"] = data["bytes"]

                record = {
                    "ts": ts,
                    "port": port,
                    "counters": counters_delta,
                    "bytes": bytes_delta,
                    "histograms": data["histograms"],
                }
                f.write(json.dumps(record) + "\n")

            f.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_scrape_metrics.py -v
```
Expected: 4 PASS

- [ ] **Step 5: Commit**

```bash
git add benchmarks/004-validation/scripts/scrape_metrics.py \
        benchmarks/004-validation/tests/test_scrape_metrics.py
git commit -m "feat: add scrape_metrics.py for Prometheus metrics collection

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 6: scripts/parse_kv_transfer_logs.py — KV transfer log parser

**Files:**
- Create: `benchmarks/004-validation/scripts/parse_kv_transfer_logs.py`
- Create: `benchmarks/004-validation/tests/test_parse_kv_transfer_logs.py`

- [ ] **Step 1: Write failing test**

```python
# benchmarks/004-validation/tests/test_parse_kv_transfer_logs.py
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import parse_kv_transfer_logs as mod


SAMPLE_LOG_LINES = [
    "2026-05-11 10:30:01,500 INFO: KV Transfer metrics: save_exists_count=12, save_exists_avg_ms=0.651, save_exists_p90_ms=2.003, save_exists_total_keys=1778, save_exists_total_bytes=0, save_exists_failed_keys=0, save_exists_error_count=0, save_put_count=12, save_put_avg_ms=54.574, save_put_p90_ms=86.983, save_put_total_keys=940, save_put_total_bytes=8870952960, save_put_failed_keys=0, save_put_error_count=0\n",
    "2026-05-11 10:30:11,500 INFO: KV Transfer metrics: lookup_exists_count=34, lookup_exists_avg_ms=1.234, lookup_exists_p90_ms=3.456, lookup_exists_total_keys=340, lookup_exists_total_bytes=0, lookup_exists_failed_keys=0, lookup_exists_error_count=0, load_get_count=28, load_get_avg_ms=12.345, load_get_p90_ms=25.678, load_get_total_keys=280, load_get_total_bytes=1234567890, load_get_failed_keys=0, load_get_error_count=0\n",
    "2026-05-11 10:30:11,501 INFO: Some other log line that should be ignored\n",
    "2026-05-11 10:30:21,500 INFO: KV Transfer metrics: save_exists_count=8, save_exists_avg_ms=0.500, save_exists_p90_ms=1.500, save_exists_total_keys=1200, save_exists_total_bytes=0, save_exists_failed_keys=0, save_exists_error_count=0\n",
]


def test_parse_kv_transfer_line():
    records = mod.parse_log_line(SAMPLE_LOG_LINES[0])
    assert len(records) >= 2  # save_exists and save_put

    # Find save_put record
    save_put = [r for r in records if r["operation"] == "save_put"]
    assert len(save_put) >= 1
    assert save_put[0]["count"] == 12
    assert save_put[0]["avg_ms"] == 54.574
    assert save_put[0]["p90_ms"] == 86.983
    assert save_put[0]["total_keys"] == 940
    assert save_put[0]["total_bytes"] == 8870952960


def test_parse_kv_transfer_line_lookup():
    records = mod.parse_log_line(SAMPLE_LOG_LINES[1])
    lookup = [r for r in records if r["operation"] == "lookup_exists"]
    assert len(lookup) == 1
    assert lookup[0]["count"] == 34
    assert lookup[0]["avg_ms"] == 1.234

    load_get = [r for r in records if r["operation"] == "load_get"]
    assert len(load_get) == 1
    assert load_get[0]["count"] == 28
    assert load_get[0]["total_bytes"] == 1234567890


def test_parse_log_line_ignores_non_kv_transfer():
    records = mod.parse_log_line(SAMPLE_LOG_LINES[2])
    assert records == []


def test_process_log_files():
    """Integration test with multiple log files."""
    # Write temp log files
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        inst1_log = Path(tmpdir) / "vllm_inst_8192.log"
        inst2_log = Path(tmpdir) / "vllm_inst_8193.log"

        inst1_log.write_text(SAMPLE_LOG_LINES[0] + SAMPLE_LOG_LINES[1])
        inst2_log.write_text(SAMPLE_LOG_LINES[3])

        output = io.StringIO()
        mod.process_logs(
            log_pattern=str(Path(tmpdir) / "vllm_inst_*.log"),
            output_file=output,
        )

        output.seek(0)
        reader = csv.DictReader(output)
        rows = list(reader)

        # Should have rows for both instances
        ports = set(row["port"] for row in rows)
        assert "8192" in ports
        assert "8193" in ports

        # Verify column names
        expected_cols = {
            "timestamp", "port", "operation",
            "count", "avg_ms", "p90_ms", "total_keys",
            "total_bytes", "failed_keys", "error_count",
        }
        assert expected_cols.issubset(set(reader.fieldnames))
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_parse_kv_transfer_logs.py -v
```
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write parse_kv_transfer_logs.py**

```python
#!/usr/bin/env python3
"""Parse KV Transfer metrics from vLLM log files into CSV.

Extracts "KV Transfer metrics: ..." lines from vLLM instance logs and
outputs a CSV with per-operation, per-metric time series data.
"""
import argparse
import csv
import glob
import re
import sys
from datetime import datetime

KV_TRANSFER_LINE_RE = re.compile(r'KV Transfer metrics: (.+)')
FIELD_RE = re.compile(
    r'(\w+)_(count|avg_ms|p90_ms|total_keys|total_bytes|failed_keys|error_count)=([0-9.]+)'
)
TIMESTAMP_RE = re.compile(r'^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})')
PORT_FROM_FILENAME_RE = re.compile(r'(\d{4,5})')


CSV_COLUMNS = [
    "timestamp", "port", "operation",
    "count", "avg_ms", "p90_ms", "total_keys",
    "total_bytes", "failed_keys", "error_count",
]


def extract_port_from_filename(filepath: str) -> str:
    """Try to extract port number from log filename."""
    m = PORT_FROM_FILENAME_RE.search(filepath)
    return m.group(1) if m else "unknown"


def parse_log_line(line: str) -> list[dict]:
    """Parse a single log line for KV Transfer metrics.

    Returns a list of per-operation records, or empty list if
    the line doesn't contain KV Transfer metrics.
    """
    m = KV_TRANSFER_LINE_RE.search(line)
    if not m:
        return []

    # Extract timestamp
    ts_match = TIMESTAMP_RE.match(line)
    timestamp = ts_match.group(1) if ts_match else ""

    # Parse all operation=metric=value triples
    records: dict[str, dict] = {}  # operation -> {metric: value}
    metrics_str = m.group(1)
    for fm in FIELD_RE.finditer(metrics_str):
        operation, metric, value = fm.groups()
        if operation not in records:
            records[operation] = {"operation": operation}
        records[operation][metric] = float(value) if "." in value else int(value)

    for rec in records.values():
        rec["timestamp"] = timestamp
        # Fill missing metrics with 0
        for col in CSV_COLUMNS:
            if col not in rec:
                rec[col] = 0

    return list(records.values())


def process_logs(log_pattern: str, output_file) -> None:
    """Process all log files matching the pattern."""
    log_files = sorted(glob.glob(log_pattern))
    if not log_files:
        print(f"No log files matched pattern: {log_pattern}", file=sys.stderr)
        return

    print(f"Processing {len(log_files)} log files...")

    writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
    writer.writeheader()

    total_records = 0
    for log_path in log_files:
        port = extract_port_from_filename(log_path)
        file_records = 0
        with open(log_path) as f:
            for line in f:
                records = parse_log_line(line)
                for rec in records:
                    rec["port"] = port
                    writer.writerow(rec)
                    file_records += 1
        print(f"  {log_path}: {file_records} records")
        total_records += file_records

    print(f"Total: {total_records} records")


def main():
    parser = argparse.ArgumentParser(
        description="Parse KV Transfer metrics from vLLM log files"
    )
    parser.add_argument(
        "--logs", required=True,
        help="Glob pattern for vLLM log files (e.g. 'logs/vllm_inst*.log')"
    )
    parser.add_argument(
        "--output", default="-",
        help="Output CSV path (default: stdout)"
    )
    args = parser.parse_args()

    if args.output == "-":
        process_logs(args.logs, sys.stdout)
    else:
        with open(args.output, "w", newline="") as f:
            process_logs(args.logs, f)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_parse_kv_transfer_logs.py -v
```
Expected: 4 PASS

- [ ] **Step 5: Commit**

```bash
git add benchmarks/004-validation/scripts/parse_kv_transfer_logs.py \
        benchmarks/004-validation/tests/test_parse_kv_transfer_logs.py
git commit -m "feat: add parse_kv_transfer_logs.py for KV transfer log analysis

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 7: Integration smoke test with real data

**Files:**
- Create: `benchmarks/004-validation/tests/test_integration.py`

- [ ] **Step 1: Write integration smoke test**

```python
# benchmarks/004-validation/tests/test_integration.py
"""Smoke tests that verify all scripts work together on real data."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


REAL_DATASET = Path(__file__).parent.parent.parent.parent / "data" / "codex_swebenchpro_traces" / "codex_swebenchpro.json"


def test_prepare_with_real_data():
    """Smoke test: prepare 5 real trials and verify output structure."""
    if not REAL_DATASET.exists():
        import pytest
        pytest.skip(f"Dataset not found: {REAL_DATASET}")

    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "test_5trials.json"
        result = subprocess.run(
            [
                sys.executable, "prepare_codex_dataset.py",
                "--input", str(REAL_DATASET),
                "--output", str(output),
                "--model", "Qwen3-8B",
                "--max-trials", "5",
                "--subset", "random",
                "--seed", "42",
            ],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent),
        )
        assert result.returncode == 0, f"Failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

        with open(output) as f:
            data = json.load(f)

        assert len(data) > 0
        for item in data:
            assert "id" in item
            assert "messages" in item
            assert len(item["messages"]) >= 2
            roles = [m["role"] for m in item["messages"]]
            # Verify system prompt extraction
            if roles[0] == "system":
                assert "</environment_context>" in item["messages"][0]["content"]
            # Verify alternating roles after system
            rest = roles[1:] if roles[0] == "system" else roles
            expected = "user"
            for r in rest:
                assert r == expected, f"Expected {expected}, got {r}"
                expected = "assistant" if expected == "user" else "user"

        # Verify stdout has stats
        assert "Dataset prepared:" in result.stdout
        assert "Selected trials:" in result.stdout


def test_scrape_metrics_smoke():
    """Verify scrape_metrics module can be imported and parser works."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import scrape_metrics

    # Test with empty metrics
    result = scrape_metrics.parse_mooncake_metrics("")
    assert result == {}

    # Test with garbage
    result = scrape_metrics.parse_mooncake_metrics("not a metric\nother stuff\n")
    assert result == {}


def test_parse_kv_transfer_smoke():
    """Verify parse_kv_transfer_logs module can be imported and parser works."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import parse_kv_transfer_logs

    # Test with non-matching line
    result = parse_kv_transfer_logs.parse_log_line("some random log line")
    assert result == []

    # Test with valid line
    result = parse_kv_transfer_logs.parse_log_line(
        "2026-05-11 10:30:01 INFO: KV Transfer metrics: save_exists_count=1, save_exists_avg_ms=0.5, save_exists_p90_ms=1.0, save_exists_total_keys=100, save_exists_total_bytes=0, save_exists_failed_keys=0, save_exists_error_count=0\n"
    )
    assert len(result) == 1
    assert result[0]["operation"] == "save_exists"
    assert result[0]["count"] == 1
    assert result[0]["avg_ms"] == 0.5
```

- [ ] **Step 2: Run integration smoke test**

```bash
cd benchmarks/004-validation && python -m pytest tests/test_integration.py -v
```
Expected: 3 PASS (or SKIP if real dataset not found)

- [ ] **Step 3: Run ALL tests**

```bash
cd benchmarks/004-validation && python -m pytest tests/ -v
```
Expected: all tests PASS (1-2 SKIP for model-dependent tests)

- [ ] **Step 4: Commit**

```bash
git add benchmarks/004-validation/tests/test_integration.py
git commit -m "test: add integration smoke tests for all 004-validation scripts

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Verification Checklist

Run these before claiming the plan is complete:

- [ ] `cd benchmarks/004-validation && python -m pytest tests/ -v` — all tests pass
- [ ] `python prepare_codex_dataset.py --input ../../data/codex_swebenchpro_traces/codex_swebenchpro.json --output data/smoke_test_5trials.json --model Qwen3-8B --max-trials 5 --seed 42` — produces valid ShareGPT JSON
- [ ] `python scripts/scrape_metrics.py --help` — prints usage
- [ ] `python scripts/parse_kv_transfer_logs.py --help` — prints usage
