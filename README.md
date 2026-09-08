# art-email-search-agent

Teach a small open-weight model (Qwen 2.5 7B by default) to answer questions
by **searching an inbox with tools**, using reinforcement learning with
[ART — Agent Reinforcement Trainer](https://github.com/OpenPipe/ART):
GRPO for the policy update and **RULER** (Relative Universal LLM-Elicited
Rewards) as the reward signal, so no hand-written reward function is needed.

The agent gets three tools — `search_inbox`, `read_email`,
`return_final_answer` — and a question such as *"How much is the March 2024
invoice from Northwind Supplies?"*. It has to choose good keywords, pick the
right email out of several near-identical ones, read it, and report the exact
value with its source. Everything runs locally (vLLM serves the model, Unsloth
trains the LoRA adapter); the only external call is the LLM judge, which can
itself be a local model.

The whole pipeline — inbox, tools, rollout, rewards, judge plumbing — also
runs **without a GPU or any API key** against a scripted stand-in policy, so
the environment can be developed and tested on a laptop before spending GPU
time.

## Why this approach

Fine-tuning an agent with RL normally stalls on the reward function: every new
task needs labeled answers, test suites or a bespoke scoring script, and the
edge cases never end. RULER sidesteps that:

1. let the agent attempt each task several times;
2. show *all* attempts at the same task to an LLM judge and ask it to score
   them **relative to each other** — a comparison LLMs make far more
   consistently than an absolute "rate this 0–10";
3. feed those relative scores to GRPO, which normalises rewards within the
   group anyway, so only the ordering matters.

Multi-turn tool use is where this pays off. Most RL setups target one prompt →
one reply; a research agent searches, reads, backtracks and finally answers,
and the judge sees the whole trajectory. ART is built around exactly that
loop: the rollout is an ordinary `async` function that talks to the model
through an OpenAI-compatible client, and the framework handles gathering
trajectories, scoring groups, training the adapter and hot-swapping it back
into the inference server.

This repository also computes a *verifiable* independent reward for every
attempt (correct value, correct source, honesty about not knowing, turn
efficiency) so the judge's ranking can be checked against ground truth, and
so training can run judge-free with `--judge none`.

## Code map

| File | Responsibility |
| --- | --- |
| `inbox/corpus.py` | Deterministic synthetic inbox generator: ~200 emails for one owner (invoices, meeting syncs, flights, hotels, shipments, HR, subscriptions, deadlines, noise), each fact-bearing email with several look-alike distractors. Records the **facts** every email contains → verifiable answers. |
| `inbox/search.py` | `InboxDB`: SQLite store with FTS5 full-text search (BM25 ranking; LIKE fallback if FTS5 is unavailable). Implements the two read-only operations `search_inbox()` and `read_email()`. |
| `scenarios.py` | Turns facts into `Scenario` objects (question, reference answer, aliases, source id) with a stratified train/validation split and deterministic batching per step. |
| `tools.py` | OpenAI function-calling schemas for the three tools and `execute_tool()`, which runs a call against the DB and returns the JSON the model sees. |
| `rollout.py` | **The episode.** System prompt → tool-calling loop (≤ `max_turns`) → final answer. Records every message/choice in an ART `Trajectory`, tracks metrics (searches, reads, source found, turns) and computes the independent reward. Works with any object exposing `openai_client()` / `get_inference_name()`. |
| `judge.py` | `ruler_judge()` — ART's `ruler_score_group` (relative LLM judge). `heuristic_judge()` — offline stand-in with the same contract. `group_advantages()` — the GRPO within-group normalisation, for display. |
| `train.py` | **The training loop** with ART: `TrainableModel` + `LocalBackend` (vLLM + Unsloth), `gather_trajectory_groups(after_each=RULER)`, GRPO update, periodic validation, W&B logging. Resumes from the last checkpoint. |
| `evaluate.py` | Accuracy / hallucination / abstention / source-citation report for any OpenAI-compatible endpoint (hosted model, vLLM checkpoint) or the mock policy. |
| `mock_policy.py` | `MockModel`: scripted OpenAI-compatible policy with a `skill` knob, returning real `openai` response objects. Lets the full rollout path run on CPU with no keys. |
| `offline_demo.py` | CPU-only dry run: groups of attempts, independent vs. judge scores, GRPO advantages; `--compare` shows the reward separating weak from strong policies. |
| `trajectory_compat.py` | Uses `art.Trajectory` / `art.TrajectoryGroup` when ART is installed, otherwise minimal look-alikes so the offline path has no heavy dependencies. |
| `tests/` | Corpus consistency, search/tool behaviour, answer matching, rollout transcript shape, reward bounds, judge ordering. |

## How the pieces fit

```mermaid
flowchart LR
    subgraph ENV[Environment]
        C["inbox/corpus.py<br/>synthetic emails + facts"] --> DB[("inbox/search.py<br/>SQLite + FTS5")]
        C --> S["scenarios.py<br/>question / answer / source"]
    end

    subgraph STEP[One training step - train.py]
        S --> R["rollout.py<br/>system prompt + question"]
        R <-->|"chat.completions<br/>with tools"| V["vLLM serving<br/>current LoRA"]
        R <-->|"search_inbox / read_email"| DB
        R --> G["TrajectoryGroup<br/>K attempts per question"]
        G --> J["judge.py - RULER<br/>LLM ranks attempts<br/>relative to each other"]
        J --> A["GRPO<br/>normalise within group<br/>reinforce above-average"]
        A --> U["Unsloth LoRA update"]
        U -->|"hot-swap adapter"| V
    end

    G -.->|"independent reward<br/>verifiable metrics"| W["Weights and Biases logs / evaluate.py"]
```

The offline path swaps two boxes and keeps everything else: `mock_policy.py`
stands in for vLLM, `heuristic_judge` stands in for RULER.

## Run it

### 1. Offline (any machine, no keys)

```bash
pip install openai python-dotenv pytest      # or: pip install -r requirements.txt
python offline_demo.py                       # 4 questions x 4 attempts, judge scores + advantages
python offline_demo.py --compare             # accuracy vs. policy skill on the validation set
python evaluate.py --mock --skill 0.8        # the evaluation report against the scripted policy
pytest -q
```

Sample `offline_demo.py` group (one question, four attempts):

```
Q: How much is the June 2024 invoice from Tailspin Legal?
   reference answer: '$1,366.50'   source: m0024
 # turns srch read  ok src   indep  judge     adv  answer
 1     3    1    1   .   .   -1.06   0.30   -1.73  '$309.99'
 2     3    1    1   Y   Y    1.14   1.00   +0.60  '$1,366.50'
 3     3    1    1   Y   Y    1.14   1.00   +0.60  '$1,366.50'
 4     4    1    2   Y   Y    1.12   0.98   +0.53  '$1,366.50'
```

Attempt 1 read the wrong month's invoice and reported its amount — a confident
wrong answer, which the independent reward punishes hardest and the judge
ranks last; the GRPO advantage is strongly negative, so the policy is pushed
away from that behaviour and towards attempts 2–4.

### 2. Baseline a hosted model

```bash
cp .env.example .env         # add OPENAI_API_KEY
python evaluate.py --model gpt-4o-mini --limit 40
```

### 3. Train with ART (GPU)

```bash
pip install -r requirements.txt              # includes openpipe-art (vLLM, Unsloth, LiteLLM ...)
cp .env.example .env                         # OPENAI_API_KEY or OPENROUTER_API_KEY for the judge; WANDB_API_KEY optional

python train.py --steps 30 --groups-per-step 8 --rollouts-per-group 6 \
                --base-model Qwen/Qwen2.5-7B-Instruct --judge ruler --judge-model openai/o4-mini

# smaller GPU: --base-model Qwen/Qwen2.5-3B-Instruct --max-seq-length 8192
# fully local judge via Ollama: --judge-model ollama/qwen3:32b
# no judge at all (verifiable reward only): --judge none
```

`train.py` prints per-step accuracy, source-citation rate, mean turns and the
independent reward, and every `--eval-every` steps runs the validation set at
temperature 0. Checkpoints land under `.art/` (or `--art-path`).

### 4. Evaluate the trained adapter

Serve the checkpoint with vLLM (or keep the ART backend running) and point the
evaluator at it:

```bash
python evaluate.py --model email-agent-001 --base-url http://localhost:8000/v1 --api-key none
```

## Reward design

| Outcome | Independent reward |
| --- | --- |
| correct answer | `+1.0` |
| … and the source email cited | `+0.2` |
| honest "I don't know" | `0.0` |
| wrong answer (hallucination) | `-1.0` |
| no answer before the turn limit | `-0.5` |
| every turn used | `-0.02` |

Hallucinations are penalised below abstaining on purpose: a research agent
that confidently invents an invoice number is worse than one that says it
could not find it. With `--judge ruler` this reward is kept in
`metrics["independent_reward"]` for monitoring while the judge's relative
score drives training.

## Notes and limitations

- The inbox is synthetic and small (≈200 emails) so the project is
  self-contained and the answers are exactly verifiable; the original agent of
  this kind was trained on a large public corporate email corpus with
  synthetically generated questions. Swap `inbox/corpus.py` for a loader over
  your own mailbox export and the rest is unchanged.
- The mock policy is scripted, not learned — it exists to exercise the
  plumbing and to show how the reward separates good from bad behaviour, not to
  stand in for training results.
- RL fine-tuning needs a CUDA GPU; the judge needs an API key unless you point
  it at a local model.

## Upstream projects

- ART (Agent Reinforcement Trainer): https://github.com/OpenPipe/ART — RULER docs: https://art.openpipe.ai/fundamentals/ruler
- Example notebooks, including the email-search agent this project follows: https://github.com/openpipe/art-notebooks
- Write-ups: *RULER: Easy Mode for RL Rewards* (https://openpipe.ai/blog/ruler-easy-mode-for-rl-rewards) and *How We Built an Email Research Agent That Beats o3* (https://openpipe.ai/blog/art-e-mail-agent)
- vLLM (https://github.com/vllm-project/vllm) serves the policy; Unsloth (https://github.com/unslothai/unsloth) trains the LoRA adapter; GRPO comes from the DeepSeek-R1 line of work (https://arxiv.org/abs/2501.12948).
