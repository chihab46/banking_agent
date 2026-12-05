# Complete pipeline on the Google Cloud T4 VM

The training path uses QLoRA on `Qwen/Qwen3-4B-Instruct-2507`, then loads the
resulting LoRA adapter for inference on the same VM. The T4 configuration uses
4-bit NF4 weights, FP16 compute, batch size 1, gradient accumulation, and gradient
checkpointing. GPU fit and training speed must be verified by the smoke run.

The base model is configurable. It is a starting candidate, not a measured winner
on Darija. Training targets are normalized field values. Python still validates
them against customer text and computes status, missing fields, and replies.

The scripts do not call Hugging Face Inference Providers, upload training data,
publish weights, or enable an external experiment tracker. The public base model
and dependencies are downloaded to the VM. Training and inference use the VM's
compute and storage; they do not require Inference Providers credits. The trained
extractor also drives a Level 2 conversation and the Level 3 bank-action policy.

## Clone on the VM

After pushing the prepared changes to the repository, use your existing GitHub
access on the VM:

```bash
git clone https://github.com/chihab46/banking_agent.git
cd banking_agent
bash scripts/run_pipeline.sh --chat
```

If the repo is already cloned, pull the new changes in that checkout. Local
`.env` files, model weights, generated training splits, logs, and caches are
excluded from Git. The synthetic hackathon datasets remain in the repository;
their internal-use conditions are described in [the dataset card](data/DATASET_CARD.md).

Plan for about 30 GB of free disk for the Python environment, base-model cache,
and checkpoints. This is a planning estimate; cache placement and the model
chosen affect actual storage use. The training stack is separate from the
dependency-free API client.

Use an existing terminal session manager such as `tmux` for a long run so that
disconnecting SSH does not terminate training. The script stays attached to the
terminal and prints progress; it does not create a background cloud job.

## What the complete pipeline runs

The default command performs these stages in order:

1. Set up the virtual environment and check CUDA. A fingerprint avoids repeatedly
   reinstalling the same dependency setup on resume.
2. Run application checks, including Level 2/3 policy scenarios and the supplied
   simulated bank's action log, using temporary test logs.
3. Prepare and validate the training/validation split from the training file.
4. Run five optimizer steps on a small training subset to check GPU compatibility.
5. Generate and score development predictions from the base model.
6. Train the full QLoRA adapter, selecting checkpoints using held-out validation loss.
7. Generate and score development predictions from the trained adapter.
8. Write the comparison summary and, with `--chat`, open the Level 3 live demo.

The development set is used for reporting, not training or checkpoint selection.
Model quality is measured during your VM run; local test scores from controlled
responses are not model benchmarks.

Preview every command without installing dependencies, creating run artifacts,
or using a GPU:

```bash
bash scripts/run_pipeline.sh --dry-run
```

To use an environment already installed by `setup_t4.sh`:

```bash
bash scripts/run_pipeline.sh --skip-setup --chat
```

Options include `--epochs`, `--base-model`, `--max-length`, `--rank`,
`--gradient-accumulation`, `--save-steps`, and `--max-new-tokens`. The default run
directory is `runs/t4`; use `--run-dir runs/experiment-2` for another experiment.
`--skip-baseline` and `--skip-smoke` omit their respective stages if intentionally
not needed. Keep the same options when resuming.

## Limit fine-tuning time

For approximately one hour of main fine-tuning, with the baseline comparison omitted:

```bash
bash scripts/run_pipeline.sh --run-dir runs/budget-60 \
  --train-minutes 60 --skip-baseline --chat
```

`--train-minutes` accepts any finite positive number, including fractions. The timer
starts when the main trainer begins its loop, after model loading and tokenization.
It includes periodic validation/checkpoint time inside that loop. Installation,
downloads, the separate smoke training check, and downstream development predictions
and scoring are outside the budget. Epoch/step limits can finish training earlier.

This is a cooperative soft limit, not a hard process timeout: a running optimizer
step or validation operation finishes before the trainer stops. At the next completed
optimizer update, it saves a resumable checkpoint and skips starting another validation
sweep. Previously evaluated checkpoints remain eligible for best-model selection;
if none were evaluated, the current adapter is saved. Final saving can add time.

The adapter is usable even when fewer than the configured epochs were completed.
`banking_agent.json` and `summary.json` record completed steps/epochs, elapsed time,
and `stop_reason: time_budget`. The pipeline proceeds to evaluate this adapter rather
than reporting the configured epoch count as completed.

The allowance applies to each training invocation. Resuming an interrupted invocation
starts a fresh allowance with the same configured limit. A run that already stopped
successfully at its budget has a completed adapter; pipeline `--resume` reuses it.
Changing the limit or continuing a completed experiment requires a new run directory.

For standalone training, the same option is available:

```bash
python -m finetuning.train --output models/budget-adapter --train-minutes 60
```

## Saved outputs and recovery

| Path under `runs/t4/` | Content |
|---|---|
| `pipeline.json` | Stage status, run fingerprint, failures and artifact fingerprints |
| `logs/` | Per-stage logs, including training progress |
| `data/` | Prepared training/validation data and manifest |
| `adapters/smoke/` | GPU-check adapter; not the final trained model |
| `adapters/trained/` | Final adapter, tokenizer, checkpoint folders and training metadata |
| `.env.base`, `.env.trained` | Local inference configurations generated for this run |
| `evaluation/` | Base/trained predictions and full scorer reports |
| `summary.json` | Scores, change from the base model, adapter path and demo command |

Resume a stopped or failed run:

```bash
bash scripts/run_pipeline.sh --resume --chat
```

Completed stages are reused only when their artifacts still match. The GPU
preflight is rerun. Interrupted prediction stages reuse successful rows and retry
failures. Training uses the latest complete checkpoint. If no checkpoint was
saved, it restarts that training stage only when its inputs/settings still match.
Code, dependencies, data or parameter changes require a new run directory.
Concurrent processes cannot use the same pipeline run directory.

Extraction-format failures remain failed predictions and count against the score.
GPU/model-loading errors stop the pipeline with a log path. The workflow never
reports a compute outage as a successful declaration. A complete training run
is marked only after the adapter, tokenizer and metadata have been saved.

## What the setup script does

Use Python 3.10–3.12 on the VM. The bootstrap script runs these environment checks
and installation steps; they are also available individually for debugging:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-finetune.txt
python -m pip check
python -m finetuning.train --check-env
```

The CUDA 12.6 wheel is listed in [PyTorch's installation instructions](https://pytorch.org/get-started/previous-versions/#v280).
The CUDA version displayed by `nvidia-smi` describes driver capability; the
preflight command checks whether the installed PyTorch can actually use the GPU.
On a T4, the command should report `fp16`. Driver setup remains the VM's existing
configuration; this workflow does not replace drivers.

The ML dependency ranges target TRL 0.24.0's documented API. GPU execution still
needs validation on your VM; a local dry run does not validate CUDA libraries.
The standalone setup script installs/checks the GPU stack and creates `.env.local`
from the example if absent. It does not start training or change an existing
local configuration. The complete pipeline handles tests, data preparation and
training. The commands below are lower-level alternatives for manual experiments;
they are not extra steps required after running the complete pipeline.

## Prepare the training data

```bash
python -m finetuning.prepare
python -m finetuning.train --dry-run
```

The preparation step reads only `data/train.jsonl`. It converts the assistant's
labelled fields and the example's language into the exact normalized proposal
format used at inference time. Original status, missing lists, and replies are
not model targets: application code calculates them. This also avoids teaching
the model to claim that a bank action has happened.

A deterministic 10% holdout comes from the training file. Exact duplicate input
conversations are removed before splitting, and conflicting labels are rejected.
For the supplied dataset, this produces **2,248 training rows and 250 validation
rows**, after removing two duplicate inputs. The separate 250-row `data/dev.jsonl`
stays outside training and checkpoint selection.

`training_data/manifest.json` records input IDs, counts, hashes, and the prompt
contract. Training refuses modified prepared data. Use `finetuning.prepare
--overwrite` if intentionally regenerating it.

## Run a short GPU check

```bash
python -m finetuning.train \
  --output models/smoke-adapter \
  --max-steps 5 \
  --train-limit 64 \
  --validation-limit 16
```

This is a small compatibility and memory check, not a useful trained model.
Tokenized examples are checked before model loading; oversized examples cause
an error instead of silently truncating JSON targets. If the GPU runs out of
memory, try `--max-length 1536` only if that length check passes. An alternative
is a smaller supported instruction model using `--base-model`.

## Train the actual adapter

```bash
python -m finetuning.train --output models/darija-adapter --epochs 2
```

For a long run, use the VM's existing terminal session manager, such as `tmux`.
The process saves/evaluates every 25 optimizer steps by default and loads the
checkpoint with lowest held-out validation loss before saving the final adapter.
Completion-only loss trains on
the target JSON rather than the input prompt. These choices follow the
[TRL SFT trainer](https://huggingface.co/docs/trl/v0.24.0/en/sft_trainer) and
[PEFT quantization](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/quantization)
interfaces.

To resume after a checkpoint was saved, supply its actual directory:

```bash
python -m finetuning.train \
  --output models/darija-adapter \
  --resume-from-checkpoint models/darija-adapter/checkpoint-STEP
```

Replace `STEP` with an existing checkpoint number. An interruption before the
first complete checkpoint requires restarting that training stage.
Keep the base model, prepared data, and training settings unchanged when resuming.
For a new experiment, use another output directory.

## Run the trained model

Create a separate configuration on the VM:

```bash
cp .env.local.example .env.local
python -m banking_agent --env-file .env.local extract \
  --today 2026-12-05 \
  --text "J'ai perdu ma carte hier. Nadia Tazi. CIN AB123456, téléphone 0612345678, carte 0042."
```

The configuration points to `models/darija-adapter`. If you trained a different
base model or output directory, update `LLM_MODEL` and `LLM_ADAPTER_PATH` to match.
The adapter's metadata and weights are checked before use. Inference loads the
model once and uses greedy generation. Use one worker per local model process.

Generate and score development predictions:

```bash
python -m banking_agent --env-file .env.local predict \
  --input data/dev.jsonl --output predictions.jsonl --workers 1
python data/evaluate.py --gold data/dev.jsonl \
  --pred predictions.jsonl --json dev_report.json
```

Compare the base model before committing to fine-tuning: create a second local
configuration with the same settings but an empty `LLM_ADAPTER_PATH`, then score
its predictions under another filename. Compare hallucination rate, field
accuracy, missing-field F1, and language/hard-case breakdowns as well as the total
score. Fine-tuning on synthetic templates does not guarantee improvement on
unseen wording.

The generated predictions remain compatible with the original hackathon scorer.

## Level 2 and Level 3 live demo

For the browser interface with chat, incident fields and bank actions, use
`bash scripts/run_web.sh --env-file runs/t4/.env.trained`. You can start it once
the training adapter is saved without waiting for development predictions.
See [WEB_DEMO.md](WEB_DEMO.md) for Node.js prerequisites, SSH forwarding and the
three ready-to-send demo scenarios. Stop other inference processes before
starting the web model if GPU memory is needed.

After completing the pipeline, start a fresh Level 3 demo:

```bash
.venv/bin/python -m banking_agent --env-file runs/t4/.env.trained \
  chat --level 3 --reset-bank --show-state
```

Use `--today YYYY-MM-DD` for a scripted reference date; otherwise chat uses the
current date when the process starts. `--level 2` collects declarations without
bank actions. `--reset-bank` is only valid for Level 3 and explicitly resets the
simulated bank and clears `data/actions_log.jsonl`. Leave it out to retain the
existing log. `/new` starts another declaration without resetting the bank;
`/state` displays declaration/action state, and `/quit` exits.

A complete example using an actual synthetic record from `bank_customers.json`:

```text
J'ai perdu ma carte hier. Je m'appelle Hicham Skalli. Ma CIN est L22700. Mon téléphone est 0668772018. Ma carte se termine par 3686.
```

To demonstrate collection and early blocking, start with:

```text
J'ai perdu ma carte. Je m'appelle Hicham Skalli. Ma CIN est L22700. Ma carte se termine par 3686.
```

The identity and card can be verified and the card blocked while the date and
phone are still missing. Answer the single follow-up questions until a ticket
number is returned. Names and phones from bank records are used for verification
and are not copied into fields the customer has not supplied.

The policy requires matching CIN and a matching name or phone, plus card ownership
when applicable. A mismatch gets one correction attempt before human handoff.
Lost/stolen cards and unrecognized transactions are blocked; ATM-retained cards
are not. Every complete verified declaration is ticketed. Amounts strictly above
10,000 MAD trigger a ticket followed by escalation. Repeated messages do not
duplicate blocks, tickets or escalations. A correction after a ticket is opened
is sent for manual update because the supplied tools have no ticket-update API.
Failed tool calls are reported without claiming a successful action.

Declaration memory and simulated card/ticket state live in the chat process.
The action log persists on disk. Restarting chat starts fresh in-memory bank state;
it does not reconstruct state from earlier logs. This matches the supplied fake
back-office's lifecycle. It is not a persistent production banking service.

## Hidden-test predictions

When the organizers supply the input file:

```bash
.venv/bin/python -m banking_agent --env-file runs/t4/.env.trained predict \
  --input path/to/test.jsonl --output predictions.jsonl --workers 1
```

Use `--resume` to continue the same prediction run or a new filename for another
experiment. Root-level `predictions.jsonl` is the submission artifact; the pipeline's
development predictions stay under its run directory.

## Verification limits

The test suite covers policy decisions, real simulated-bank logs, CLI interaction,
dataset isolation, and a full orchestration run with controlled GPU stages and the
actual data/scorer. The environment bootstrap, model loading, training throughput,
memory fit, and real language/model accuracy still need validation on your T4 VM.
