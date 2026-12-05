# Darija banking incident agent

Implements all three hackathon levels: structured extraction, a conversation
that remembers corrections, and verification/actions using the simulated bank.
Understands Darija (Arabic script or Arabizi), French, and mixed messages for the
five incident types and eight fields in the [hackathon brief](data/README.md).

The [editable architecture diagram](docs/architecture.excalidraw.json) can be
opened in Excalidraw as a JSON scene.

For the self-hosted fine-tuning strategy on the Google Cloud T4 VM, follow
[FINETUNING.md](FINETUNING.md). It includes dataset preparation, QLoRA training,
and inference with the saved adapter. The API instructions below are an optional
alternative.

## Hackathon web interface

A Python-only **Streamlit alternative** is available:

```bash
# On the GPU VM, use your saved adapter:
bash scripts/run_streamlit.sh --env-file runs/budget-60/.env.trained

# In plain Cloud Shell, preview the UI without VM access or a GPU:
bash scripts/run_streamlit.sh --preview --cloud-shell
```

Preview mode clearly labels its three scripted examples and disables free-form
chat. Live mode uses the actual model and still needs authorized browser access
to its host. See [STREAMLIT_DEMO.md](STREAMLIT_DEMO.md) for complete instructions.

After fine-tuning has saved your adapter, launch the browser demo:

```bash
bash scripts/run_web.sh --env-file runs/budget-60/.env.trained
```

Use your actual run directory (`runs/t4` by default). The launcher uses the
existing Python environment, installs web dependencies, and builds the React
interface. On Linux it automatically downloads a project-local Node.js 22 runtime
if a compatible Node/npm installation is missing. Open http://localhost:8000
through an SSH tunnel to the VM. It starts the saved agent directly; no retraining or batch
evaluation is required.

The interface includes multilingual chat, three verified synthetic customer
scenarios, extracted incident details, identity status, and the actual simulated
bank action timeline. See [WEB_DEMO.md](WEB_DEMO.md) for setup, port forwarding,
presentation examples, and session recovery.

## Quick start on the T4 VM

After pushing these changes to GitHub:

```bash
git clone https://github.com/chihab46/banking_agent.git
cd banking_agent
bash scripts/run_pipeline.sh --chat
```

This installs the GPU environment, checks the application, prepares training
data, runs a short QLoRA check, scores the base model, trains the adapter, scores
it, and opens the Level 3 terminal demo. The model and bank actions run on the VM.
The public base model requires no Inference Providers credits or API token.

Preview commands without installing packages or using a GPU:

```bash
bash scripts/run_pipeline.sh --dry-run
```

Resume after an interruption using the same parameters:

```bash
bash scripts/run_pipeline.sh --resume --chat
```

To cap the main fine-tuning run at approximately 60 minutes:

```bash
bash scripts/run_pipeline.sh --run-dir runs/budget-60 \
  --train-minutes 60 --skip-baseline --chat
```

This is a soft limit on the training loop: it stops after an optimizer update and
saves a checkpoint. Downloads, setup, the smoke check, and downstream prediction/
evaluation are extra. Checkpoint saving and an operation already in progress can
extend past the limit. The summary records actual progress and whether the time
budget ended training.

All artifacts are under `runs/t4/`: `summary.json`, stage logs, base/trained
predictions and metrics, the adapter, and generated local configurations. Training
checkpoints are saved every 25 optimizer steps. Resume checks code, dependencies,
data, parameters and artifact fingerprints before reusing results.

To open the live demo later:

```bash
.venv/bin/python -m banking_agent --env-file runs/t4/.env.trained \
  chat --level 3 --reset-bank --show-state
```

Use `--level 2` to collect declarations without bank actions. The `/new`, `/state`,
and `/quit` chat commands are available. `--reset-bank` clears the simulated bank's
action log for a fresh demo. Every bank call is logged in `data/actions_log.jsonl`.

See [FINETUNING.md](FINETUNING.md) for prerequisites, stage details, recovery,
submission commands, and a working demo example from the simulated customer base.
The GPU runtime and model accuracy still need to be verified on the VM. Automated
tests exercise the pipeline with controlled GPU stages and the real data/scorer.

The hosted-model application uses Python 3.10+ and the standard library. No
packages or GPU are required for that backend. Local model inference and training
use the separate GPU dependency stack. Run commands from this directory.

## Configure Hugging Face

Copy the configuration template:

```bash
cp .env.example .env
```

Edit `.env`, setting `HF_TOKEN` to your Hugging Face token and `LLM_MODEL` to a
chat model currently served by an Inference Provider. The token needs the
**Inference Providers** permission. Use the [Hugging Face playground](https://huggingface.co/playground)
to check model availability. The configured API prefix is
`https://router.huggingface.co/v1`, as documented in the
[Chat Completion guide](https://huggingface.co/docs/inference-providers/tasks/chat-completion).

```dotenv
LLM_PROVIDER=huggingface
LLM_BASE_URL=https://router.huggingface.co/v1
LLM_MODEL=organization/model-name
HF_TOKEN=your-local-token
LLM_RESPONSE_FORMAT=json_schema
```

Choose a model/provider that supports structured outputs; a provider can be
selected using its model suffix where supported. If the provider does not support
`json_schema`, set `LLM_RESPONSE_FORMAT=json_object` or `text`. Those modes still
receive the schema in the prompt and undergo the same local validation. See
[Hugging Face's structured output guidance](https://huggingface.co/docs/inference-providers/guides/structured-output).

For another compatible API, set `LLM_PROVIDER=custom`, `LLM_BASE_URL` to its API
prefix (usually ending in `/v1`), `LLM_MODEL`, and `LLM_API_KEY`. An unauthenticated
local endpoint can leave the key empty. For OpenAI, `LLM_PROVIDER=openai` and
`OPENAI_API_KEY` are supported. Exported variables override `.env` values.

## Extract one conversation

```bash
python3 -m banking_agent extract --today 2026-12-05 \
  --text "J'ai perdu ma carte hier. Je m'appelle Nadia Tazi. CIN AB123456, téléphone 0612345678, carte 0042."
```

Repeat `--text` for successive customer turns, including corrections. Alternatively,
use `--text-file message.txt` or pipe customer text through standard input.
The reference date is required; the application never substitutes the machine's date.

Standard output contains only the declaration JSON:

```json
{
  "status": "complete",
  "fields": {
    "full_name": "Nadia Tazi",
    "cin": "AB123456",
    "phone": "0612345678",
    "incident_type": "lost_card",
    "incident_date": "2026-12-04",
    "amount_mad": null,
    "card_last4": "0042",
    "city": null
  },
  "missing": [],
  "reply": "Merci, les informations nécessaires à votre déclaration sont complètes."
}
```

## Predict and evaluate

Start with a small run to check credentials and model compatibility:

```bash
python3 -m banking_agent predict --input data/dev.jsonl \
  --output cache/smoke.jsonl --limit 5
```

Generate the full development predictions and evaluate:

```bash
python3 -m banking_agent predict --input data/dev.jsonl \
  --output predictions.jsonl --workers 4
python3 data/evaluate.py --gold data/dev.jsonl \
  --pred predictions.jsonl --json dev_report.json
```

Use the evaluator's per-field, language, and hard-case breakdowns to guide further
improvements. For the hidden test, pass its supplied input path to `--input` and
write the final output to root-level `predictions.jsonl`.

The runner writes a prediction after each completed example, plus a
`predictions.jsonl.meta.json` checkpoint. To continue an interrupted run or retry
failed examples:

```bash
python3 -m banking_agent predict --input data/dev.jsonl \
  --output predictions.jsonl --workers 4 --resume
```

Resume requires unchanged input, model settings, and pipeline code. Successful
examples are reused; failed examples are retried. Use a different output path or
`--overwrite` when changing the input, model, prompt, code, or `--limit`.
Existing outputs are protected unless one of those flags is supplied.

API failures are saved as scorer-compatible failure records with an `error` and
empty `output`; they are counted as unparsable, never as successful declarations.
A batch with any failed request exits with code 1. Diagnostics go to standard
error. Requests have configurable timeouts and bounded retries for transient
errors; authentication and invalid-request errors are not retried.

Input JSONL must contain `id`, `today`, and `user_turns`. The training `messages`
format is also supported, using only its customer messages. Gold answers,
assistant replies, scenario labels, and tags are never passed to the model.

## How Level 1 works

1. The model identifies the incident and copies raw field spans from the customer
   messages. Six hand-labelled examples demonstrate the output contract without
   reading development labels.
2. Except for the incident type, each proposed value must appear verbatim in a
   customer message. Values absent from the source are discarded.
3. Python normalizes CINs, international/mobile phone formats, spoken digits,
   card digits, city aliases, currency formats, and common Darija/French number
   words. Names retain their original spelling, capitalization, and script.
4. Date expressions are computed from the example's `today`. A weekday means the
   most recent occurrence strictly before today. Future, invalid, and dates older
   than 365 days are rejected. Unrecognized expressions stay missing.
5. The supplied validator checks each normalized field. Invalid values become
   `null`; non-applicable fields are removed. Python computes required fields,
   `missing`, `status`, and a reply asking for one item in the customer's language.

`complete` means the required declaration fields are present and valid. Bank
verification and actions belong to Level 3. The completion reply does not claim
that a ticket was opened or a card was blocked.

Relevant implementation files:

- `banking_agent/prompts.py`: model instructions and raw-span schema.
- `banking_agent/normalization.py`: deterministic number, date, and format parsing.
- `banking_agent/extractor.py`: source grounding, validation, status, and replies.
- `banking_agent/config.py`, `model.py`: provider configuration and HTTP requests.
- `banking_agent/batch.py`, `cli.py`: dataset adapters, checkpoints, and commands.

## Verify locally

```bash
python3 -m unittest discover -v
```

Tests cover normalization, required fields, source grounding, malformed model
outputs, API request serialization and failures, input-label isolation, checkpoint
recovery, CLI output, and compatibility with the supplied scorer. API tests use
controlled responses and require no token. They verify the pipeline; model
accuracy must be measured separately using actual development predictions.
