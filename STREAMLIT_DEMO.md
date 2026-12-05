# Streamlit demo

This is a Python-only alternative to the React interface. It reuses the same
conversation, extraction, verification and simulated bank actions. No Node.js,
frontend build, or FastAPI server is needed. The saved fine-tuned adapter needs
no conversion or retraining.

## See the interface now in Cloud Shell

Your current account's SSH and IAP access to the GPU VM was denied. Replacing
the UI framework does not grant that access. Instead, the **preview** runs its
own app directly in Cloud Shell and needs no connection to the VM:

```bash
# Run in plain Cloud Shell, not inside the GPU VM's SSH session.
git clone https://github.com/chihab46/banking_agent.git
cd banking_agent
bash scripts/run_streamlit.sh --preview --cloud-shell
```

If that Cloud Shell directory already exists, use `cd banking_agent` and
`git pull --ff-only` instead of cloning again. Open **Web Preview → port 8000**.
Keep the launcher running. It creates a Python environment if necessary and
installs `requirements-streamlit.txt`; no GPU stack or credentials are needed.

The warning banner says **“Preview mode — scripted examples. No trained LLM is
running.”** Scenario buttons send one complete example using a supplied synthetic
customer. Extraction is scripted for these exact three messages, then the normal
conversation code calls the actual simulated bank tools. This lets you inspect
fields, identity verification, card blocking, tickets, JSON and language display.
Free-form chat is disabled in preview. It is a UI rehearsal, not an evaluation
of the fine-tuned model.

The `--cloud-shell` option requires `WEB_HOST`, which exists in plain Cloud Shell.
It uses [Google's documented Streamlit Web Preview settings](https://docs.cloud.google.com/shell/docs/using-web-preview)
only when explicitly selected. Normal launches retain Streamlit's default CORS
and XSRF protection. It does not change IAM, firewall rules or VM access.

## Use the actual trained agent on the GPU VM

Stop the other web/terminal inference process first if its port or GPU memory is
needed. From the VM checkout:

```bash
git pull --ff-only
bash scripts/run_streamlit.sh --env-file runs/budget-60/.env.trained
```

Use your actual run directory (`runs/t4` is the pipeline default). The app reads
the same local model settings as the CLI and React UI. The model loads on the
first message and stays cached across Streamlit reruns and browser sessions.
Live mode enables free-form French, Darija and Arabic chat. The sidebar scenarios
also work through the actual model, so their extraction depends on model quality.

The server listens on `127.0.0.1:8000`. An authorized SSH tunnel, approved IAP
connection, or another authorized VM preview route is still needed to open it
from your browser. Streamlit does not resolve the organization's IAM denial.
`--host` and `--port` are available for your approved deployment configuration.

Streamlit Community Cloud does not automatically acquire your private VM's
adapter or connect to its GPU. Hosting the UI elsewhere requires configuring an
accessible model backend with the appropriate access, or using the labeled
preview. No external model endpoint or public tunnel is created by this app.

## Local preview

```bash
bash scripts/run_streamlit.sh --preview
```

Open http://localhost:8000 on that same machine. To use an already prepared Python
environment, set `BANKING_PYTHON` to its Python executable. Available options:

```bash
bash scripts/run_streamlit.sh --help
```

## What the interface shows

- Conversation history, with natural text direction for Arabic.
- Eight incident fields and a supplied-field count, including optional fields.
- Identity status and actual simulated bank-tool results.
- A declaration JSON expander and a session JSON download.
- Three verified synthetic customer examples and a new-conversation button.
- Elapsed time while the background worker loads or runs the actual model.

Each browser session has its own declaration. A single cached inference worker
serializes model generation and bank calls across users. Rerendering the UI does
not repeat an accepted turn or bank action. Polling runs only during an active
generation. The background worker makes no Streamlit API calls.

The synthetic bank state is shared within one process. **New conversation**
clears the declaration without unblocking cards or erasing `data/actions_log.jsonl`.
Preview calls are simulated-bank actions too, and are logged there. Streamlit
session state is tied to its browser session: refreshing or disconnecting may
start a new conversation. Download the session JSON before closing if you want
to keep the transcript. The React UI remains available for its separate cookie-
based refresh recovery behavior.

The Streamlit UI and shared service live outside the model/pipeline fingerprint
directories, so adding this interface does not invalidate existing training or
prediction checkpoints.

## Verification

```bash
python -m pip install -r requirements-streamlit.txt
python -B -m unittest tests.test_streamlit -v
bash -n scripts/run_streamlit.sh
```

Tests cover scripted examples, the real bank policy, free-form chat through a
controlled real-mode extractor, native Streamlit state, and action deduplication
on reruns. These checks do not establish trained-model accuracy or GPU runtime;
those still need to be verified with the actual saved adapter on the VM.
