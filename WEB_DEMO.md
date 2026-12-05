# Hackathon web demo

For the Python-only Streamlit UI and a labeled offline preview that runs directly
in Cloud Shell, see [STREAMLIT_DEMO.md](STREAMLIT_DEMO.md). Switching UI frameworks
does not change the permissions needed to reach the GPU VM.

The web interface uses the saved model and the same Level 3 conversation, identity
checks, card protection, tickets and handoff rules as the terminal agent. You can
start it as soon as the main training adapter has been saved; development-set
prediction and evaluation are not prerequisites.

## Run on the GPU VM

Use the repository checkout containing these changes. Python uses the existing
`.venv`; the launcher installs the small web dependency set and builds the
interface. On Linux x64/arm64, a missing or incompatible Node/npm installation
is handled automatically: the launcher downloads an official Node.js 22 archive,
checks its SHA-256 checksum, and extracts it under the ignored `cache/node/`
directory. It requires no `sudo` and changes no system installation or shell
profile. A compatible existing Node/npm installation is reused. Other operating
systems need Node.js 22.12+ or 24+ with npm installed manually using the
[Node.js download page](https://nodejs.org/en/download).

Stop any running terminal chat or prediction process first if you want the T4's
memory and compute available for the web agent. The launcher does not stop other
processes. Then, from the repository root:

```bash
bash scripts/run_web.sh --env-file runs/budget-60/.env.trained
```

Replace `runs/budget-60` with your actual run directory; the pipeline's default
is `runs/t4`. The run directory's name does not set the training budget.

The frontend build is cached until its source changes. Subsequent launches reuse
it. No training, smoke training, or batch evaluation runs when launching the UI.
The model loads once, on the first message, and remains in GPU memory. That first
reply can take longer while the checkpoint loads. The default port is 8000:

```bash
bash scripts/run_web.sh --env-file runs/budget-60/.env.trained --port 8000
```

For an environment that already has the web dependencies and built frontend:

```bash
.venv/bin/python -m web_demo --env-file runs/budget-60/.env.trained
```

Settings use the same environment precedence as the CLI: exported `LLM_*`
variables override the selected file. The local configuration should select
`LLM_PROVIDER=local`, `LLM_EXTRACTION_MODE=canonical`, and your trained
`LLM_ADAPTER_PATH`. API credentials stay in the server environment, never in the
frontend bundle or browser API responses.

## Open it from your laptop

The server listens on the VM's loopback interface by default. Add local port
forwarding to the SSH command you already use to connect to the VM:

```bash
ssh -L 8000:127.0.0.1:8000 USER@VM_HOST
```

Run the launcher in that SSH session, then open **http://localhost:8000** in your
laptop browser. With Google Cloud CLI, append the forwarding option to your
normal instance connection command:

```bash
gcloud compute ssh INSTANCE --zone ZONE -- -L 8000:127.0.0.1:8000
```

Keep the SSH session open during the presentation. No inbound firewall rule or
public URL is needed. Use `--host 0.0.0.0` only if you intentionally want to serve
the demo on the VM's network interfaces. This hackathon server has no user login.

## Open it through Google Cloud Shell Web Preview

Cloud Shell Web Preview reaches a port on the **Cloud Shell machine**. Your GPU
VM is a separate machine, even when its SSH terminal is shown inside Cloud Shell.
If the agent runs on `hack-ds-04`, bridge the two with SSH forwarding.

1. In a fresh **Cloud Shell terminal** (not inside the GPU VM's SSH session),
   print the preview origin:

   ```bash
   echo "https://8000-$WEB_HOST"
   ```

2. On the **GPU VM**, stop the old web server with Ctrl+C, pull the current code,
   and restart with that origin. Replace `PREVIEW_ORIGIN` with the value printed
   above, without a path or `?authuser=0`:

   ```bash
   cd /workspace/banking_agent
   git pull --ff-only
   bash scripts/run_web.sh --env-file runs/budget-60/.env.trained \
     --public-url PREVIEW_ORIGIN
   ```

   Keep this terminal open. Wait for `Uvicorn running on http://127.0.0.1:8000`.
   The explicit public origin lets chat requests and Secure session cookies work
   when the preview terminates HTTPS and the SSH tunnel reaches an HTTP backend.

3. In the **Cloud Shell terminal**, forward its port 8000 to the GPU VM:

   ```bash
   gcloud compute ssh hack-ds-04 --zone YOUR_VM_ZONE -- \
     -4 -N -L 8000:127.0.0.1:8000 -o ExitOnForwardFailure=yes
   ```

   Use the VM's actual instance name and zone, plus `--project YOUR_PROJECT_ID`
   before `--` if it differs from Cloud Shell's selected project. This command
   stays running; keep that terminal open too.

4. In Cloud Shell, select **Web Preview → Change port → 8000**, then open it.

For connection diagnostics, `curl -I http://127.0.0.1:8000` should return a HTTP
response on the GPU VM. Run the same command in a second plain Cloud Shell
terminal after opening the tunnel. `HTTP/1.1 200 OK` in both places confirms that
the port is reachable. A successful GPU-side response and a Cloud Shell
connection refusal indicate a missing or failed tunnel. A screenshot saying
“Unable to forward your request to a backend” does not indicate a model failure.

Google documents [Cloud Shell Web Preview](https://docs.cloud.google.com/shell/docs/using-web-preview)
and [SSH port forwarding from Cloud Shell](https://docs.cloud.google.com/solutions/connecting-securely).

## Present the demo

1. Select **Lost card**, **Stolen card**, or **ATM retained card**. The scenario
   fills the composer with a complete example using a customer in
   `data/bank_customers.json`. Review it and press **Send**.
2. Watch the eight incident fields populate. A progress count shows supplied
   fields, including optional ones; it is not an identity confidence score.
3. **Bank activity** shows actual simulated-tool results: customer found, card
   blocked when appropriate, and ticket created. **Identity verified** appears
   only after the existing verification policy succeeds.
4. Expand **View declaration JSON** to show the structured output to the jury.
5. Use **New conversation** for the next customer. Selecting a scenario after
   a conversation also starts a fresh declaration before filling the composer.

For a multi-turn demonstration, select the lost-card scenario and replace its
text with:

```text
J'ai perdu ma carte. Je m'appelle Hicham Skalli. Ma CIN est L22700. Ma carte se termine par 3686.
```

The card can be verified and blocked before all declaration details are known.
Answer the follow-up questions with `0668772018` for the phone and `hier` for the
date. A complete verified declaration then gets a ticket. Arabic and Arabizi
messages display in their natural direction. Enter sends; Shift+Enter adds a
line. Composition events are respected for input methods.

The header identifies the configured model backend. The bank is always the
supplied simulation: no real account lookup, card blocking or financial
transaction occurs. The web server adds no alternative verification policy.

## Slow replies and recovery

One inference worker shares one loaded model across sessions. Generation runs
in the background while the browser polls for completion and shows elapsed
time. There is no artificial token stream. A busy session cannot submit another
message or reset until its current reply finishes. A small bounded queue allows
up to four pending turns across sessions.

Refreshing the page resumes the same browser conversation, including an active
generation. Repeating an accepted request ID does not rerun model inference or
bank actions. Connection failures are shown with a reconnect button. Model
failures remain visible and do not claim successful bank actions.

Conversations are separate per browser cookie and kept in server memory for up
to two hours of inactivity, with a maximum of 32 sessions and 50 submitted turns
per session. The cookie expires after two hours. Restarting the server clears
conversation memory. Simulated bank state is shared within the process, so a
card blocked in one conversation remains blocked in the next. **New conversation**
clears that conversation only; it does not erase the bank action log or unblock
cards. Bank calls append to `data/actions_log.jsonl` as in the terminal demo.

Keep a single server process; multiple Uvicorn workers would duplicate the model
and split session memory. The web files live in `web_demo/` and `frontend/`,
outside the model/pipeline fingerprint source directories, so adding this UI
does not invalidate a completed adapter or existing prediction checkpoints.

## Frontend development and verification

The frontend is React + Vite with locally bundled fonts; no CDN is needed when
presenting. The production build is served by FastAPI from `frontend/dist`.

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python3 -m pip install -r requirements-web.txt httpx
python3 -B -m unittest discover -v
bash -n scripts/run_web.sh
```

For frontend development, run the backend on port 8000 and, in a second terminal:

```bash
npm --prefix frontend run dev
```

Open the Vite URL (normally http://127.0.0.1:5173). Its `/api` proxy reaches the
same backend. Browser testing with controlled model responses verifies UI and
tool orchestration; the trained model's extraction accuracy and GPU runtime
still need to be checked on the VM.
