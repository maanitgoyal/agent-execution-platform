# Running the agent with Ollama

This project can use a local Ollama server as the model. When `--llm-provider ollama` is set, every model request goes to the configured Ollama base URL. The adapter never reads `OPENAI_API_KEY` and never sends an `Authorization` header. The hosted `openai` provider is unchanged and is still available when you want it.

The agent loop, tool checks, scheduler and runtime are the same as for any other provider. Only the model endpoint changes.

## Install Ollama

1. Install Ollama from [https://ollama.com/download](https://ollama.com/download).
2. On Windows the installer usually starts the Ollama app, which listens on port 11434. If it is not running, start it with `ollama serve` or open the Ollama app.
3. Check that the server answers:

```bash
ollama --version
curl http://localhost:11434/api/tags
```

## Download and start the model

The model used for the local setup here is `qwen3:8b`. It supports tool calling.

```bash
ollama pull qwen3:8b
ollama list
```

`ollama list` should show `qwen3:8b`. The first request after a pull can take longer while the model loads.

Ollama's default context window is often 4096 tokens. The agent tool list fits in that window on the first turn, but a long conversation can grow past it. If later turns start ignoring earlier tool results, raise the window before starting Ollama, for example `OLLAMA_CONTEXT_LENGTH=8192`.

## Configure the local provider

No API key is required. Our client uses the standard library, so it does not send a placeholder key either. Some other clients require a dummy value such as `ollama`. This project does not.

| Setting | Value |
|---|---|
| Provider | `--llm-provider ollama` |
| Model | `--llm-model qwen3:8b` or `LLM_MODEL=qwen3:8b` |
| Base URL | `http://localhost:11434/v1` by default. Override with `--llm-base-url` |
| Timeout | 180 seconds by default. For Ollama this is the idle wait between streamed chunks, not a cap on the whole generation. Override with `--llm-timeout` |
| Thinking | optional `--llm-reasoning-effort none` turns off qwen3 thinking |

`--llm-provider ollama` ignores `LLM_BASE_URL` and `OPENAI_API_KEY`. A hosted URL or key left in the environment is not used. To point at another machine, pass `--llm-base-url http://other-host:11434/v1`. The URL must end in `/v1`.

At startup the server asks Ollama for its model list. If Ollama is not running, or the chosen model is not installed, the server prints a clear error and exits with code 2.

## Run the agent

From the `work-python` folder:

```bash
python -B server_async.py --tool-set agent --llm-provider ollama --llm-model qwen3:8b
```

Then send a task:

```bash
curl -s localhost:51001/agent/tasks -d "{\"task\": \"What is the largest of 12, 47 and 30?\"}"
```

On Windows PowerShell, use:

```powershell
python -B server_async.py --tool-set agent --llm-provider ollama --llm-model qwen3:8b
Invoke-RestMethod -Method Post -Uri http://localhost:51001/agent/tasks -ContentType application/json -Body '{"task":"What is the largest of 12, 47 and 30?"}'
```

The Ollama adapter streams every reply, including when the caller did not ask for text deltas. A local thinking request can run for several minutes while tokens keep arriving. The task timeout still bounds the whole agent task.

qwen3 thinks by default. Thinking can make tool calls slower on a CPU. To turn it off:

```bash
python -B server_async.py --tool-set agent --llm-provider ollama --llm-model qwen3:8b --llm-reasoning-effort none
```

The threaded server uses the same flags and listens on port 51000 by default.

## Run a real-model evaluation

```bash
python -B -m agent.evaluation --live --llm-provider ollama --llm-model qwen3:8b --agent-timeout 900
```

Live evaluation skips the three scenarios that can only be forced with a scripted model. Results describe that model on that run. They are not a claim that the model always picks the right tools.

Optional live tests:

```bash
set LLM_PROVIDER=ollama
set LLM_MODEL=qwen3:8b
python -B -m unittest tests.test_live_provider
```

Those tests are skipped unless `LLM_PROVIDER=ollama` and `LLM_MODEL` are set. They do not need an API key.

## Check that no hosted API is used

- Start the server with `--llm-provider ollama`. Do not pass `--llm-provider openai`.
- Unset any hosted key if you want to be sure nothing else can use it: `Remove-Item Env:OPENAI_API_KEY` in PowerShell, or `unset OPENAI_API_KEY` in bash.
- While a task is running, `ollama ps` should show the local model.
- The startup log line, with `--log-level INFO`, names the provider, model and endpoint. For the default setup that endpoint is `http://localhost:11434/v1`.
- A packet capture or firewall log should show traffic to port 11434 only, not to `api.openai.com`.

The Ollama adapter never attaches an API key, even if `OPENAI_API_KEY` is still set.

## Common errors

| What you see | What it means | What to do |
|---|---|---|
| `could not reach Ollama at http://localhost:11434/v1` | Nothing is listening on that address | Start the Ollama app or run `ollama serve`, then check `--llm-base-url` |
| `Ollama does not have the model 'qwen3:8b'` | The server is up but the model is not installed | Run `ollama pull qwen3:8b` |
| `Ollama has no OpenAI-compatible API at ... The base URL should end in /v1` | The base URL points at Ollama's native API or the wrong path | Use `http://localhost:11434/v1` |
| `Ollama sent no response data for ... seconds` | The stream went idle, the model is still loading, or the machine is slow | Wait for the first load, or raise `--llm-timeout` |
| The server exits with code 2 before listening | The startup check failed | Read the `error:` line on stderr |
| The model answers without calling a tool | The model chose not to use a tool | This is model behaviour. Ask it to use the named tool, or try `--llm-reasoning-effort none` |
| Later turns forget earlier results | The prompt grew past Ollama's context window | Raise `OLLAMA_CONTEXT_LENGTH` and restart Ollama |

The normal automated tests mock Ollama. They do not need the server to be running.
