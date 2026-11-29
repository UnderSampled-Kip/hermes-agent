---
title: Agent Runtimes (Hermes, Codex, Claude Code)
sidebar_label: Agent Runtimes
---

# Agent Runtimes

An **agent runtime** decides which loop runs a whole turn. It is independent of the model and provider you configured: choosing a runtime never changes which provider or model Hermes resolved, and Hermes never changes your provider to make a runtime work. What a native runtime does with the resolved credentials and endpoint is runtime-specific; see [Authentication and the auxiliary lane](#authentication-and-the-auxiliary-lane).

Ordinary Hermes ships with Hermes; native runtimes are runtime plugins:

| `runtime.agent` | Loop that runs the turn | Needs |
|---|---|---|
| unset, or `default` | Ordinary Hermes (its own tool loop) | nothing extra |
| `codex_app_server` | [Codex app-server](./codex-app-server-runtime.md) (the `codex-runtime` plugin) | the plugin installed and enabled for the profile, an OpenAI / OpenAI Codex / named custom route, and the `codex` CLI installed and logged in on its own |
| `claude_code` | Claude Code through the Claude Agent SDK (the `claude-code-runtime` plugin) | the plugin installed and enabled for the profile, its `claude-agent-sdk` dependency installed (`hermes pm repair`), an Anthropic route, and the `claude` CLI installed and authenticated on its own |

In every case Hermes keeps ownership of the selected tools and their executor, approvals, cancellation, streaming, the session database and transcript.

## Selecting a runtime

Precedence, highest first:

1. **Explicit request/session selection.** The API server `runtime` request field on chat completions, responses, Runs and session chat (see [API server: per-request runtime](./api-server.md#per-request-runtime)). `runtime: "default"` runs that task on ordinary Hermes without editing the profile. A surface adding a persistent session selector should pass the session choice only when the request has no override; this version has no Matrix session-runtime selector.
2. **Profile pin**, `runtime.agent` in the profile's `config.yaml`.
3. **Provider default**, `runtime.provider_defaults.<provider>`. The explicitly requested provider identity is checked before the resolved provider class, so named endpoints can have their own policy.
4. **Model default**, `runtime.model_defaults.<model>`, using the exact target model ID after model/alias resolution, not the profile's old model. No wildcard or model-family guessing.
5. **Deprecated** `model.openai_runtime: codex_app_server`, honoured only without a modern selection (a deprecation warning is logged). Like `runtime.agent`, it fails closed: a runtime that is not registered, or cannot serve the resolved provider, is an error rather than a silent run on ordinary Hermes. It is the only legacy selector; `model.anthropic_runtime` and `model.runtime_overrides` remain removed.
6. Ordinary Hermes.

Thus a request wins over a session choice, then profile > provider > model. Empty selections inherit; `default` explicitly selects ordinary Hermes. A provider default is intentionally stronger than a model default, so a model rule does not override a matching provider rule. Defaults do not change the selected route or replace an incompatible runtime with another one.

Because the setting lives in the profile's `config.yaml`, profiles are independent: switching from profile A (`runtime.agent: claude_code`) to profile B (unset) and back changes the runtime with the profile and nothing else.

```yaml
runtime:
  agent: ""   # empty = inherit defaults; default = ordinary Hermes; a native name pins the profile
  provider_defaults:
    anthropic: claude_code
    openai: codex_app_server
    openai-codex: codex_app_server
  model_defaults:
    some-exact-model-id: default   # used only when no provider default matches

claude_code:
  permission_mode: default   # default | auto
```

An unknown runtime name, or a native runtime the resolved provider cannot serve (for example `claude_code` on an OpenAI route), is an error before the turn starts. Hermes does **not** substitute another runtime.

## Claude Code runtime

Install the optional SDK extra (`pip install 'hermes-agent[claude-code]'`). If it is missing, Hermes attempts to install the pinned extra on first use where installation is permitted and otherwise reports what to install. The `claude` CLI must be installed and authenticated by its own means (`claude` login, or the CLI's own settings); Hermes does not log it in, hand it a credential or check which account it uses. See [Authentication and the auxiliary lane](#authentication-and-the-auxiliary-lane).

`claude_code.permission_mode` controls how Claude's own permission requests are handled:

- `default` (default): each request is sent to Hermes' approval surface, the same one Codex uses (attended CLI prompt, the attended gateway notifier, or an API Run's `approval.request` event answered with `POST /v1/runs/{id}/approval`). With no attended surface (cron, `-q`, an API call with no approval notifier) the request is denied.
- `auto`: Claude's classifier decides.
- In both modes Claude first applies the `permissions` `deny`, `ask` and `allow` rules from the settings files it loads (user `~/.claude/settings.json` or `$CLAUDE_CONFIG_DIR`, project and local `.claude/`, and any managed policy); Hermes does not isolate the CLI from them. A matching `deny` blocks without asking, a matching `allow` skips the prompt (except for protected paths such as `.git`, `.claude` including the CLI's own settings, `.claude.json` and shell startup files, which an `allow` rule does not pre-approve), and an `ask` rule or an unmatched request reaches the surface above (`default`) or the classifier (`auto`).
- Anything else, including `bypassPermissions`, falls back to `default`. Full bypass is only used when you explicitly start Hermes in its own bypass/yolo mode; it cannot be set through this key.

Claude owns the session. `/compress` runs the SDK's native `/compact` on that session and reports success only after Claude emits a compaction boundary; Claude's automatic compaction is Claude's own.

## Authentication and the auxiliary lane

**Claude Code runtime authentication.** The `claude` CLI authenticates and routes by its own login and settings, apart from Hermes' provider credentials and `hermes auth`. That can be a subscription login, an API credential the CLI itself is configured with (for example its `apiKeyHelper` setting), or a proxy the CLI is configured for. Hermes does not choose among them and does not check which account, key or endpoint results. Anything the CLI reads from its own configuration, such as `CLAUDE_CONFIG_DIR` or its settings files, is left as it is.

What the CLI does not receive:

- The API key, token or base URL Hermes resolved for the `anthropic` provider. Hermes passes the model name and reasoning effort, but no credential or endpoint.
- `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` from Hermes' own process environment. They are set to empty for the spawned CLI because Hermes also loads these names (for example from `~/.hermes/.env`) for its own Anthropic provider, and it cannot tell such a key from one meant for the CLI. To give the CLI an API credential or a proxy bearer, configure it in the CLI itself rather than through these two variables. Hermes has not verified how the CLI orders its settings against an empty variable.

Hermes' gateway, GitHub and infrastructure secrets are not passed to the CLI either. The launch applies the same environment policy as the Codex launch (`hermes_subprocess_env`): bot and gateway tokens, GitHub tokens, Modal/Daytona and other infrastructure credentials, and Hermes-internal secrets such as `AUXILIARY_*` keys and gateway relay auth. The Claude Agent SDK merges the parent environment into the child's and cannot delete a name, so each such name is set to an empty string for the spawned CLI. The original value does not reach it. The names come from the shared policy, not from a Claude-specific list. Names the policy rewrites rather than removes (`HOME`, `HERMES_HOME`, temp directories) are not forwarded, so the CLI keeps its own home and login. Native `/compact` uses the same environment as a normal turn. Hermes' process environment is read, never changed.

What the CLI does inherit: the rest of Hermes' process environment, including an `ANTHROPIC_BASE_URL` set in the shell or in `~/.hermes/.env`, and provider credential variables such as an ambient `OPENAI_API_KEY`, exactly as the Codex launch passes them. `ANTHROPIC_BASE_URL` belongs to the CLI's routing here, not to Hermes' provider choice. Two limits remain. The SDK's short `claude -v` version check starts the CLI from the unfiltered process environment, and it cannot be configured through the SDK options. And a secret that Hermes holds only in a per-profile scope, not in its process environment, is never part of what the SDK inherits.

A custom Anthropic endpoint chosen on the Hermes side (`model.base_url`, a profile or a per-request route) does not apply to this runtime. Hermes logs a warning when it starts a Claude session on such a route and never redirects the CLI to it. To send a task through that endpoint with that credential, run it on ordinary Hermes (`runtime: default`).

**Compared with the Codex runtime.** Codex works the same way in the respects that matter here: it uses its own login (`codex login`, separate from `hermes auth`), and Hermes does not forward its resolved key or base URL to it. The launches differ in what they do with the environment. The Codex launch strips Hermes' gateway, GitHub and infrastructure secrets but passes provider credential variables through, so an ambient `OPENAI_API_KEY` reaches Codex. The Claude launch now strips the same gateway, GitHub and infrastructure secrets and also blanks the two Anthropic bearer variables above; it passes the other provider credential variables through, as Codex does.

**Usage and billing.** Token counts are recorded for Claude turns. The billing mode is recorded as `unknown` and no cost is estimated, because the CLI's account, and therefore whether the usage is included in a plan or metered, is not visible to Hermes. The provider and base URL stored beside those counts are the route Hermes resolved, not a statement of what the CLI used.

**What is checked before a turn.** The route must resolve to the `anthropic` provider for `claude_code`, or an OpenAI-family or named-custom route for `codex_app_server`. Otherwise selection fails before any model or tool call. Hermes does not check which account, key or endpoint the CLI itself will use.

**Auxiliary tasks are separate.** Title generation, vision, compression summaries and the other [auxiliary tasks](../configuration.md#auxiliary-models) are Hermes-side model calls routed by `auxiliary.<task>.*`, not by the runtime. With the default `provider: auto` they follow the main provider's Hermes credentials. A profile that works only through the Claude CLI login may have no API credential for them, so the call can fail. Set an explicit `auxiliary.<task>.provider` / `model` for the tasks you use, or turn them off: `auxiliary.title_generation.enabled: false` (no automatic title call) or `auxiliary.title_generation.model_upgrade_enabled: false` (keep the derived title, never call a model). Hermes adds no native bridge for these calls and no fallback.

Compression is not an auxiliary call here: Hermes does not summarize a Claude Code session. Automatic compaction is Claude's own, and `/compress` runs the SDK's native `/compact`.

## Per-turn context

A native runtime owns its session, so Hermes does not rebuild a prompt for it on every turn. What Hermes adds for one turn (`pre_llm_call` plugin context, external-memory recall and gateway notes) is appended to the user input it submits for that turn, as the default loop appends it to the current user message. The context is sent once, with that turn, and is not stored in the Hermes transcript: the transcript keeps what the user said, a later seed built from it does not replay earlier turns' context, and the native session keeps what it was sent.

## Switching runtimes inside one conversation

The Hermes transcript is the shared record; each native runtime keeps its own private session (a Claude session, a Codex thread). When a conversation moves between runtimes (for example with a per-request `runtime`), the native session you return to has not seen the turns another runtime took.

Hermes stamps each native binding with the newest transcript row that session has seen, and only after a **completed** turn. On the next cold start, if any other turn follows that row (another runtime's turn, a failed or interrupted turn, a Hermes compaction, a rewind), the old native session is dropped and a fresh one is started from the Hermes transcript instead of resuming a session that missed turns. Within one live agent the native session simply continues.

This is a bounded hand-off, not lossless migration:

- The fresh session is seeded with a **text rendering** of the transcript: tool results are cut to 400 characters and the whole seed to the most recent 32,000 characters. Tool calls and grants are not replayed, and the other runtime's reasoning and exact tool payloads are not carried over.
- Nothing is summarised for you and no extra model call is made; very long conversations lose their oldest turns from the seed.
- When turns were left out, the seed says it is partial and gives the model the canonical Hermes session id. If `session_search` is enabled for the session, the model can find and read the omitted turns of that session with it (the rows below the seed's boundary, which Hermes' own loop would treat as already in context); the rest of the session stays guarded as live context. If `session_search` is not enabled (or deferred by `tool_search`), the seed says recall is unavailable. The boundary is recorded with the native session binding once a seeded session completes a turn, so a later resume of that same native session (a restarted or cache-evicted agent, a released Codex transport) keeps it; a binding that is dropped or reseeded replaces it, and a binding that never recorded one has none. It is not adjusted for the native tool's own later compaction.
- Native auto-compaction (Claude, Codex) is independent of this.
- A binding written before this check has no stamp, cannot be proven stale, and keeps resuming; its next completed turn stamps it.
- After a failed or interrupted turn the native session is not resumed on a later cold start (a live agent still continues it); it is reseeded from the transcript instead.

## Writing a runtime: the turn result

An extension registers an `AgentRuntime` with `agent.agent_runtime.register_runtime` and returns the turn result from `run_turn`. Build it with `agent.runtime_turn_result.turn_result`; its module docstring is the contract.

| Field | Meaning |
|---|---|
| `final_response` | the exact final shown to the user (`None` if none); on failure, the partial text so far |
| `messages` | this turn's canonical transcript: the list Hermes passed in, extended in place |
| `completed` | **required boolean**: explicit proof that the turn finished. Hermes never infers it from `final_response` |
| `interrupted`, `error`, `partial`, `api_calls`, extras | optional; extras (thread ids, usage, busy markers) pass through untouched |
| `agent_persisted` | `True` if your runtime already wrote this turn's rows to the session database; otherwise Hermes writes them once at dispatch |

Hermes validates the result once, at dispatch. A result that is not a dict, or whose `completed` is missing or not a boolean, becomes a visible failure (`completed: false`, an error naming your runtime, your text kept as partial output) instead of silently counting as a success or as a bare failed turn. An explicit boolean `partial` is accepted in place of a missing `completed`. After dispatch `agent_persisted` is always a boolean: `True` means the rows are in the session database and no one else writes them; `False` means nothing could be written (for example no session database) and the gateway may write them.

**Progress before the final.** Declare how you show work with `progress` (`"none"` by default: nothing appears until your final). A runtime with `progress = "turn"` receives a `progress` publisher in `run_turn` and calls `text()`, `interim()`, `tool_started()`, `tool_completed()` and `alive()` while it works (`agent/runtime_progress.py`). These reach the same stream, interim and tool callbacks as Hermes' own loop, so every existing surface shows them as it does for ordinary Hermes; there is no separate display channel. The publisher belongs to its turn: it ends when `run_turn` settles (return, error or interrupt), so keep no handle for later. Progress is display only: it never enters `messages` or `final_response`, and there is no hidden-reasoning method.

## Fallback behavior

- A runtime is never swapped for another because of an error, denial, or timeout.
- The Codex runtime honours the configured [`fallback_providers`](./fallback-providers.md) chain **only** for quota / rate-limit failures; the same turn is retried on the configured fallback provider. That is a *provider* fallback you configured, not a runtime fallback, and auth, timeout and unknown-model errors do not trigger it.
- The Claude Code runtime performs no provider or runtime fallback.
- A denied approval stays denied.
