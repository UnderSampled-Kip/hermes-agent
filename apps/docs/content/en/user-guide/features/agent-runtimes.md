---
title: Agent Runtimes (Hermes, Codex, Claude Code)
sidebar_label: Agent Runtimes
---

# Agent Runtimes

An **agent runtime** decides which loop runs a whole turn. A route is *runtime + provider + model*, and the runtime is optional: choosing one never changes which provider or model Hermes resolved, and Hermes never changes your provider to make a runtime work. Each native runtime has an own [runtime-owned provider](#runtime-owned-providers) (`codex_app_server`, `claude-code`) that means "this runtime on its own login"; any other provider can also run on a native runtime, in which case Hermes [forwards that provider's endpoint and credential](#real-providers-on-a-native-runtime) to it. See also [Authentication and the auxiliary lane](#authentication-and-the-auxiliary-lane).

Ordinary Hermes ships with Hermes; native runtimes are runtime plugins:

| `runtime.agent` | Loop that runs the turn | Needs |
|---|---|---|
| unset, or `default` | Ordinary Hermes (its own tool loop) | nothing extra |
| `codex_app_server` | [Codex app-server](./codex-app-server-runtime.md) (the `codex-runtime` plugin) | the plugin installed and enabled for the profile, an OpenAI / OpenAI Codex / named custom route, and the `codex` CLI installed and logged in on its own |
| `claude_code` | Claude Code through the Claude Agent SDK (the `claude-code-runtime` plugin) | the plugin installed and enabled for the profile, its `claude-agent-sdk` dependency installed (`hermes pm repair`), an Anthropic route, and the `claude` CLI installed and authenticated on its own |

In every case Hermes keeps ownership of the selected tools and their executor, approvals, cancellation, streaming, the session database and transcript.

## Selecting a runtime

Precedence, highest first:

0. **A runtime-owned provider** (`codex_app_server`, `claude-code`) means its runtime. It needs no `provider_defaults` entry, and pairing it with any other runtime (an explicit one, `runtime.agent`, a default) is a selection error.
1. **Explicit selection.** `/model --runtime <name>` for a chat, CLI, TUI or ACP session, `--runtime <name>` on the CLI wherever `--provider` is accepted (`hermes`, `hermes chat`, `-z`, the TUI and `hermes acp`), a `runtime` key on a delegation route (including a `model_map` option, with the advanced-delegation plugin pin that carries it), and the API server `runtime` request field on chat completions, responses, Runs and session chat (see [API server: per-request runtime](./api-server.md#per-request-runtime)). `runtime: "default"` (or `hermes`) runs that task on ordinary Hermes without editing the profile. A gateway, classic CLI, TUI or ACP session saves an explicit runtime with its provider and model (never a derived one), so it survives a restart or resume and keeps this slot; a session that never chose one saves none and keeps following config.

   In `/model`, provider, model and runtime are three choices, given in any order (`/model --runtime claude-code`, `/model claude-sonnet-4.6 --runtime claude-code --provider anthropic`):
   - `--runtime <name>` alone keeps the session's provider and model and is always this session's (never written to config). If they cannot run on it, nothing changes: the reply names the routes that can, for example `/model --runtime codex --provider codex_app_server` (Codex on its own login) when the session is on `openai-codex` (Hermes's ChatGPT login, which Codex cannot take). Hermes never switches provider, login or billing to make a runtime fit.
   - `hermes` (`default`) is a runtime like the others: it runs ordinary Hermes even where a pin or default would pick a native runtime. `auto` is not a runtime: it clears the session's choice so the order below decides again.
   - A model or provider change keeps the session's runtime when the new route can run it (`anthropic` and `claude-code` both run on `claude_code`). When it cannot, the change still happens, without the runtime, and the reply says so.
   - An explicit combination that cannot run (`--provider claude-code --runtime hermes`) is refused as a whole.
   - A profile write is always explicit: `/model --runtime [auto|codex_app_server|on|off] --global` is the profile's [Codex toggle](./codex-app-server-runtime.md#enabling), which writes `model.openai_runtime` to config.yaml. Without `--global` the same names choose this session's runtime (`codex` and `codex_app_server`, `hermes` and `default` are each one runtime).

   A CLI session owned by a gateway launch policy has no runtime slot and refuses `--runtime` with a message. Surfaces that store only a provider (`model.provider` and `/model --global`, a local session's launch policy, the API server's model lock) have no runtime slot: they follow config, and `--runtime` there is refused with a message rather than dropped.
2. **Profile pin**, `runtime.agent` in the profile's `config.yaml`.
3. **Provider default**, `runtime.provider_defaults.<provider>`. The explicitly requested provider identity is checked before the resolved provider class, so named endpoints can have their own policy.
4. **Model default**, `runtime.model_defaults.<model>`, using the exact target model ID after model/alias resolution, not the profile's old model. No wildcard or model-family guessing.
5. **Deprecated** `model.openai_runtime: codex_app_server`, honoured only without a modern selection (a deprecation warning is logged). Like `runtime.agent`, it fails closed: a runtime that is not registered, or cannot serve the resolved provider, is an error rather than a silent run on ordinary Hermes. It meant the runtime's own login, so it never hands a real provider's credential to a native runtime: on such a provider (`openai`, `openai-codex`, a named endpoint) it is an error naming the explicit choices, `model.provider: codex_app_server` (Codex's own login, as before) or, where the credential can be forwarded, `runtime.provider_defaults: {openai: codex_app_server}` (billed to that key). It is the only legacy selector; `model.anthropic_runtime` and `model.runtime_overrides` remain removed.
6. Ordinary Hermes.

Thus an explicit choice wins, then profile > provider > model; a runtime-owned provider overrides all of them by refusing a different pairing. Empty selections inherit; `default` explicitly selects ordinary Hermes. A provider default is intentionally stronger than a model default, so a model rule does not override a matching provider rule. Defaults do not change the selected route or replace an incompatible runtime with another one.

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

## Runtime-owned providers

`codex` (from the codex-runtime plugin) and `claude-code` (from the claude-code-runtime plugin) are providers like any other (`model.provider`, `--provider`, `/model --provider`, delegation routes, cron, fallbacks, auxiliary routing), with one difference: they mean *the runtime CLI's own login and config*. Hermes holds no credential for them: nothing is resolved, pooled or forwarded, and the runtime's CLI authenticates itself. Selecting one selects its runtime. Each plugin supplies the provider's own metadata: the model catalogue for `/model` listing and validation, context windows, the capacity/usage reading for that login, and the provider Hermes-side calls use (`aux_fallback_provider`: `codex` -> `openai-codex`, `claude-code` -> `anthropic`, so titles, summaries and vision keep today's credentials and billing).

Upstream treats `codex` and `claude-code` as legacy spellings of `openai-codex` and `anthropic`. The Codex runtime's own provider is therefore `codex_app_server`: `--provider codex` keeps meaning Hermes's ChatGPT login (`openai-codex`), while `--runtime codex` names the Codex runtime. With the Claude plugin loaded its registered provider name wins: `--provider claude-code` is the Claude Code login. `openai-codex` still means "Hermes holds the ChatGPT login"; `anthropic` still means "Hermes holds an Anthropic credential".

Accepted spellings of a runtime *name* (wherever one is accepted): `codex` for `codex_app_server`, `claude-code` for `claude_code`, `hermes` for `default`. The canonical id is what is stored and reported.

## Real providers on a native runtime

Any other provider can run on Claude Code or Codex (`runtime.provider_defaults`, `--runtime`, `/model --runtime`, a delegation route's `runtime`). Hermes resolves that provider's endpoint and credential exactly as its own loop would (config, environment or credential pool, honouring any `base_url` you configured), and hands them to the runtime in place of its login:

- **Claude Code** gets `ANTHROPIC_BASE_URL` and the credential as `ANTHROPIC_API_KEY` (a key) or `ANTHROPIC_AUTH_TOKEN` (a bearer/OAuth token). It needs an Anthropic-format (`anthropic_messages`) endpoint.
- **Codex** gets a `model_providers` entry (`base_url`, the key through an environment variable named by `env_key`, `wire_api`) selected for the session. It needs a Responses (`codex_responses`) or chat-completions endpoint.

Whatever credential Hermes resolved for the provider is what the runtime gets: an API key, or an Anthropic OAuth/setup token (including a Claude Code login Hermes adopted into its pool), which Claude Code takes as a bearer. A pairing the runtime cannot serve is a selection error that names the provider to use instead (`claude-code`, `codex`): a provider whose endpoint speaks another wire format, a provider with no credential, or a credential with no way to be injected, which means only a provider whose auth is a Hermes-held OAuth/device login (such as `openai-codex`'s ChatGPT login, for Codex or Claude Code). It never falls back to another runtime or to the runtime's login. The runtime's own provider is never forwarded anything. The credential is for the runtime's launch only; it is not stored in sessions, bindings or logs.

This changes the meaning of the old defaults: `runtime.provider_defaults: {anthropic: claude_code}` used to run Claude Code on its own login and now forwards Hermes's Anthropic credential (billing follows that key). To keep using the CLI's login, select the `claude-code` provider; for Codex, `codex`.

```yaml
model:
  provider: codex_app_server # Codex on its own login; no provider_defaults entry needed
  default: gpt-6.1-sol
runtime:
  provider_defaults:
    openrouter: default       # real providers still go through these (forwarded, when a native runtime is named)
delegation:
  backends:
    model_map:
      options:
        - {name: opus, provider: claude-code, model: claude-opus-5-5}
        - {name: sol,  provider: codex_app_server, model: gpt-6.1-sol}
        - {name: fwd,  provider: openai,      model: gpt-6.1-sol, runtime: codex}   # a real provider's key, run by Codex
```

## Claude Code runtime

Install the optional SDK extra (`pip install 'hermes-agent[claude-code]'`). If it is missing, Hermes attempts to install the pinned extra on first use where installation is permitted and otherwise reports what to install. The `claude` CLI must be installed and authenticated by its own means (`claude` login, or the CLI's own settings); Hermes does not log it in, hand it a credential or check which account it uses. See [Authentication and the auxiliary lane](#authentication-and-the-auxiliary-lane).

`claude_code.permission_mode` controls how Claude's own permission requests are handled:

- `default` (default): each request is sent to Hermes' approval surface, the same one Codex uses (attended CLI prompt, the attended gateway notifier, or an API Run's `approval.request` event answered with `POST /v1/runs/{id}/approval`). With no attended surface (cron, `-q`, an API call with no approval notifier) the request is denied.
- `auto`: Claude's classifier decides.
- In both modes Claude first applies the `permissions` `deny`, `ask` and `allow` rules from the settings files it loads (user `~/.claude/settings.json` or `$CLAUDE_CONFIG_DIR`, project and local `.claude/`, and any managed policy); Hermes does not isolate the CLI from them. A matching `deny` blocks without asking, a matching `allow` skips the prompt (except for protected paths such as `.git`, `.claude` including the CLI's own settings, `.claude.json` and shell startup files, which an `allow` rule does not pre-approve), and an `ask` rule or an unmatched request reaches the surface above (`default`) or the classifier (`auto`).
- Anything else, including `bypassPermissions`, falls back to `default`. Full bypass is only used when you explicitly start Hermes in its own bypass/yolo mode; it cannot be set through this key.

Claude owns the session. `/compress` runs the SDK's native `/compact` on that session and reports success only after Claude emits a compaction boundary; Claude's automatic compaction is Claude's own.

## Authentication and the auxiliary lane

**Claude Code runtime authentication.** On the `claude-code` provider the `claude` CLI authenticates and routes by its own login and settings, apart from Hermes' provider credentials and `hermes auth` (for a real provider on Claude Code, see [Real providers on a native runtime](#real-providers-on-a-native-runtime): the forwarded credential replaces the login for that route). That can be a subscription login, an API credential the CLI itself is configured with (for example its `apiKeyHelper` setting), or a proxy the CLI is configured for. Hermes does not choose among them and does not check which account, key or endpoint results. Anything the CLI reads from its own configuration, such as `CLAUDE_CONFIG_DIR` or its settings files, is left as it is.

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
