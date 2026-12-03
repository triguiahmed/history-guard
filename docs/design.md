# Design notes

## Where the guard sits

```mermaid
flowchart LR
    S[(checkpointed<br/>state)] --> B[before_model<br/>middleware]
    B --> W1[wrap_model_call<br/>middleware 1..n]
    W1 --> G[HistoryGuardMiddleware]
    G --> Z[provider serializer<br/>langchain-anthropic / langchain-aws]
    Z --> API[(Messages API /<br/>Converse API)]
```

The guard is a `wrap_model_call` hook placed last, so it is the final transformation
before serialization. Anything upstream may produce a broken history: checkpoints
written before an interrupt, middleware that edits `request.messages`, threads imported
from elsewhere. The guard doesn't care which, because it validates the request that
is about to go out.

## Decisions

### 1. Repair the request, not the state

The repaired messages go into `request.override(messages=...)` and are never written back.

*Alternative considered:* a `before_model` hook that rewrites state with
`RemoveMessage` and new messages, so a thread is repaired once instead of on
every call.

*Why not:* the checkpoint is the audit trail. If a delete was proposed and never
executed, the stored thread should still show exactly that, not a synthetic
"cancelled" result that no component produced. Rewriting state also couples the guard
to the state schema and the `add_messages` reducer, and makes the guard hard to
remove: once you take it out, threads it rewrote differ from threads it didn't. The
cost of the stateless approach is re-running an O(n) pure function per model call:
about 0.4 ms for 200 messages.

### 2. Answer an unanswered call; don't delete it

A dangling tool call gets a synthetic `ToolMessage(status="error")` that says the
call did not run. The call itself stays.

Deleting the call would also produce a valid history, but it erases the model's own
action from its context. In the abandoned-interrupt case the model would no longer
know it proposed a deletion, so it could propose it again, or tell the user it did
something it never did. An explicit error result is the honest record: *you asked;
it did not happen.*

### 3. Move misplaced results; don't drop them

When a user message lands between a call and its result, the tool *did* run. Its
result is real information, so it moves back next to its call, and the user message
follows it.

### 4. Fix only what the serializers don't

The rule set came from probing what `langchain-anthropic` and `langchain-aws` actually
send for each malformed shape, not from the API docs alone. Behaviour observed with
langchain-anthropic 1.7 and langchain-aws 1.10:

| Input shape | langchain-anthropic | langchain-aws (Converse) |
| --- | --- | --- |
| consecutive same-role messages | merges user turns; the API merges assistant turns | merges |
| empty assistant message `""` | drops it | substitutes `"."` |
| trailing whitespace on the last assistant turn | strips | strips |
| `SystemMessage` mid-history | **raises** if there's also a leading one, otherwise **drops it silently** | **drops it silently** |
| invalid tool call, not in content blocks | **sends it as `tool_use`** | **drops it** |
| whitespace-only assistant text | **sends it** (rejected) | substitutes `"."` |

The guard covers the bold cells. For the others, an extra repair would only add log
noise. That matters, because the number of repairs is the signal you watch in
`observe` mode.

The invalid-tool-call row is the subtle one: the two serializers disagree, so no
single tool result is valid for both. The guard removes the call from
`invalid_tool_calls`, says so in the assistant text, and retires any result for it.
That shape is valid on both providers, which matters when one agent can fall back
across providers.

### 5. Validation is a dry run of repair

`find_violations(messages)` is `sanitize_messages(messages).repairs`. There's no
separate validator to drift out of sync with the repairer, and `strict` mode raises
exactly when `repair` mode would have changed something.

### 6. A valid history comes back as the same list

When nothing is wrong, the result holds the caller's list unchanged and
`repairs == ()`. The middleware then passes the original `request` object through.
A property test checks this for generated well-formed agent histories.

## Testing strategy

The hard part of this library is not the code. It's knowing what the providers really
reject. So the tests check against the real serializers, not against our own
assumptions:

1. `tests/_wire.py` serializes with the real serializers and applies the documented
   rules. Every scenario asserts that the input is rejected *before* asserting that
   the output is accepted.
2. Hypothesis generates broken histories. Four invariants: accepted by both
   providers, idempotent, no user text lost, valid input untouched.
3. Version drift: the oracle calls private serializer functions, whose signatures and
   behaviour change between releases. CI runs the oldest supported versions, the
   locked versions and, weekly, the newest releases. Tests that depend on an upstream
   behaviour detect it and skip with a reason when it's absent, instead of failing.

## Known limits

- **Extended thinking.** Thinking blocks are never reordered or merged, but the guard
  doesn't validate thinking-block rules (signatures, placement before `tool_use`).
- **Empty conversations.** If every message is blank, there's nothing valid to send.
  The guard returns the empty conversation and the provider will reject it.
- **Reused call ids.** If two assistant messages reuse a tool call id, the first result
  pairs with the first call and the second call gets a synthetic result.
