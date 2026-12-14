# Usage statistics

View statistics in the control panel or through
`GET /v1/control/statistics` on the control listener.

`llm-proxy` stores local operational statistics in
`<state_dir>/statistics.sqlite3`. Statistics are enabled by default and can be
disabled or relocated in `config.yaml`:

```yaml
statistics:
  enabled: true
  database: null                 # defaults to <state_dir>/statistics.sqlite3
  retention_days: 30             # 0 keeps detailed rows indefinitely
  cleanup_interval_hours: 24
  client_identity: token         # token name, or "none"
  include_host: false            # do not persist client IP/host by default
```

The database contains completed client requests and separate upstream backend
attempts. This distinction matters when failover sends one client request to
more than one backend. Byte counters describe application payload bytes, not
TCP, HTTP-header, or TLS wire overhead. Client-side and upstream byte counts
are kept separately.

For LLM responses, token counts come only from an OpenAI-compatible `usage`
object. Missing usage remains unknown; the proxy does not estimate tokens from
text length. Time to first token is represented by the first payload chunk
actually relayed to the client.

The statistics database never stores prompts, generated responses, audio
content, authorization headers, cookies, backend credentials, URL query
strings, or raw session identifiers. API token names can be retained as a
client label; set `client_identity: none` to aggregate all clients as
`anonymous`. Client network addresses are retained only when `include_host` is
explicitly enabled.

No pricing, tariff, or monetary estimates are collected: the service and its
models are locally hosted.

## Request history

The overview lists completed requests by start time in the browser's local
time zone. Select a request to see its requested and resolved model, timing,
token counts, payload sizes and ordered backend attempts. The model filter
uses the resolved name when available and falls back to the requested name
for unresolved requests. Select a request or error count in Clients or Models
to filter the journal. Slowest first sorts the entire filtered period.

The five most frequent error groups show the client, request kind, model,
status, reason, count and last occurrence. Select a group for the individual
requests. For example, a rejected chat or embedding request with HTTP 404
and zero attempts indicates an unknown model, including older records labeled
only `rejected`. A failed backend attempt followed by successful failover
does not count as a client error. Historical records cannot recover arbitrary
error messages or request bodies.

The authenticated control endpoint `GET /v1/control/statistics/requests`
accepts `period` (1h, 24h, 7d, 30d or all), `result` (all, success or errors),
`order` (recent or slow), exact `client`, `kind`, `model`, `status` and `reason`
filters, `offset` and `limit` (default 25, maximum 100). Pass the overview's
`range.to` as `until` and its `snapshot` as `snapshot` to keep new completions
from shifting pages. Refresh the overview to include new requests.
