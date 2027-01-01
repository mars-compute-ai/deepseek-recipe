# Changelog

This file lists the changes to `server-deepinfer`, the three-protocol API (Chat Completions, Responses, Messages)
over the DeepInfer engine, that clients can see: status codes, error bodies, usage fields and accepted requests.
The recipe's own crates and Python package keep theirs in the repository's `CHANGELOG.md`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Fixed

- **A forced tool call no longer slows the engine while it writes a JSON string.** Inside a string of an object, array
  or untyped parameter of a forced call, xgrammar took about 50 ms to fill each mask, about 300 ms an engine step with
  draft tokens, and every request in the engine waited for it. The string's rules now end at the closing quote and
  write their letters and escapes in place; a mask there takes about as long as in a text value. They allow exactly
  the same strings as before.

### Added

- **The access log says what an answer is held to.** A request whose answer follows a grammar adds `so` (its kind:
  `tool_grammar`, `json_schema`, `json_object` or `regex`) and `so_fingerprint` (the first 16 hex digits of the
  SHA-256 of what the engine compiles) to its access line. The first time a process sees a fingerprint it logs one
  `structured output <fingerprint>: <kind>, {...}` line with the shape: sizes, nesting and counts of keywords, known
  formats and long length limits, without any name, value or text of the schema. With the engine's own per-request
  mask timing this tells which grammar makes the CPU mask step slow.
- **Several processes can take and answer the requests.** With `--front-processes N` (or
  `DEEPINFER_SERVER_FRONT_PROCESSES=N`) N processes share the port; each accepts, prepares and answers requests with an
  event loop and an interpreter lock of its own. The process that is started keeps the engine and chooses each
  request's ranks, and passes the ranks' tokens on without reading them. One process did all of it, and at about 100
  requests in flight on the 8xB300 deployment its one core was the limit. Answers, errors, held requests, `/health`
  and `/flush_cache` are the same whichever process answers, and all write to the same two logs. A front that ends takes only
  the requests it had, which are aborted on the ranks, and is replaced; the engine goes on. The
  `--prepare-processes` are divided among the fronts, rounded up. GET /info adds `front_processes`, and its
  `prepare_processes` are those of the front that answers. The default stays 0, one process for everything.
- **Requests can be prepared in processes of their own.** With `--prepare-processes N` (or
  `DEEPINFER_SERVER_PREPARE_PROCESSES=N`) reading a request, rendering and encoding its prompt and resolving its images
  run in N processes instead of the serving one, whose interpreter lock then stays with the answers being sent. On the
  8xB300 deployment that lock was taken 90% of the time with about 70 requests in flight, and 238 of the 337 ms of a
  preparation were spent waiting. Answers, refusals and the prompt's tokens are the same. The default stays 0, the
  serving process. `--prepare-threads` (`DEEPINFER_SERVER_PREPARE_THREADS`, default 16) bounds the tokenizer's threads
  in each process, whose own default is one per CPU. A process that ends is replaced; the request it had is tried once
  more on another and then refused with a 500, as is the same body for the next 10 minutes, and the other requests go
  on. A request that finds no process free within a second is prepared by the serving process, as before. The access
  log adds `prepare_wait_seconds`, the time a request waited for a free process, and GET /info adds
  `prepare_processes`: the processes wanted and running, and the requests prepared by the serving process instead.
- **Prompt ranks share the prefill by tokens, and a session returns to its rank.** With
  `--prefill-balance tokens` (or `DEEPINFER_SERVER_PREFILL_BALANCE=tokens`) a request goes to the prompt rank with the
  fewest prompt tokens left to compute instead of the fewest requests, its cache hit estimated from the prompts and
  kept answers the service already sent and corrected once the rank reports it. A request continuing a prompt goes
  back to the rank that prefilled it, which may still hold its start, unless that rank has more than
  `--prefill-affinity-slack-tokens` (default 32768, `DEEPINFER_SERVER_PREFILL_AFFINITY_SLACK_TOKENS`; -1 turns it off)
  beyond the least loaded rank. The prompt ranks step together, so a burst that lands on one of them held the others
  idle: on the AgentX deployment one prompt rank or more idled in 90% of the logged prefill steps. The default stays
  `requests`.
- The access log adds `prefill_estimate` (the tokens the rank was chosen for), `prefill_affinity_rank` and
  `local_hit_tokens` (the part of `cached_tokens` the prompt rank copied from blocks it kept, 0 for an engine that
  keeps none).
- The image's entrypoint takes `DEEPINFER_SERVER_LAYOUT=p4d4` (4 prompt + 4 decode ranks).
- **A failed cancel no longer takes the rank down.** An error the engine raises while a request is being cancelled
  is logged, and the rank keeps serving its other requests.
- **An engine error while a request is being added fails that request alone.** Any exception the engine raises in
  adding one request (other than a refusal) now ends that request with a server error, and the rank goes on with the
  next. Before, it ended the whole rank and every request on it with it.
- **Long prompts no longer queue before the prompt ranks after a burst.** Each rank now reads its command queue on a
  thread of its own, so the step loop takes in every command that has arrived. Before, the loop polled the queue
  between steps, and with prompts of about 100k tokens (half a megabyte per command) it took in about one per step:
  after a burst, time to first token grew to tens of seconds while the requests waited before the engine. A prompt
  rank's step now takes adds up to about 1M prompt tokens (each add loads its cached prefix before the step runs).
  The intake thread is off unless `DEEPINFER_RANK_INTAKE=1`.
- **A burst no longer stalls the prompt ranks (prompt feeder).** With intake on, a prompt rank keeps the burst in
  order in its own queue and lets at most `DEEPINFER_PROMPT_WAITING_CAP` (default 64; 0 turns it off) requests wait
  in the engine, counting those the engine holds while their cached prefix loads. With the whole burst inside the
  engine at once, prefix loads took every state slot and prefill stopped.
- **A prompt rank's prefill budget can differ from decode's.** `DEEPINFER_SERVER_PROMPT_MAX_NUM_BATCHED_TOKENS` sets
  the tokens a prompt rank computes per step (`..._COMPLETION_...` for decode ranks); unset, both use
  `--max-num-batched-tokens`.
- The AgentX deployment on 8x B300 (3 prompt + 5 decode ranks) runs with `DEEPINFER_RANK_INTAKE=1`,
  `DEEPINFER_PROMPT_WAITING_CAP=64`, `DEEPINFER_SERVER_PROMPT_MAX_NUM_BATCHED_TOKENS=32768` and DeepInfer's
  `DEEPINFER_PREFIX_ASYNC_LOAD=1` (whose hold loading is on by default).
- **Where the service's time went, per request.** Every protocol answer carries `x-engine-timing` in Server-Timing
  syntax (milliseconds): `body` waiting for the request body, `prepare` converting, rendering and encoding it, and
  `first` from then to the first frame (for a stream, the engine has taken the request; for a JSON answer, its first
  byte). A refusal carries the stages it reached. The access log adds `body_seconds`; `prepare_seconds` keeps its
  meaning (from the request's start, body wait included).
- **A request body may be sent gzip-compressed** (`Content-Encoding: gzip`) on all three protocols and Messages
  `count_tokens`, and is served as the same body sent plain. It is decoded off the event loop, at most 32 MiB decoded.
  Another encoding is a 415, a body that is not one whole gzip member a 400, and one that decodes past 32 MiB a 413,
  each in the protocol's error envelope with type `invalid_request_error`. The access log's `request_bytes` is the
  decoded size, and a compressed request adds `wire_bytes`, its size as sent.
- **A request can be held for its admission.** A gateway whose admission runs far from the engine can send the body
  ahead, with `x-hold-id` (16 to 64 of `A-Z a-z 0-9 _ -`): the service reads and prepares it, then starts nothing on
  the engine until `POST /v1/holds/{id}` with `{"decision": "go"}` (the generation starts) or `{"decision": "cancel"}`
  (a 409, `code: "hold_cancelled"`). That route takes its own key, `--hold-decision-key-file`, which only the admitting
  gateway holds; the engine's API key cannot decide. A decision may come before its request: it answers
  `{"status": "recorded"}` and is kept for `--hold-seconds` (15 by default), else `{"status": "applied"}`. Sending the
  same decision again is a 200, the other one a 409. A held request with no decision in `--hold-seconds` is a 504
  `timeout_error`; one whose client leaves is dropped. At most 1,024 holds wait or are kept at once; past that, a new
  one is a 503 `overloaded_error`. Without the key file, `x-hold-id` is a 400 and the route a 404, and `/info` says
  `holds_requests: false`. A held request's `x-engine-timing` adds `hold` between `prepare` and `first`, and the
  access log adds `hold_id`, `hold_seconds` and `hold_outcome`.

### Changed

- **Large bodies are read faster while the service is busy.** The service reads up to 1 MiB of a body in each turn of
  its event loop, about 128 KiB before: a turn takes as long as sending what every answer has ready, so a body of 12 MB
  took seconds. A body of 256 KiB or more is hashed for the access log off the event loop.
- **A long prompt crosses to its rank as bytes.** With `--prepare-processes` it was made a list of numbers and pickled
  again on the way, for 300,000 tokens some 15 ms under the interpreter lock; the keys of the prefix index are made in the
  preparation process too.
- **A prompt that shares a long start with an earlier one reuses that start**, as DeepSeek's API does. The image
  sets `DEEPINFER_MOONCAKE_SWA_REPLAY=1`, the hit rule of DeepSeek's deployment Q&A: when the sliding-window state at
  the longest stored length was not kept, the hit is one 128-token block shorter and that block's window is replayed.
  States are kept only near each prompt's end, so before this a prompt whose last tenth differed from an earlier
  prompt's reused nothing (`cached_tokens` 0 where DeepSeek's API reported 89.6%). `cached_tokens` now counts the
  reused start. The replayed block is approximate, as the Q&A says: its first 127 tokens attend a window cut at the
  block's start. `GET /info` reports `swa_replay`.

- **Messages `disable_parallel_tool_use` is ignored for `any` and `tool`**, as DeepSeek's Anthropic API guide says
  ("disable_parallel_tool_use is ignored" for `auto`, `any` and `tool`) and as the recipe already did for `auto` and
  for a named tool outside thinking mode. A call the service forces (a named tool in thinking mode, #22; `any` outside
  thinking mode, #33) was held to one call when it was set; its block may now hold several. The prompt is unchanged.

- **A request the engine fails is answered, not cut off.** The headers used to leave at once, so a request the engine
  failed or refused got a 200 with an empty body, or a stream without its last event or `[DONE]`.
  - The headers now wait until the engine has taken the request. A stream then sends them with its first frames (the
    role chunk, `message_start`, `response.created`) during the prefill, as DeepSeek's API does, before the first
    token; a non-streaming body sends them with the body, or with a keep-alive when one is due.
  - A request the engine refuses or fails before that gets its own status in the protocol's error envelope: 500
    `api_error` (a refusal of one request, such as a sampling limit, is deterministic, so it is not a 503 a client
    would retry), or 503 `overloaded_error` while the engine is starting. The engine's own words go to the access log
    only.
  - Once the headers have gone, the body ends with the protocol's error: a Chat error chunk and `data: [DONE]`, a
    Messages `error` event, a Responses `response.failed` (the response of its `response.created`, failed, at the next
    sequence number), or, for a non-streaming body behind keep-alive newlines, the error envelope.
  - A client that disconnects while the headers wait ends the engine request at once. (#30)
- **An unknown enum value is a 422.** A request whose field holds a value the request type does not know (Chat or
  Messages `thinking.type: "auto"`, Chat `messages[0].role: "foo"`, Responses `reasoning.effort: "auto"`) was a 400
  with the recipe's `invalid request body: unknown variant …` message. It is now a 422, as on DeepSeek's API:
  `Failed to deserialize the JSON body into the target type: <path>: unknown variant … at line L column C`, the
  position counted in the bytes the client sent. Chat and Responses carry `error.code: "invalid_request_error"`
  (it was `null`). An unknown Chat role is refused with DeepSeek's list of roles, `developer` included (#24). The vendor
  comparison covers Chat, Messages and Responses (`reasoning.effort: "auto"` gets the same 422). When the
  value cannot be placed at a single path (more than 8 occurrences, or a body that is not UTF-8 or nests deeper than
  128 levels), the 400 stays. (#21)
- **Any value the request type cannot read is a 422**, as on DeepSeek's API, not only an unknown enum value:
  `Failed to deserialize the JSON body into the target type: <path>: <serde text> at line L column C`. This covers a
  wrong JSON type, a number out of range and a missing field. The path stops where the vendor's serde reads a value
  whole: a Chat message, a Messages message's content, Responses `input`, Chat `stop` and `tool_choice`, Messages
  `system`. The position is where serde reports it. Type names follow the vendor's (`ThinkingOptions`,
  `MessageParam`, …). A tag given a number (`thinking.type`, Messages `role`, `reasoning.effort`) gets the vendor's
  400 `Failed to parse the request body as JSON: <path>: expected value at …`. Of the vendor's 76-request scan, 75
  match; the one left is the `at '': ` before a schema error's reason. A body over 1 MiB is not searched for its
  fault and keeps the 400. (#26)
- **Chat `logit_bias` is accepted in any shape and with any value, and never applied**, as on DeepSeek's API, which
  takes it unchecked and ignores it (logit_bias probe of 12-04: no bias moved an output or a log probability). It
  was refused with a 400, unless empty or an array, by a backend without token biases, and checked and applied by one
  with them. Applying it would make outputs differ from the vendor's. (#29)
- **A missing field inside a message is named at that message**, at the end of its reading, where it was named at the
  body's root; and a non-text reminder content that is a scalar is positioned after it, as serde does. (#29)
- **A field given twice is a 422**, ``duplicate field `<key>` ``, on the objects where DeepSeek's API was seen to
  refuse one: the body, `thinking`, `stream_options`, a tool and its `function`, a Chat message and its tool calls, a
  Messages message, `metadata` and Responses `reasoning`. It was read with its last value. Elsewhere (content and
  system blocks, Responses input items, Chat's `tool_choice` object, schemas, `logit_bias`, a tool call's input) and
  for a key the request type does not know, the body is served, as at the vendor. Inside a key given twice with
  two shapes, serde's order holds: the first copy is read, and a fault in it comes before the duplicate at the
  second key. In a Chat message, a duplicate `role` is met at the second key, and another field's after a fault of a
  value before it. A tool object is checked too. A body over 1 MiB is not searched. (#28)
- **Chat `logit_bias` given an array is ignored**, as DeepSeek's API ignores it: 200, where it was a 400. (#26)
- **A Messages `output_config.format` schema stays out of the prompt.** It still constrains decoding, but is no
  longer rendered into the prompt or counted in `input_tokens`, as on DeepSeek's API (32 input tokens for the
  vendor's case, not 166). This reverts #19. (#21)
- **`DEEPINFER_SAMPLING_PENALTIES` needs only the two penalties.** With `logit_bias` never sent (#29), the check of the
  installed DeepInfer's `SamplingParams` asks for `presence_penalty` and `frequency_penalty` alone, and the backend no
  longer reads the checkpoint's `vocab_size`, which only bounded `logit_bias` token ids. (#31)

### Fixed

- **One `x-request-id` sent twice at once is two requests.** Each gets its own answer; the engine knew both by the one
  name before, and mixed them up.
- **`deepseek-v4.1-flash` takes the extended Chat sampling controls too** (`top_k`, `min_p`, `logit_bias`,
  `repetition_penalty`, `reasoning_budget_tokens`, `custom_params.thinking_budget`), as the server running under that
  name already does from an edit that was not in the repository. Before, only `deepseek-v4.1-flash-1214` did.
- **A strict schema is used as written**, as on DeepSeek's API, in Chat and Responses, for `json_schema` formats and
  for function tools. A schema with a field that is a `$ref` into `$defs`, which Pydantic and the OpenAI SDK write for
  a nested model, was answered 200 with an empty text: the service dropped `$defs`, so the engine got a schema it could
  not compile. Schemas with `anyOf` members without a `type`, fields with `enum` alone, `allOf`, optional properties,
  `additionalProperties: true` or a `date-time` format were a 400. `const`, an integer `enum` and `minItems` were not
  enforced. `strict: true` now takes what `strict: false` takes, with the same constraint and the same prompt. A field
  outside `required` is optional; a strict schema without `required` used to make every field required.

- **A schema the engine cannot compile no longer gives an empty answer.** A `json_schema` format, or a Messages
  `output_config.format`, with a `pattern` the engine's grammar library does not support (`\b`, `\p{L}`, a
  backreference) was answered 200 with no text, strict or not; so were an empty `enum`, a field whose schema is `false`,
  and a draft-07 `items` list. The service now leaves the patterns out (below) and
  tries the schema first; when that does not compile the answer is any JSON. DeepSeek's API answers these too, except
  the `items` list, which it refuses.

- **Tools with `strict: true` are held to their schemas** when the model decides to call one, and when a call is
  forced, in Chat and Responses. The answer may still be text; inside a tool call the engine only lets the model write
  a declared tool and parameters that meet its schema, in the schema's order. Before, a strict tool's arguments could
  break an `enum`, leave out a required field or add one. DeepSeek's API enforces this on its `/beta` address. The
  first request with a tool list compiles its grammar (about 0.2 s for 30 tools with 8 fields each); a tool list of more
  than 256 KB is not enforced. A parameter name the schema allows but does not declare may hold ASCII letters, digits
  and `_` only.

- **Strict tools no longer enforce a `pattern`, nor the length limits of a text parameter**, as on DeepSeek's `/beta`
  address. The model still reads them in the prompt. The engine's grammar library is slow with such rules, and it let a
  wrong parameter pass as part of a text with a length limit when a right one followed; what follows such a text is now
  held to the schema. For the same reason a text parameter is held to a `format` only when it is `date`, `date-time`,
  `duration`, `email`, `hostname`, `ipv4`, `ipv6`, `time`, `uri`, `uri-reference` or `uuid`. Length limits and formats
  of text inside an object or a list stay enforced, unless a text parameter shares the definition.

- **A JSON answer is no longer held to a `pattern`** in the schema of a `json_schema` format or of a Messages
  `output_config.format`, as in strict tools. The model still reads it in the prompt. Everything else in the schema stays
  enforced: types, `enum`, `const`, required and unknown fields, nesting, counts, length limits and formats. DeepSeek's
  API enforces none of a JSON answer's schema.

- **More schemas are accepted**, as on DeepSeek's API, strict or not: a `pattern` that is no valid regular expression, a
  `$ref` that finds no target, an unknown `$schema`, and tool parameters without `type: "object"` at the top (`{}`, a
  `$ref`, an `anyOf`). They were a 400. Tool parameters of another type, such as `string`, still are.

- **A stop sequence ends a stream as a stop.** When a stop sequence matched before the last token of an engine step,
  the step's later tokens were still pushed to the stream processor, which had finished: a Chat stream with `stop`
  ended with an error chunk after its text, and a Messages stream with `stop_sequences` with an `error` event.
  Non-streaming bodies were not affected.

- **Messages `tool_choice: {"type": "any"}` forces a tool call outside thinking mode**, as DeepSeek's documents say
  ("Forces a tool call in non-thinking mode"). The recipe reads `any` as auto, so the model could answer with text.
  The prompt stays the auto prompt; a grammar admits only a call to one of the client tools, several calls allowed
  (`disable_parallel_tool_use` is ignored, below). In thinking mode `any` is unchanged (auto). (#33)

- **Images are served under P/D again**, when every completion rank's engine reports that it takes image token ids
  (DeepInfer 59c22ea). #17 had refused every image request under P/D with a 400. A handoff the completion engine
  still rejects ends that request alone with an error, with a DeepInfer that reports rejections (`take_rejected`),
  instead of failing the rank. (#25)
- **A failed image warm-up under P/D turns images off**, with the reason in the warm-up report, and the warm-up goes
  on. Image requests then get a 400 instead of failing one by one. A warm-up that fails with any error now ends
  `failed` with its reason; before, an error other than the backend's left it `running` and `/health` at 503 for
  good. (#27)

### Added

- **`latest_reminder` follows DeepSeek's rules.**
  - Messages takes the role and renders it as Chat does. It was refused with a 422 unknown variant.
  - Both protocols refuse a reminder that is not immediately followed by a user message, or whose content is not
    `<date>,<weekday>,<location>,<platform>,<language>`. The checks are: at least 5 fields, a valid YYYY-MM-DD date,
    platform `App` or `Web`, a supported language, and the date's weekday in that language. Each refusal is a 400
    with the vendor's message and format description.
  - A Messages reminder whose content is not text is a 422.
  - The Messages role error lists `latest_reminder`.
  - The supported languages are the nine DeepSeek's API knows, by these exact names: English, 中文, 日本語, 한국어,
    Deutsch, العربية, हिन्दी, ไทย, Türkçe.
  - The first message at fault is reported, a reminder's fields before its placement, and a tool call's pairing
    before either.
  - Responses takes no reminder, as the vendor's: an untyped item of an unknown role is a 422 at `input`, and a typed
    `message` item of an unknown role is dropped. (#26) Any role that is not one of its four names counts, a number
    included, and an untyped item whose role is a number or null is a 422 at `input` too.
    The vendor checks the input is not empty before it drops, so an input of dropped items only is served too: as an
    empty prompt, or with only its instructions. (#29)

- **A named or required `tool_choice` in thinking mode** (Chat, Responses; Messages `{"type": "tool"}`) is served:
  the model thinks, then must call an allowed tool, as on DeepSeek's API. It was refused with a 400 "Thinking mode does
  not support this tool_choice". The prompt is the thinking-mode prompt with `tool_choice` auto, holding only the
  named tool when one is named. After `</think>` a grammar admits only a tool-call block, whose parameters follow the
  tool's schema (order, types, required). A Messages `output_config.format` beside a forced call is dropped. (#22)
- **Messages `usage.output_tokens_details.thinking_tokens`** in thinking mode: in a whole body, and in the final
  `message_delta` of a stream (not in `message_start`). As on DeepSeek's API, it is present whenever thinking is on
  and absent when thinking is off. An empty thinking block reports 0; the vendor has not been seen with a count of 0,
  so whether it sends 0 there is unverified. (#21)
- **Chat `developer` messages** are read as `system` messages, at the start or later in the conversation; they were
  refused with a 400. (#21)
