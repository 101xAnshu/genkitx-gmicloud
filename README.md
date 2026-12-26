# genkitx-gmicloud

[GMI Cloud](https://www.gmicloud.ai) chat models for [Firebase Genkit](https://genkit.dev/).

`gmicloud()` registers two text models. It translates Genkit messages, streamed responses and tool calls to and from GMI Cloud's chat completions API using [gmicloud-sdk](https://www.npmjs.com/package/gmicloud-sdk).

| Import | GMI Cloud model ID |
| --- | --- |
| `deepSeekV41Flash` | `deepseek-ai/DeepSeek-V4.1-Flash` |
| `qwen38Flash` | `Qwen/Qwen3.8-Flash` |

## Install

```bash
npm install genkit@^1.45.0 genkitx-gmicloud
```

Requires Node.js 20 or newer. The package includes ESM and CommonJS builds with TypeScript declarations. Genkit is a peer dependency.

Create a key in the [GMI Cloud console](https://console.gmicloud.ai) and set `GMI_API_KEY` in your server environment.

## Quickstart

```ts
import { genkit, z } from "genkit";
import { deepSeekV41Flash, gmicloud, qwen38Flash } from "genkitx-gmicloud";

const app = genkit({ plugins: [gmicloud()] });
const reply = await app.generate({
  model: deepSeekV41Flash,
  system: "Answer with the city name only.",
  prompt: "What is the capital of France?",
  config: { temperature: 0, maxOutputTokens: 1024 },
});
console.log(reply.text);
```

The following examples reuse the imports and `app` above.

## Multi-turn chat

Pass the previous response's `messages` along with the next prompt.

```ts
const followUp = await app.generate({
  model: deepSeekV41Flash,
  messages: reply.messages,
  prompt: "And what is the capital of Italy?",
});
console.log(followUp.text);
```

## Streaming

```ts
const { stream, response } = app.generateStream({
  model: qwen38Flash,
  prompt: "Describe a solar eclipse in one sentence.",
});
for await (const chunk of stream) process.stdout.write(chunk.text);
console.log((await response).usage);
```

`chunk.text` contains new text. The final response contains the full answer and token counts when GMI Cloud sends them.

## Tool calling

```ts
const lookup = app.defineTool(
  {
    name: "lookup",
    description: "Look up the locker number for a parcel.",
    inputSchema: z.object({ parcel: z.string() }),
    outputSchema: z.string(),
  },
  async ({ parcel }) => (parcel === "BR7" ? "6429" : "Unknown parcel"),
);

const result = await app.generate({
  model: deepSeekV41Flash,
  tools: [lookup],
  maxTurns: 3,
  prompt: "Call lookup for parcel BR7, then reply with only the locker number.",
});
console.log(result.text);
```

Genkit runs the tool and sends the result back to the model. During streaming, the plugin waits for complete tool calls before passing them to Genkit. It rejects invalid JSON arguments and unfinished calls.

## Configuration

| `gmicloud()` option | Default |
| --- | --- |
| `apiKey` | `process.env.GMI_API_KEY` |
| `baseURL` | `https://api.gmi-serving.com/v1` |

Use `baseURL` for a trusted proxy. The plugin sends the key as a bearer token and appends `/chat/completions` to this URL.

Genkit's `config` fields `temperature`, `maxOutputTokens`, `topP`, `topK` and `stopSequences` map to `temperature`, `max_tokens`, `top_p`, `top_k` and `stop`.

## Development

Use Node.js 22.12+ for the test runner. `npm test` uses mocked HTTP responses. `npm run smoke` skips without `GMI_API_KEY`. With a key it makes billable requests to both models and checks multi-turn chat, streaming and a tool round trip.

```bash
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npm run smoke
npm pack --dry-run
```

## License

MIT
