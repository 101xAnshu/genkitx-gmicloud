import { genkit, z } from "genkit";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { deepSeekV41Flash, gmicloud, qwen38Flash } from "../src/index.js";

const fetchMock = vi.fn<typeof fetch>();
const usage = { prompt_tokens: 6, completion_tokens: 2, total_tokens: 8 };
const model = deepSeekV41Flash;

function app() {
  return genkit({ plugins: [gmicloud()] });
}

function sent(index = 0) {
  const call = fetchMock.mock.calls[index];
  if (!call) throw new Error(`Missing HTTP request ${index}`);
  const [url, init] = call;
  return { url, auth: new Headers(init?.headers).get("authorization"), body: JSON.parse(String(init?.body)) };
}

function completion(message: object, finish_reason = "stop") {
  return Response.json({ choices: [{ index: 0, message: { role: "assistant", ...message }, finish_reason }], usage });
}

function event(delta: object, finish_reason: string | null = null) {
  return { choices: [{ index: 0, delta, finish_reason }] };
}

function sse(...events: object[]) {
  const data = events.map((item) => `data: ${JSON.stringify(item)}\r\n\r\n`).join("");
  return new Response(`${data}data: [DONE]\r\n\r\n`, {
    headers: { "Content-Type": "text/event-stream" },
  });
}

beforeEach(() => {
  vi.stubEnv("GMI_API_KEY", "test-env");
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  fetchMock.mockReset();
});

it("sends system and multi-turn messages, config and the environment key", async () => {
  fetchMock.mockResolvedValueOnce(completion({ content: "TULIP" }));
  const result = await app().generate({
    model,
    system: "Use uppercase.",
    messages: [
      { role: "user", content: [{ text: "Remember " }, { text: "tulip." }] },
      { role: "model", content: [{ text: "OK." }] },
    ],
    prompt: "Which word?",
    config: { temperature: 0, maxOutputTokens: 99, topP: 0.9, topK: 30, stopSequences: ["END"] },
  });
  expect(sent()).toEqual({
    url: "https://api.gmi-serving.com/v1/chat/completions",
    auth: "Bearer test-env",
    body: {
      model: "deepseek-ai/DeepSeek-V4.1-Flash",
      messages: [
        { role: "system", content: "Use uppercase." },
        { role: "user", content: "Remember tulip." },
        { role: "assistant", content: "OK." },
        { role: "user", content: "Which word?" },
      ],
      temperature: 0, max_tokens: 99, top_p: 0.9, top_k: 30, stop: ["END"],
    },
  });
  expect(result.text).toBe("TULIP");
  expect(result.finishReason).toBe("stop");
  expect(result.usage).toMatchObject({ inputTokens: 6, outputTokens: 2, totalTokens: 8 });
});

it("uses explicit connection options and the Qwen model ID", async () => {
  const plugin = gmicloud({ apiKey: "test-explicit", baseURL: "https://gateway.example/v1/" });
  expect(JSON.stringify({ plugin })).not.toContain("test-explicit");
  fetchMock.mockResolvedValueOnce(completion({ content: "short" }, "length"));
  const response = await genkit({ plugins: [plugin] }).generate({ model: qwen38Flash, prompt: "Hi" });
  expect(sent()).toMatchObject({
    url: "https://gateway.example/v1/chat/completions",
    auth: "Bearer test-explicit",
    body: { model: "Qwen/Qwen3.8-Flash" },
  });
  expect(response.finishReason).toBe("length");
  expect(JSON.stringify(response)).not.toContain("test-explicit");
});

it("rejects a missing key before calling fetch", async () => {
  vi.stubEnv("GMI_API_KEY", undefined);
  await expect(app().generate({ model, prompt: "Hi" })).rejects.toThrow(/GMI_API_KEY/);
  expect(fetchMock).not.toHaveBeenCalled();
});

it("does not expose upstream error details in Genkit errors", async () => {
  fetchMock.mockResolvedValueOnce(Response.json({ error: { message: "Bearer test-env" } }, { status: 401 }));
  const result = app().generate({ model, prompt: "Hi" });
  await expect(result).rejects.toThrow(/HTTP 401/);
  await expect(result).rejects.not.toThrow(/test-env/);
});

it("streams text without reasoning and retains usage after the final choice", async () => {
  fetchMock.mockResolvedValueOnce(sse(
    event({ role: "assistant" }),
    event({ reasoning_content: "internal" }),
    event({ content: "Hel" }),
    event({ content: "lo" }, "stop"),
    { choices: [], usage },
  ));
  const { stream, response } = app().generateStream({ model: qwen38Flash, prompt: "Hi" });
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk.text);
  expect(chunks).toEqual(["Hel", "lo"]);
  expect((await response).text).toBe("Hello");
  expect((await response).usage.totalTokens).toBe(8);
  expect(sent().body).toMatchObject({ stream: true, stream_options: { include_usage: true } });
});

function call(id: string, args: string) {
  return { id, type: "function", function: { name: "lookup", arguments: args } };
}

it("runs a Genkit tool and replays the assistant and result with the original call ID", async () => {
  const kit = app();
  const lookup = kit.defineTool({
    name: "lookup",
    description: "Look up a parcel.",
    inputSchema: z.object({ parcel: z.string() }),
  }, async ({ parcel }) => ({ parcel, locker: 6429 }));
  const request = call("a", '{"parcel":"BR7"}');
  fetchMock
    .mockResolvedValueOnce(completion({
      content: "Checking.", reasoning_content: "context", tool_calls: [request],
    }, "tool_calls"))
    .mockResolvedValueOnce(completion({ content: "6429" }));
  const result = await kit.generate({ model, tools: [lookup], prompt: "Find BR7" });
  expect(result.text).toBe("6429");
  expect(sent().body.tools).toMatchObject([{
    type: "function",
    function: { name: "lookup", description: "Look up a parcel.", parameters: {
      type: "object", properties: { parcel: { type: "string" } },
    } },
  }]);
  expect(sent(1).body.messages.slice(1)).toEqual([
    { role: "assistant", content: "Checking.", reasoning_content: "context", tool_calls: [request] },
    { role: "tool", tool_call_id: "a", content: '{"parcel":"BR7","locker":6429}' },
  ]);
});

it("merges interleaved streamed calls by index before emitting or running them", async () => {
  const kit = app();
  const lookup = kit.defineTool({
    name: "lookup", description: "Look up a number.", inputSchema: z.object({ n: z.number() }),
  }, async ({ n }) => `value ${n}`);
  fetchMock.mockResolvedValueOnce(sse(
    event({ tool_calls: [{ index: 0, ...call("a", '{"n":') }, { index: 1, ...call("b", '{"n":') }] }),
    event({ tool_calls: [{ index: 1, function: { arguments: "2}" } }] }),
    event({ tool_calls: [{ index: 0, function: { arguments: "1}" } }] }, "tool_calls"),
  )).mockResolvedValueOnce(sse(event({ content: "Done" }, "stop")));
  const { stream, response } = kit.generateStream({ model, tools: [lookup], prompt: "Find both" });
  const calls = [];
  for await (const chunk of stream) {
    for (const part of chunk.content) if (part.toolRequest) calls.push(part.toolRequest);
  }
  expect((await response).text).toBe("Done");
  expect(calls).toMatchObject([
    { ref: "a", name: "lookup", input: { n: 1 } },
    { ref: "b", name: "lookup", input: { n: 2 } },
  ]);
  expect(sent(1).body.messages.slice(-2)).toEqual([
    { role: "tool", tool_call_id: "a", content: "value 1" },
    { role: "tool", tool_call_id: "b", content: "value 2" },
  ]);
});

it.each([
  ["length", "{}"],
  ["content_filter", "{}"],
  ["tool_calls", '{"n":'],
  ["tool_calls", "[]"],
  ["tool_calls", "null"],
])("never executes invalid tool calls (%s, %s)", async (reason, args) => {
  const kit = app();
  const run = vi.fn(async () => "unexpected");
  const lookup = kit.defineTool({ name: "lookup", description: "Find a record." }, run);
  fetchMock.mockResolvedValueOnce(completion({ tool_calls: [call("a", args)] }, reason));
  await expect(kit.generate({ model, prompt: "Find", tools: [lookup] })).rejects.toThrow(/tool/);
  expect(run).not.toHaveBeenCalled();
});

it("rejects a stream with no finish reason", async () => {
  fetchMock.mockResolvedValueOnce(sse(event({ content: "partial" })));
  await expect(app().generate({ model, prompt: "Hi", onChunk: () => {} })).rejects.toThrow(/incomplete/);
});

it("rejects an empty completion", async () => {
  fetchMock.mockResolvedValueOnce(Response.json({ choices: [] }));
  await expect(app().generate({ model, prompt: "Hi" })).rejects.toThrow(/incomplete/);
});

it("passes Genkit tool choice and returns a call without executing it on request", async () => {
  const kit = app();
  const run = vi.fn(async () => "unexpected");
  const lookup = kit.defineTool({ name: "lookup", description: "Find a record." }, run);
  fetchMock.mockResolvedValueOnce(completion({ tool_calls: [call("a", "{}")] }, "tool_calls"));
  const result = await kit.generate({
    model, prompt: "Find", tools: [lookup], toolChoice: "required", returnToolRequests: true,
  });
  expect(sent().body.tool_choice).toBe("required");
  expect(result.toolRequests).toMatchObject([{ toolRequest: { name: "lookup", ref: "a", input: {} } }]);
  expect(run).not.toHaveBeenCalled();
});

it("does not silently drop media", async () => {
  await expect(app().generate({
    model, prompt: [{ media: { url: "https://example.org/photo.png" } }],
  })).rejects.toThrow(/media|text/i);
  expect(fetchMock).not.toHaveBeenCalled();
});
