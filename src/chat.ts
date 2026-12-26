import type {
  GenerationCommonConfigSchema,
  MessageData,
  ModelRequest,
  ModelResponseData,
  Part,
} from "genkit";
import type {
  ChatCompletion,
  ChatCompletionCreateParamsNonStreaming,
  ChatCompletionMessageParam,
  ChatCompletionMessageToolCall,
} from "gmicloud-sdk";

function messages({ role, content, metadata }: MessageData): ChatCompletionMessageParam[] {
  if (role === "tool") {
    return content.map(({ toolResponse }) => {
      if (!toolResponse?.ref) throw new Error("A tool response needs a call reference.");
      const { ref, output } = toolResponse;
      return {
        role: "tool",
        tool_call_id: ref,
        content: typeof output === "string" ? output : JSON.stringify(output ?? null),
      };
    });
  }

  let text = "";
  const calls: ChatCompletionMessageToolCall[] = [];
  for (const part of content) {
    if (typeof part.text === "string") {
      text += part.text;
    } else if (role === "model" && part.toolRequest?.ref) {
      const { ref, name, input } = part.toolRequest;
      calls.push({
        id: ref,
        type: "function",
        function: { name, arguments: JSON.stringify(input ?? {}) },
      });
    } else {
      throw new Error("GMI Cloud chat expects text or a tool call with a reference.");
    }
  }
  if (role !== "model") return [{ role, content: text }];
  const reasoning = metadata?.gmicloudReasoning;
  return [{
    role: "assistant",
    content: text || null,
    tool_calls: calls.length ? calls : undefined,
    reasoning_content: typeof reasoning === "string" ? reasoning : undefined,
  }];
}

export function chatParams(
  model: string,
  { messages: history, config, tools, toolChoice }: ModelRequest<typeof GenerationCommonConfigSchema>,
): ChatCompletionCreateParamsNonStreaming {
  return {
    model,
    messages: history.flatMap(messages),
    temperature: config?.temperature,
    max_tokens: config?.maxOutputTokens,
    top_p: config?.topP,
    top_k: config?.topK,
    stop: config?.stopSequences,
    tools: tools?.length ? tools.map(({ name, description, inputSchema }) => ({
      type: "function",
      function: { name, description, parameters: inputSchema ?? { type: "object", properties: {} } },
    })) : undefined,
    tool_choice: tools?.length ? toolChoice : undefined,
  };
}

function toolPart(call: ChatCompletionMessageToolCall): Part {
  if (!call.id || !call.function?.name || typeof call.function.arguments !== "string") {
    throw new Error("GMI Cloud returned an incomplete tool call.");
  }
  let input: unknown;
  try {
    input = JSON.parse(call.function.arguments || "{}");
  } catch {
    throw new Error("GMI Cloud returned invalid tool arguments.");
  }
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    throw new Error("GMI Cloud tool arguments must be a JSON object.");
  }
  return { toolRequest: { ref: call.id, name: call.function.name, input } };
}

export function chatResponse({ choices, usage }: ChatCompletion): ModelResponseData {
  const choice = choices?.[0];
  if (!choice?.message || !choice.finish_reason) {
    throw new Error("GMI Cloud returned an incomplete chat completion.");
  }
  const { message, finish_reason: reason } = choice;
  const calls = message.tool_calls ?? [];
  const content: Part[] = [];
  if (message.content) content.push({ text: message.content });
  if (calls.length) {
    if (reason !== "stop" && reason !== "tool_calls") {
      throw new Error("GMI Cloud returned an unfinished tool call.");
    }
    content.push(...calls.map(toolPart));
  } else if (reason === "tool_calls") {
    throw new Error("GMI Cloud returned no tool calls.");
  }

  const finishReason = reason === "content_filter" ? "blocked"
    : reason === "length" ? "length"
    : reason === "stop" || reason === "tool_calls" ? "stop"
    : "other";
  return {
    message: {
      role: "model",
      content,
      // Some reasoning models require this field when replaying tool calls.
      metadata: calls.length && message.reasoning_content
        ? { gmicloudReasoning: message.reasoning_content }
        : undefined,
    },
    finishReason,
    usage: usage ? {
      inputTokens: usage.prompt_tokens,
      outputTokens: usage.completion_tokens,
      totalTokens: usage.total_tokens,
    } : undefined,
  };
}
