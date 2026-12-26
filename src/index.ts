import { GenerationCommonConfigSchema, GenkitError, modelRef, type z } from "genkit";
import { genkitPlugin, type GenkitPlugin } from "genkit/plugin";
import { GmiApiError, GmiClient, GmiError } from "gmicloud-sdk";
import { chatParams, chatResponse } from "./chat.js";

export interface GMICloudOptions {
  apiKey?: string;
  baseURL?: string;
}

type ChatConfig = Pick<
  z.infer<typeof GenerationCommonConfigSchema>,
  "temperature" | "maxOutputTokens" | "topP" | "topK" | "stopSequences"
>;

const configSchema: z.ZodType<ChatConfig> = GenerationCommonConfigSchema.pick({
  temperature: true,
  maxOutputTokens: true,
  topP: true,
  topK: true,
  stopSequences: true,
});

function chatModel(id: string) {
  return modelRef({
    name: `gmicloud/${id}`,
    configSchema,
    info: {
      label: `GMI Cloud - ${id}`,
      supports: {
        multiturn: true,
        systemRole: true,
        tools: true,
        toolChoice: true,
        media: false,
        output: ["text"],
      },
    },
  });
}

export const deepSeekV41Flash = chatModel("deepseek-ai/DeepSeek-V4.1-Flash");
export const qwen38Flash = chatModel("Qwen/Qwen3.8-Flash");

export function gmicloud(options: GMICloudOptions = {}): GenkitPlugin {
  return genkitPlugin("gmicloud", async (app) => {
    const apiKey = (options.apiKey ?? process.env.GMI_API_KEY)?.trim();
    if (!apiKey) {
      throw new GenkitError({
        status: "FAILED_PRECONDITION",
        message: "Pass apiKey to gmicloud() or set GMI_API_KEY.",
      });
    }
    const client = new GmiClient({ apiKey, baseUrl: options.baseURL });
    for (const model of [deepSeekV41Flash, qwen38Flash]) {
      const id = model.name.slice("gmicloud/".length);
      app.defineModel(
        { apiVersion: "v2", name: model.name, ...model.info, configSchema },
        async (request, { streamingRequested, sendChunk, abortSignal }) => {
          const params = chatParams(id, request);
          const http = { signal: abortSignal };
          try {
            if (!streamingRequested) {
              return chatResponse(await client.chat.completions.create(params, http));
            }
            const stream = await client.chat.completions.stream(
              { ...params, stream: true, stream_options: { include_usage: true } },
              http,
            );
            for await (const chunk of stream) {
              const text = chunk.choices?.[0]?.delta?.content;
              if (text) sendChunk({ content: [{ text }] });
            }
            const response = chatResponse(await stream.finalCompletion());
            const calls = response.message?.content.filter((part) => part.toolRequest);
            if (calls?.length) sendChunk({ content: calls });
            return response;
          } catch (error) {
            // Provider error bodies can echo credentials. Keep them out of Genkit traces.
            if (error instanceof GmiApiError) {
              throw new Error(`GMI Cloud request failed (HTTP ${error.status}).`);
            }
            if (error instanceof GmiError) {
              throw new Error(`GMI Cloud request failed (${error.name}).`);
            }
            throw error;
          }
        },
      );
    }
  });
}
