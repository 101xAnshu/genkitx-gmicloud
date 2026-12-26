import assert from "node:assert/strict";
import { genkit, z } from "genkit";
import { deepSeekV41Flash, gmicloud, qwen38Flash } from "genkitx-gmicloud";

async function smoke() {
  const app = genkit({ plugins: [gmicloud()] });
  let calls = 0;
  const lookup = app.defineTool(
    {
      name: "lookup",
      description: "Look up the locker number for a parcel.",
      inputSchema: z.object({ parcel: z.string() }),
      outputSchema: z.string(),
    },
    async ({ parcel }) => {
      assert.equal(parcel, "BR7");
      calls++;
      return "6429";
    },
  );

  for (const model of [deepSeekV41Flash, qwen38Flash]) {
    console.log(`Checking ${model.name}`);
    const config = { temperature: 0, maxOutputTokens: 1024 };
    const reply = await app.generate({
      model,
      config,
      system: "Reply with only the code word in uppercase.",
      messages: [
        { role: "user", content: [{ text: "The code word is tulip." }] },
        { role: "model", content: [{ text: "Understood." }] },
      ],
      prompt: "What is the code word?",
    });
    assert.equal(reply.text.trim(), "TULIP");
    console.log(`${model.name}: system + multi-turn OK`);

    const { stream, response } = app.generateStream({
      model,
      config,
      prompt: "Output only the numbers 1 to 10, separated by spaces.",
    });
    let text = "";
    let chunks = 0;
    for await (const chunk of stream) {
      text += chunk.text;
      if (chunk.text) chunks++;
    }
    assert.ok(chunks > 0);
    assert.equal(text, (await response).text);
    assert.equal(text.trim(), "1 2 3 4 5 6 7 8 9 10");
    console.log(`${model.name}: stream OK (${chunks} text chunks)`);

    calls = 0;
    const result = await app.generate({
      model,
      config,
      tools: [lookup],
      maxTurns: 3,
      prompt: "Call lookup for parcel BR7, then reply with only the locker number.",
    });
    assert.equal(calls, 1);
    assert.equal(result.text.trim(), "6429");
    console.log(`${model.name}: tool round trip OK`);
  }
}

if (!process.env.GMI_API_KEY?.trim()) {
  console.log("SKIP: GMI_API_KEY is not set.");
} else {
  await smoke().catch((error: unknown) => {
    const status = error instanceof Error ? error.message.match(/HTTP \d{3}/)?.[0] : undefined;
    console.error("Smoke failed:", status ?? (error instanceof Error ? error.name : "unknown error"));
    process.exitCode = 1;
  });
}
