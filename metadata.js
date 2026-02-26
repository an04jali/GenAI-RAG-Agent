process.env.LANGCHAIN_TRACING_V2 = "false";
process.env.LANGCHAIN_VERBOSE = "false";

import * as dotenv from "dotenv";
dotenv.config();

import readlineSync from "readline-sync";
import { ChatOllama } from "@langchain/community/chat_models/ollama";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/hf_transformers";
import { Pinecone } from "@pinecone-database/pinecone";
import { PineconeStore } from "@langchain/pinecone";
import { evaluate } from "mathjs";

async function main() {

  console.log("🚀 Autonomous AI Agent v5 Ready (RAG + Citations + Fast)\n");

  // 🧠 Local LLM
  const llm = new ChatOllama({
    model: "phi3",   // make sure `ollama run phi3` works
    temperature: 0.2,
  });

  // 🧠 Embeddings
  const embeddings = new HuggingFaceTransformersEmbeddings({
    modelName: "Xenova/all-MiniLM-L6-v2",
  });

  // 🧠 Pinecone
  const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY,
  });

  const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

  const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
    pineconeIndex,
  });

  // 🔁 Chat Loop
  while (true) {
    const input = readlineSync.question("Ask Agent --> ");

    if (input.toLowerCase() === "exit") {
      console.log("Goodbye 👋");
      process.exit(0);
    }

    try {

      // 🔢 SMART MATH ROUTER
      if (/^[0-9+\-*/().\s]+$/.test(input)) {
        const result = evaluate(input);
        console.log("\n🧮 Math Result:", result, "\n");
        continue;
      }

      // 📚 RAG SEARCH WITH METADATA
      let filter = null;

// Auto detect syllabus questions
if (input.toLowerCase().includes("syllabus")) {
  filter = { type: "SYLLABUS" };
}

const docs = await vectorStore.similaritySearch(input, 5, filter);

      let context = "";
      let sources = [];

      if (docs.length > 0) {
        context = docs.map(d => d.pageContent).join("\n\n");

        sources = docs.map(d =>
          `📄 ${d.metadata.source} (Page ${d.metadata.page})`
        );
      }

      // 🤖 LLM RESPONSE
      const response = await llm.invoke(`
You are an intelligent AI assistant specialized in Computer Science.

Rules:
- If context is provided, use it.
- If context is empty, answer from your knowledge.
- Be clear, concise, and accurate.
- Do NOT hallucinate unknown facts.

Context:
${context}

Question:
${input}
`);

      console.log("\n🤖 AI:", response.content);

      // 🔎 SHOW SOURCES
      if (sources.length > 0) {
        console.log("\n🔎 Sources:");
        sources.forEach(s => console.log(s));
      }

      console.log("\n");

    } catch (err) {
      console.log("\n⚠ Error:", err.message, "\n");
    }
  }
}

main();