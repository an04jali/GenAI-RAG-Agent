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

  console.log("🚀 Autonomous AI Agent v6 Ready (Smart Routing + Fast + Citations)\n");

  // ⚡ Faster LLM
  const llm = new ChatOllama({
    model: "phi3",
    temperature: 0,
    numPredict: 200,
  });

  // 🧠 Embeddings
  const embeddings = new HuggingFaceTransformersEmbeddings({
    modelName: "Xenova/all-MiniLM-L6-v2",
  });

  // 📡 Pinecone
  const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY,
  });

  const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

  const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
    pineconeIndex,
  });

  console.log("⚡ Vector DB Connected — Ready\n");

  while (true) {

    const input = readlineSync.question("Ask Agent --> ");

    if (input.toLowerCase() === "exit") {
      console.log("Goodbye 👋");
      process.exit(0);
    }

    try {

      // =============================
      // 🔢 SMART MATH ROUTER
      // =============================
      if (/^[0-9+\-*/().\s]+$/.test(input)) {
        const result = evaluate(input);
        console.log("\n🧮 Math Result:", result, "\n");
        continue;
      }

      // =============================
      // 📚 SMART RAG SEARCH
      // =============================

      const docsAll = await vectorStore.similaritySearch(input, 5);

      let docs = docsAll;

      const lower = input.toLowerCase();

      // 🎯 Manual metadata filtering (SAFE FIX)
      if (
        lower.includes("syllabus") ||
        lower.includes("unit") ||
        lower.includes("course")
      ) {
        docs = docsAll.filter(d => d.metadata.type === "SYLLABUS");
      }

      let context = "";
      let sources = [];

      if (docs.length > 0) {
        context = docs
          .map(d => d.pageContent.substring(0, 500))
          .join("\n\n");

        sources = docs.map(d =>
          `📄 ${d.metadata.source} (Page ${d.metadata.page})`
        );
      }

      // =============================
      // 🤖 LLM RESPONSE
      // =============================

      const response = await llm.invoke(`
You are an intelligent AI assistant specialized in Computer Science.

Rules:
- Use context if available.
- If context missing, answer from knowledge.
- Be concise and accurate.
- No hallucination.

Context:
${context}

Question:
${input}
`);

      console.log("\n🤖 AI:", response.content);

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