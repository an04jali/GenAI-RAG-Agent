process.env.LANGCHAIN_TRACING_V2 = "false";
process.env.LANGCHAIN_VERBOSE = "false";

import * as dotenv from "dotenv";
dotenv.config();

import express from "express";
import cors from "cors";
import { ChatOllama } from "@langchain/community/chat_models/ollama";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/hf_transformers";
import { Pinecone } from "@pinecone-database/pinecone";
import { PineconeStore } from "@langchain/pinecone";
import { evaluate } from "mathjs";

const app = express();
app.use(cors());
app.use(express.json());

console.log("🚀 Starting Autonomous AI API...");

// ================= LLM =================
const llm = new ChatOllama({
  model: "phi3",
  temperature: 0,
  numPredict: 200,
});

// ================= EMBEDDINGS =================
const embeddings = new HuggingFaceTransformersEmbeddings({
  modelName: "Xenova/all-MiniLM-L6-v2",
});

// ================= PINECONE =================
const pinecone = new Pinecone({
  apiKey: process.env.PINECONE_API_KEY,
});

const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
  pineconeIndex,
});

console.log("⚡ Vector DB Connected");

// ================= API ROUTE =================
app.post("/ask", async (req, res) => {
  try {
    const question = req.body.question;

    if (!question) {
      return res.status(400).json({ error: "Question is required" });
    }

    // 🔢 Math Router
    if (/^[0-9+\-*/().\s]+$/.test(question)) {
      const result = evaluate(question);
      return res.json({ type: "math", answer: result });
    }

    // 📚 RAG Search
    const docs = await vectorStore.similaritySearch(question, 2);

    let context = "";
    let sources = [];

    if (docs.length > 0) {
      context = docs
        .map((d) => d.pageContent.substring(0, 500))
        .join("\n\n");

      sources = docs.map(
        (d) => `${d.metadata.source} (Page ${d.metadata.page})`
      );
    }

    const response = await llm.invoke(`
You are an intelligent AI assistant specialized in Computer Science.

Rules:
- Use context if available
- If no context, answer normally
- Be concise
- No hallucination

Context:
${context}

Question:
${question}
`);

    res.json({
      type: "ai",
      answer: response.content,
      sources: sources,
    });

  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ================= START SERVER =================
const PORT = 3000;

app.listen(PORT, () => {
  console.log(`🌐 AI API running at http://localhost:${PORT}`);
});