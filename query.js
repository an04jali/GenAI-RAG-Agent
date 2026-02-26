import * as dotenv from 'dotenv';
dotenv.config();

import readlineSync from 'readline-sync';
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/hf_transformers";
import { Pinecone } from '@pinecone-database/pinecone';
import { ChatOllama } from "@langchain/community/chat_models/ollama";

const llm = new ChatOllama({
  baseUrl: "http://localhost:11434",
  model: "tinyllama",
});

const History = [];

// 🔹 Query Rewriting
async function transformQuery(question) {
  History.push({
    role: 'user',
    parts: [{ text: question }]
  });

  const response = await llm.invoke(
    `You are a query rewriting expert.
    Based on the provided chat history, rephrase the "Follow Up user Question"
    into a complete, standalone question that can be understood without the chat history.
    Only output the rewritten question and nothing else.
    
    Question: ${question}`
  );

  //now  remove temporary user entry
  History.pop();

  return response.content;
}

// 🔹 Main Chat Function
async function chatting(question) {
  // Step 1: Rephrase query
  const rewrittenQuery = await transformQuery(question);

  // Step 2: Convert rewritten query into vector
  const embeddings = new HuggingFaceTransformersEmbeddings({
    modelName: "Xenova/all-MiniLM-L6-v2",
  });

  const queryVector = await embeddings.embedQuery(rewrittenQuery);

  // Step 3: Connect to Pinecone
  const pinecone = new Pinecone();
  const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

  const searchResults = await pineconeIndex.query({
    topK: 10,
    vector: queryVector,
    includeMetadata: true,
  });

  const context = searchResults.matches
    .map(match => match.metadata.text)
    .join("\n\n---\n\n");

  // Step 4: Push user query to history
  History.push({
    role: 'user',
    parts: [{ text: question }]
  });

  // Step 5: Generate Answer with Context
  const response = await llm.invoke(
    `You have to behave like a Data Structure and Algorithm Expert.
    You will be given a context of relevant information and a user question.
    Your task is to answer the user's question based ONLY on the provided context.
    If the answer is not in the context, you must say "I could not find the answer in the provided document."
    Keep your answers clear, concise, and educational.

    Context:
    ${context}

    Question:
    ${question}`
  );

  const text = response.content;
  History.push({ role: 'model', parts: [{ text }] });

  console.log("\n" + text + "\n");
}

// 🔹 Run Loop
async function main() {
  while (true) {
    const userProblem = readlineSync.question("Ask me anything--> ");
    await chatting(userProblem);
  }
}

main();