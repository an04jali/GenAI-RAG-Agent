# 📄 Multi-Document RAG AI Assistant

A Retrieval-Augmented Generation (RAG) based AI assistant that answers user queries from multiple uploaded PDF documents with citation support.

Built using LangChain, Groq (LLaMA3), Pinecone vector database, and HuggingFace embeddings.

---

## 🚀 Features

- 📂 Multi-PDF document ingestion
- ✂️ Intelligent text chunking
- 🔎 Semantic search using Pinecone
- 🤖 LLaMA3-powered contextual responses (Groq API)
- 📚 Citation-supported answers
- 🛡️ Strict context-only mode to reduce hallucinations

---

## 🏗️ Architecture

1. Upload PDFs
2. Parse & extract text
3. Chunk documents
4. Generate embeddings (HuggingFace)
5. Store vectors in Pinecone
6. Retrieve relevant context
7. Generate answer using Groq (LLaMA3)

---

## 🛠️ Tech Stack

- Node.js
- Express.js
- LangChain
- Groq API (LLaMA3)
- Pinecone (Vector DB)
- HuggingFace Embeddings

---

## 📦 Installation

```bash
git clone https://github.com/your-username/your-repo.git
cd your-repo
npm install
