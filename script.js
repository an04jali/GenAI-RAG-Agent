//first we Load Pdf
import * as dotenv from 'dotenv';//to use key and import env variables 
dotenv.config();
import { PDFLoader } from  '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/hf_transformers";
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from '@langchain/pinecone';

async function indexDocument(){ 
const PDF_PATH = './dsa.pdf';
const pdfLoader = new PDFLoader(PDF_PATH);
const rawDocs = await pdfLoader.load();
console.log("PDF loaded successfully.");
// console.log(rawDocs.length, 'rawDocs'); to check how many pages are loaded


//CREATE THE CHUNK
const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });
const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
console.log("Chunking Completed");
// console.log(chunkedDocs.length); to check how many chunks are created
// console.log(chunkedDocs[0].pageContent); to check the content of the first chunk
// console.log(chunkedDocs); to check all the chunks


//CREATE THE VECTOR STORE(coverting into vectors)
// Vector Embedding Model
const embeddings = new HuggingFaceTransformersEmbeddings({
    modelName: "Xenova/all-MiniLM-L6-v2",// model that convert word to vector
  });
console.log("Embeddings created successfully.");


  //database configuraTION
  //Step4:  Initialize Pinecone Client
  const pinecone = new Pinecone();
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);
console.log("Pinecone configured successfully.");

////create Langchain(mention document from where chunking is proceeding , embedding model  and in which vector database we are storing the data)
await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
    pineconeIndex,
    maxConcurrency: 5,
  });
console.log("Data Stored Successfully in Pinecone.");//pinecone is database to store the vector data and we are using langchain to connect the data with embedding model and vector database

}
indexDocument();