import {
  RecursiveCharacterTextSplitter,
  TokenTextSplitter,
} from "langchain/text_splitter";
import { OpenAIEmbeddings } from "langchain/embeddings/openai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { ConversationalRetrievalChain } from "langchain/chains";
import { ChatOpenAI } from "langchain/chat_models/openai";
import { PromptTemplate } from "langchain/prompts";

import { PDFLoader } from "langchain/document_loaders/fs/pdf";
import { Document } from "langchain/document";

const DEFAULT_CHUNK_SIZE = 1000;
const DEFAULT_CHUNK_OVERLAP = 150;
const DEFAULT_TOKEN_CHUNK_SIZE = 1200;
const DEFAULT_TOKEN_CHUNK_OVERLAP = 150;
const DEFAULT_RETRIEVED_DOCS = 6;
const DEFAULT_QUERY_VARIATIONS = 4;

const sanitizeQueryLine = (line) =>
  line.replace(/^\d+[\).\s-]*/, "").replace(/^[-*]\s*/, "").trim();

const generateAlternativeQueries = async (llm, question, queryCount) => {
  const prompt = `You are a retrieval specialist. Rephrase the user's question into ${queryCount} diverse search queries that capture different ways someone might ask the same thing.
Return each query on its own line without numbering or extra commentary.
Original question: ${question}`;

  try {
    const raw = await llm.predict(prompt);
    return raw
      .split("\n")
      .map(sanitizeQueryLine)
      .filter(Boolean)
      .slice(0, queryCount);
  } catch (error) {
    console.error("Failed to generate alternative queries:", error);
    return [];
  }
};

const buildMultiQueryRetriever = (llm, baseRetriever, options = {}) => {
  const { queryCount = DEFAULT_QUERY_VARIATIONS } = options;

  return {
    getRelevantDocuments: async (question) => {
      const altQueries = await generateAlternativeQueries(
        llm,
        question,
        queryCount
      );
      const combinedQueries = [question, ...altQueries];
      const seen = new Set();
      const aggregatedDocs = [];

      for (const q of combinedQueries) {
        const docs = await baseRetriever.getRelevantDocuments(q);
        docs.forEach((doc) => {
          const key = `${doc.metadata?.source ?? ""}-${
            doc.metadata?.loc?.pageNumber ?? ""
          }-${doc.pageContent}`;
          if (!seen.has(key)) {
            seen.add(key);
            aggregatedDocs.push(doc);
          }
        });
      }

      return aggregatedDocs;
    },
  };
};

const looksLikeHeading = (line = "") => {
  if (!line) return false;

  const normalized = line.trim();
  if (!normalized) return false;
  if (normalized.length > 140) return false;

  const headingKeywords = [
    "chapter",
    "section",
    "introduction",
    "overview",
    "summary",
    "conclusion",
    "appendix",
    "background",
  ];

  const keywordMatch = headingKeywords.some((keyword) =>
    normalized.toLowerCase().startsWith(keyword)
  );
  const numberedHeading = /^[0-9]+(\.[0-9]+)*(\s|-)/.test(normalized);
  const allCaps = /^[A-Z0-9\s,.'-]+$/.test(normalized) && /[A-Z]/.test(normalized);

  return keywordMatch || numberedHeading || allCaps;
};

const splitDocumentsByStructure = (docs) => {
  const structuredDocs = [];

  docs.forEach((doc) => {
    const lines = doc.pageContent.split(/\r?\n/);
    let buffer = [];
    let currentTitle = doc.metadata?.sectionTitle || null;

    const flushBuffer = () => {
      if (!buffer.length) return;
      const content = buffer.join("\n").trim();
      if (!content) {
        buffer = [];
        return;
      }

      structuredDocs.push(
        new Document({
          pageContent: content,
          metadata: {
            ...doc.metadata,
            sectionTitle: currentTitle || doc.metadata?.sectionTitle || null,
          },
        })
      );
      buffer = [];
    };

    lines.forEach((line) => {
      const trimmed = line.trim();
      if (looksLikeHeading(trimmed)) {
        flushBuffer();
        currentTitle = trimmed;
      } else {
        buffer.push(line);
      }
    });

    flushBuffer();
  });

  return structuredDocs.length ? structuredDocs : docs;
};

// NOTE: change this default filePath to any of your default file name
const chat = async (filePath = "./uploads/Ma.pdf", query, chatHistory = []) => {
  const loader = new PDFLoader(filePath);
  const data = await loader.load();

  const structuredDocs = splitDocumentsByStructure(data);

  const tokenSplitter = new TokenTextSplitter({
    chunkSize: DEFAULT_TOKEN_CHUNK_SIZE,
    chunkOverlap: DEFAULT_TOKEN_CHUNK_OVERLAP,
    encodingName: "cl100k_base",
  });

  let splitDocs = await tokenSplitter.splitDocuments(structuredDocs);

  if (!splitDocs.length) {
    const fallbackSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: DEFAULT_CHUNK_SIZE,
      chunkOverlap: DEFAULT_CHUNK_OVERLAP,
    });
    splitDocs = await fallbackSplitter.splitDocuments(data);
  }

  const embeddings = new OpenAIEmbeddings({
    openAIApiKey: process.env.REACT_APP_OPENAI_API_KEY,
  });

  const vectorStore = await MemoryVectorStore.fromDocuments(
    splitDocs,
    embeddings
  );

  const model = new ChatOpenAI({
    modelName: "gpt-5.1",
    openAIApiKey: process.env.REACT_APP_OPENAI_API_KEY,
  });

  const baseRetriever = vectorStore.asRetriever({
    k: DEFAULT_RETRIEVED_DOCS,
  });
  const multiQueryRetriever = buildMultiQueryRetriever(model, baseRetriever);

  const template = `Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Use three sentences maximum and keep the answer as concise as possible.


{context}
Question: {question}
Helpful Answer:`;

  const qaPrompt = PromptTemplate.fromTemplate(template);

  const chain = ConversationalRetrievalChain.fromLLM(
    model,
    multiQueryRetriever,
    {
      qaPrompt,
      // returnSourceDocuments: true,
    }
  );

  const response = await chain.call({
    question: query,
    chat_history: chatHistory,
  });

  return response;
};

export default chat;
