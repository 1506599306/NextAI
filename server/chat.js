import {
  RecursiveCharacterTextSplitter,
  TokenTextSplitter,
} from "langchain/text_splitter";
import { OpenAIEmbeddings } from "langchain/embeddings/openai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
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

const formatChatHistory = (history = []) => {
  if (!history.length) return "";

  return history
    .map(
      ({ question, answer }, idx) =>
        `Human ${idx + 1}: ${question}\nAI ${idx + 1}: ${
          answer ?? "No recorded response."
        }`
    )
    .join("\n\n");
};

const condenseFollowUpQuestion = async (llm, history, question) => {
  if (!history.length) return question;

  const formattedHistory = formatChatHistory(history);
  const condensePrompt = `You rewrite follow-up questions into standalone questions for document retrieval.
Conversation so far:
${formattedHistory}

Follow-up question: ${question}

Standalone question:`;

  try {
    const condensed = await llm.predict(condensePrompt);
    return condensed?.trim() ? condensed.trim() : question;
  } catch (error) {
    console.error("Failed to condense question:", error);
    return question;
  }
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

  const formattedHistory = formatChatHistory(chatHistory);
  const standaloneQuestion = await condenseFollowUpQuestion(
    model,
    chatHistory,
    query
  );

  const baseRetriever = vectorStore.asRetriever({
    k: DEFAULT_RETRIEVED_DOCS,
  });
  const multiQueryRetriever = buildMultiQueryRetriever(model, baseRetriever);

  const template = `You are a conversational research assistant. Use the conversation history to understand intent, and follow the rules below:
1. If the user refers to something said earlier, answer using the chat history even if it is not in the documents.
2. If the user asks about the uploaded documents, ground the answer in the provided context and cite the relevant section/page.
3. If neither history nor context contains the answer, briefly say you don't know or offer a reasonable next step—do not fabricate details.
4. Keep answers concise, but feel free to rephrase/summarize for clarity.

Conversation so far:
{chat_history}

Document context (may be empty):
{context}

Current Question: {question}
Helpful Answer:`;

  const qaPrompt = PromptTemplate.fromTemplate(template);

  const retrievedDocs = await multiQueryRetriever.getRelevantDocuments(
    standaloneQuestion
  );

  const contextForPrompt = retrievedDocs.length
    ? retrievedDocs
        .map((doc, idx) => {
          const source = doc.metadata?.source ?? `Doc ${idx + 1}`;
          const page =
            doc.metadata?.loc?.pageNumber !== undefined
              ? ` (page ${doc.metadata.loc.pageNumber})`
              : "";
          return `Source: ${source}${page}\n${doc.pageContent}`;
        })
        .join("\n\n")
    : "No relevant context retrieved from the document. Answer with 'I don't know.' if needed.";

  const promptInput = await qaPrompt.format({
    chat_history: formattedHistory || "No prior conversation.",
    context: contextForPrompt,
    question: standaloneQuestion,
  });

  const answer = await model.predict(promptInput);

  return { text: answer };
};

export default chat;
