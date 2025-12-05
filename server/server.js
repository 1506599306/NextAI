import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import multer from "multer"; // Import multer
import chat from "./chat.js";

dotenv.config();

const app = express();
app.use(cors());

// Configure multer
const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    cb(null, "uploads/");
  },
  filename: function (req, file, cb) {
    cb(null, file.originalname);
  },
});
const upload = multer({ storage: storage });

const PORT = 5001;

let filePath;
let chatHistory = [];

app.post("/upload", upload.single("file"), async (req, res) => {
  try {
    // Use multer to handle file upload
    if (!req.file) {
      return res.status(400).send("No file uploaded.");
    }
    filePath = req.file.path; // The path where the file is temporarily saved
    chatHistory = []; // reset chat history when a new document is uploaded
    res.send(filePath + " upload successfully.");
  } catch (error) {
    console.error("Upload error:", error);
    res.status(500).send("File upload failed: " + error.message);
  }
});

app.get("/chat", async (req, res) => {
  try {
    if (!filePath) {
      return res.status(400).send("Please upload a PDF file first.");
    }
    const question = req.query.question;
    if (!question) {
      return res.status(400).send("Question parameter is required.");
    }

    const chatHistoryString = chatHistory
      .map(
        ({ question: q, answer: a }) => `Human: ${q}\nAI: ${a ?? "Unknown"}`
      )
      .join("\n");

    const resp = await chat(filePath, question, chatHistoryString); // Pass the file path to your main function
    const answer = resp?.text ?? "No answer generated.";

    chatHistory = [...chatHistory, { question, answer }].slice(-10);

    res.send(answer);
  } catch (error) {
    console.error("Chat error:", error);
    res.status(500).send("Error processing request: " + error.message);
  }
});

app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});
