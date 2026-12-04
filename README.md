# RAG-Based Document Q&A System

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about PDF documents and receive context-based answers using Google Gemini and Qdrant.

The application processes PDF documents, converts their content into embeddings, stores them in a vector database, and retrieves relevant information to generate answers to user queries.

## Features

- **PDF Document Loading:** Extracts text from PDF files using LangChain's PyPDFLoader.
- **Text Chunking:** Splits extracted content into smaller, manageable chunks using RecursiveCharacterTextSplitter.
- **Text Embeddings:** Generates vector embeddings using Google's Gemini embedding model.
- **Vector Storage:** Stores document embeddings in Qdrant for efficient similarity-based retrieval.
- **Semantic Search:** Retrieves relevant document chunks based on the user's query.
- **Context-Based Answers:** Uses Google Gemini to generate answers using the retrieved document context.
- **Interactive CLI:** Allows users to ask multiple questions through the terminal.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline orchestration |
| Google Gemini API | Embeddings and response generation |
| Qdrant | Vector database |
| PyPDF | PDF processing |
| Docker | Running Qdrant locally |
| python-dotenv | Environment variable management |

## How It Works

1. **Document Loading:** The PDF document is loaded and its text is extracted.
2. **Text Splitting:** The extracted text is divided into smaller chunks with overlapping content.
3. **Embedding Generation:** Each chunk is converted into a numerical vector using Google's embedding model.
4. **Vector Storage:** The embeddings and corresponding document content are stored in Qdrant.
5. **Query Processing:** The user's question is converted into an embedding.
6. **Retrieval:** Qdrant searches for the most relevant document chunks using similarity search.
7. **Answer Generation:** The retrieved context is passed to Gemini, which generates a response based on the available information.

## Project Structure

```text
RAG-Document-QA/
│
├── .venv/                  # Python virtual environment
├── .env                    # API key (not uploaded to GitHub)
├── .gitignore
├── main.py                 # Main RAG application
├── requirements.txt        # Project dependencies
├── smaller_sample.pdf      # Sample PDF document
└── README.md
```

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/RAG-Document-QA.git
cd RAG-Document-QA
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

### 5. Start Qdrant

Make sure Docker Desktop is running and your Qdrant container is available.

If you haven't created a Qdrant container yet, run:

```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

Qdrant will be accessible locally at:

```text
http://localhost:6333
```

### 6. Run the Application

```bash
python main.py
```

Once the application starts, enter your questions in the terminal to interact with the document.

Type `exit` to stop the application.

## Configuration

The current implementation uses the following settings:

| Parameter | Value |
|---|---|
| Chunk Size | 1000 |
| Chunk Overlap | 400 |
| Retrieval Method | Similarity Search |
| Number of Retrieved Chunks (k) | 10 |
| Vector Database | Qdrant |
| Embedding Model | gemini-embedding-2-preview |
| Generative Model | gemini-3.8-flash |

## Future Improvements

- Support for multiple PDF documents.
- Improved retrieval through hybrid search and reranking.
- Source references and citations in generated answers.
- A web-based user interface.
- Response-time optimization.

## Notes

- The application currently uses a local Qdrant instance.
- The sample PDF is used as the document input.
- A valid Gemini API key and a running Qdrant instance are required.
- Keep your `.env` file private and never upload API keys to GitHub.

## License

This project is available for educational and learning purposes.