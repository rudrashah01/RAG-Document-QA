
import os
from dotenv import load_dotenv
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# 2. Load PDF
# --------------------------------------------------

pdf_path = Path(__file__).parent / "smaller_sample.pdf"

loader = PyPDFLoader(pdf_path)
docs = loader.load()


# --------------------------------------------------
# 3. Split document into chunks
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=400
)

chunks = text_splitter.split_documents(docs)

print("Number of chunks:", len(chunks))


# --------------------------------------------------
# 4. Create embeddings
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=os.getenv("GEMINI_API_KEY")
)


# --------------------------------------------------
# 5. Store vectors in Qdrant
# --------------------------------------------------

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="collection"
)

print("Vector store created and documents added successfully.")


# --------------------------------------------------
# 6. Create retriever
# --------------------------------------------------

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10}
)


# --------------------------------------------------
# 7. Initialize LLM
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
    max_tokens=500
)


# --------------------------------------------------
# 8. Create prompt template
# --------------------------------------------------

system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise."
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)


# --------------------------------------------------
# 9. Create RAG chain
# --------------------------------------------------

question_answer_chain = create_stuff_documents_chain(
    llm, prompt
)

rag_chain = create_retrieval_chain(
    retriever, question_answer_chain
)


# --------------------------------------------------
# 10. Ask questions through terminal
# --------------------------------------------------

print("\nRAG Application is ready!")
print("Type 'exit' to quit.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    if not query.strip():
        continue

    response = rag_chain.invoke({"input": query})

    print("\nAssistant:", response["answer"])
    print()
