"""
Document Question-Answering Assistant using Claude API

A simple RAG (Retrieval-Augmented Generation) tool that reads a document
(PDF, Word, or plain text), splits it into chunks, and answers questions
about its content using Claude's API — selecting the most relevant
chunks for each question.
"""

import os
import sys
from dotenv import load_dotenv
from anthropic import Anthropic
from pypdf import PdfReader
from docx import Document

# ---------- Configuration ----------
CHUNK_SIZE = 1500       # characters per chunk
CHUNK_OVERLAP = 200     # overlap between chunks to preserve context
TOP_K_CHUNKS = 3        # number of chunks to send per question
MODEL_NAME = "claude-sonnet-4-5"


def load_pdf_text(file_path: str) -> str:
    """Extract text from a PDF file."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text, len(reader.pages)


def load_docx_text(file_path: str) -> str:
    """Extract text from a Word (.docx) file."""
    doc = Document(file_path)
    text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    return text, len(doc.paragraphs)


def load_txt_text(file_path: str) -> str:
    """Extract text from a plain text file."""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text, text.count("\n") + 1


def load_document(file_path: str) -> tuple[str, int]:
    """
    Load text from a document based on its file extension.
    Supports .pdf, .docx, and .txt files.
    Returns (extracted_text, unit_count) where unit_count is
    pages for PDFs, paragraphs for Word docs, or lines for text files.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No such file: '{file_path}'")

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        text, unit_count = load_pdf_text(file_path)
        unit_label = "pages"
    elif extension == ".docx":
        text, unit_count = load_docx_text(file_path)
        unit_label = "paragraphs"
    elif extension == ".txt":
        text, unit_count = load_txt_text(file_path)
        unit_label = "lines"
    else:
        raise ValueError(
            f"Unsupported file type: '{extension}'. "
            f"Supported types: .pdf, .docx, .txt"
        )

    if not text.strip():
        raise ValueError("No extractable text found in this document.")

    return text, unit_count, unit_label


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks for retrieval."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def score_chunk(chunk: str, question: str) -> int:
    """
    Simple relevance score: count how many question words
    appear in the chunk (case-insensitive). This is a lightweight
    stand-in for real embeddings-based retrieval.
    """
    question_words = set(question.lower().split())
    chunk_lower = chunk.lower()
    return sum(1 for word in question_words if word in chunk_lower)


def get_relevant_chunks(chunks: list[str], question: str, top_k: int) -> list[str]:
    """Return the top_k chunks most relevant to the question."""
    scored = [(score_chunk(chunk, question), chunk) for chunk in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


def ask_claude(client: Anthropic, context: str, question: str) -> str:
    """Send context + question to Claude and return the answer text."""
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Here are relevant excerpts from a document:\n\n"
                    f"{context}\n\n"
                    f"Question: {question}\n\n"
                    f"Answer based only on the provided excerpts. "
                    f"If the answer isn't in the excerpts, say so."
                ),
            }
        ],
    )
    return response.content[0].text


def main():
    load_dotenv()

    try:
        client = Anthropic()
    except Exception as e:
        print(f"Error initializing Claude client: {e}")
        print("Check that ANTHROPIC_API_KEY is set correctly in your .env file.")
        sys.exit(1)

    file_path = input(
        "Enter the document file name (.pdf, .docx, or .txt): "
    ).strip()

    try:
        full_text, unit_count, unit_label = load_document(file_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        sys.exit(1)

    chunks = split_into_chunks(full_text, CHUNK_SIZE, CHUNK_OVERLAP)

    print(f"\n✅ Loaded '{file_path}' ({unit_count} {unit_label}, {len(chunks)} chunks)")
    print("Ask a question about the document, or type 'exit' to quit.\n")

    while True:
        question = input("Your question: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        if not question:
            continue

        relevant_chunks = get_relevant_chunks(chunks, question, TOP_K_CHUNKS)
        context = "\n\n---\n\n".join(relevant_chunks)

        try:
            answer = ask_claude(client, context, question)
        except Exception as e:
            print(f"Error calling Claude API: {e}")
            continue

        print("\nClaude's answer:")
        print(answer)
        print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()



