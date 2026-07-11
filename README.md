# Document Q&A Assistant

A simple RAG (Retrieval-Augmented Generation) tool that reads documents (PDF, Word, or plain text), splits them into chunks, and answers questions about their content using Claude's API — automatically selecting the most relevant sections for each question.

## Features

- Supports multiple file formats: `.pdf`, `.docx`, `.txt`
- Splits large documents into overlapping chunks for better context handling
- Selects the most relevant chunks per question (lightweight retrieval)
- Interactive command-line interface — ask multiple questions in one session
- Clean error handling for missing files and API issues

## Tech Stack

- Python
- [Anthropic Claude API](https://www.anthropic.com/) (claude-sonnet-4-5)
- `pypdf` for PDF parsing
- `python-docx` for Word documents
- `python-dotenv` for environment variable management

## Setup

1. Clone this repository
   ```bash
   git clone https://github.com/Ibraheem988/pdf-word-qa-assistant.git
   cd pdf-word-qa-assistant  