# NewsQuery_FAISS
## Keywords
**Category:** News Processing, AI Q&A, Vector Database  
**Core Tech:** Ollama, FAISS, Python  
**Functions:** News Scraping, Vector Search, AI-Powered Question Answering

## Overview
**NewsQuery** is a lightweight project designed to **scan news content**, store it in a **vector database**, and allow users to **ask questions** about the news data through an AI model.

This project leverages:
- **Ollama** as the core AI engine for natural language understanding and Q&A generation.
- **FAISS** as the vector database to efficiently store and retrieve news embeddings.  

## Main Features
1. **News Scanning & Storage**
   - Automatically scan and process raw news data.
   - Generate embeddings for each news article and store them in FAISS.

2. **AI-Powered Q&A**
   - Query the stored news with natural language.
   - Ollama model retrieves relevant content and generates insightful answers.

## Tech Stack
- **Language:** Python  
- **AI Engine:** Ollama  
- **Vector Database:** FAISS  
- **Data Source:** News articles (scraped or manually provided)

## How to Use

This project includes **two main Python scripts**:

### **1. `document_faiss1.py` — Build Vector Database**
- **Purpose:**  
  Reads the news data from the `input/` folder, generates embeddings using **Ollama**, and stores them into a **FAISS vector database**.

- **Usage:**
  ```bash
  python document_faiss1.py

### **2. `app4_faiss.py` — Q&A Main Application**
- **Purpose:**  
  Loads the FAISS vector database and allows users to ask questions in natural language.  
  Retrieves relevant news data and generates answers using **Ollama**.

- **Usage:**
  ```bash
  python app4_faiss.py

