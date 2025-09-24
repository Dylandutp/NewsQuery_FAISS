# https://python.langchain.com/docs/integrations/text_embedding/ollama/
# https://python.langchain.com/docs/integrations/vectorstores/faiss/

from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
import faiss
import numpy as np
import os
import uuid
import sys

OLLAMA_URL = "http://192.168.0.98:11434"

class DocumentProcessor:
    def __init__(self, input_dir: list, ollama_url=OLLAMA_URL):
        self.input_dir = input_dir
        self.collection_name = sys.argv[1] if len(sys.argv) > 1 else "input_collection"
        self.embeddings = OllamaEmbeddings(
            base_url = ollama_url,
            model="snowflake-arctic-embed2"
        )
        self.dimension = 1024  # Vector dimension (same as before)
        self.text_chunks = []  # To store text chunks alongside vectors

    def read_data_from_txt(self, txt_path):
        print("Reading data...")
        loader = TextLoader(txt_path, encoding='utf-8')
        documents = loader.load()
        text = documents[0].page_content
        return text

    def read_data_from_pdf(self, pdf_path):
        print("Reading data...")
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
        return text

    def get_text_chunks(self, text):
        if not isinstance(text, str):
            raise ValueError(f"Expected string, got {type(text)}")
        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
            chunk_size=300,
            chunk_overlap=100,
            length_function=len,
        )
        chunks = text_splitter.split_text(text)
        return chunks

    def insert_data(self, vectors, vectors_length, name):
        print("Inserting data...")
        # 定義儲存路徑
        output_dir = "output"
        # output_path = f"{output_dir}/{self.collection_name}"
        output_path = os.path.join(output_dir, name)
        # 檢查並建立目錄
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created directory: {output_dir}")
        # 儲存索引到檔案
        vectors.save_local(output_path)
        print(f"Inserted {vectors_length} vectors into FAISS, FAISS index saved to {output_path}")

    def process_documents(self):
        try:
            for folder in self.input_dir:
                name = folder
                pth = os.path.join("input", folder)
                if not os.path.exists(pth):
                    continue
                print(f"* Start processing path: {pth}")
                docs = []
                for folder_path, _, files in os.walk(pth):
                    for idx, file in enumerate(files):
                        print(f">>> Processing {idx+1} of {len(files)}: {file}")
                        path = os.path.join(folder_path, file)
                        _, extension = os.path.splitext(file)
                        if extension[1:] == 'pdf':
                            raw_text = self.read_data_from_pdf(path)
                            docs = self.read_data_from_pdf(path)
                        elif extension[1:] == 'txt':
                            raw_text = self.read_data_from_txt(path)
                        else:
                            continue
                        docs.append(raw_text)
                print("Embedding...")
                vectors = self.embeddings.embed_documents(docs)
                text_embedding_pairs = zip(docs, vectors)
                print("Embedding completed")

                vector_store = FAISS.from_embeddings(text_embedding_pairs, self.embeddings)
                self.insert_data(vector_store, len(vectors), name)

                print("Processing completed")
        except Exception as err:
            print(err)

def vector_search(index, query_embedding, text_array, k=1):
    distances, indices = index.search(
        np.array([query_embedding]), k)
    return [(text_array[i], float(dist)) for dist, i in zip(distances[0], indices[0])]

if __name__ == "__main__":
    # directory = "input/"+sys.argv[1] if len(sys.argv) > 1 else "input"
    if len(sys.argv) < 2:
        dir = input("ENTER Input folder name (If you want to enter multiple folder, please seperate it with SPACED): ")
        directory = dir.split(" ")
    else:
        directory = sys.argv[1:]
    processor = DocumentProcessor(input_dir=directory)
    processor.process_documents()
    print("完成")

