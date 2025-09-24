from ollama import Client
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
import os
import argparse
import requests
import numpy as np
import sys

OLLAMA_URL = "http://192.168.0.98:11434"

class DocumentProcessor:
    def __init__(self, data_dir, ollama_url=OLLAMA_URL):
        self.ollama_url = ollama_url
        self.completion_model = "gemma3:27b"  # qwq:32b qwen2.5:72b gemma3:27b
        self.embeddings = OllamaEmbeddings(
            base_url = ollama_url,
            model="snowflake-arctic-embed2"
        )
        # 載入 FAISS 索引
        self.vector_store = self._load_faiss_data(data_dir)

    def _load_faiss_data(self, data_dir):
        vector_store = FAISS.load_local(
            data_dir, self.embeddings, allow_dangerous_deserialization=True
        )
        return vector_store

    def _load_payloads(self, query, k=10):
        # results = self.vector_store.search(
        #     query = query,
        #     search_type = "mmr",
        #     k=k
        # )
        results = self.vector_store.max_marginal_relevance_search_with_score_by_vector(
            embedding = self.embeddings.embed_query(query),
            k=2,
            lambda_mult = 0.5
        )
        # print(len(results))
        payload = ""
        for res in results:
            # print(res)
            payload += res.page_content + " "
        # for doc, score in results:
        #     print(score)
        #     print(doc.page_content)
        #     payload += doc.page_content + " "
        return payload

    def create_answer_with_context(self, query):
        print("Question: ", query, '\n')
        print("Searching.......\n")

        # 根據索引結果從 payloads 中提取相關文本
        prompt = self._load_payloads(query, k=2)
        concatenated_string = " ".join([prompt, query])

        # return
        # 獲取生成結果
        completion = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.completion_model,
                "prompt": concatenated_string,
                "stream": False
            }
        )
        return completion.json()["response"]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process documents and query using FAISS and Ollama.")
    #parser.add_argument('-c', '--collection', type=str, default='test_collection', help='Name of the collection (not used in FAISS)')
    #parser.add_argument('-m', '--model', type=str, default='gemma3:27b', help='Ollama model name')
    parser.add_argument('-q', '--question', type=str, help='Ollama model name')
    args = parser.parse_args()
    # output_dir = "output/"+sys.argv[1]+".faiss"
    if not os.environ.get("DATA_DIR"):  # export varname=value / set varname=value
        os.environ["DATA_DIR"] = input("Enter the PATH of FAISS data: ")
    if not args.question:
        question = input("Enter the QUESTION: ")
    else:
        question = args.question #"以繁體中文描述元太科技時間表"
    # os.environ["DATA_DIR"] = "./output/8069" 以繁體中文分析元太科技的時間表
    # question = "以繁體中文說明元太科技工業股份有限公司(8069)與永豐餘的關係為何?"

    processor = DocumentProcessor(data_dir=os.environ["DATA_DIR"])
    answer = processor.create_answer_with_context(question)
    print("Answer: ", answer, "\n")
    print("Searching completed")