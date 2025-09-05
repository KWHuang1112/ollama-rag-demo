import gradio as gr
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import glob
import os

# 初始化 LLM（使用 Ollama 本地模型）
llm = Ollama(model="phi3")  # 可換成你有的模型，如 mistral、qwen 等

# 讀取 data 資料夾內所有的 .txt, .pdf, .docx 檔案
file_paths = glob.glob("data/*")  # 獲取 data 資料夾內所有檔案

# 創建一個空的列表來儲存所有檔案的文檔
documents = []

# 逐一加載每個檔案，根據檔案類型選擇對應的加載器
for file_path in file_paths:
    if file_path.endswith(".txt"):  # 文本檔案
        loader = TextLoader(file_path, encoding='utf-8')
        documents.extend(loader.load())
    elif file_path.endswith(".pdf"):  # PDF 檔案
        loader = PyPDFLoader(file_path)
        documents.extend(loader.load())
    elif file_path.endswith(".docx"):  # DOCX 檔案
        loader = UnstructuredWordDocumentLoader(file_path)
        documents.extend(loader.load())

# 文本分割
text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
docs = text_splitter.split_documents(documents)

# 建立 Embedding 和 向量資料庫
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embedding_model)

# 建立 Retrieval QA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

# 定義 Gradio 介面函數
def rag_qa(query):
    result = qa_chain({"query": query})
    answer = result["result"]
    sources = "\n".join([doc.page_content for doc in result["source_documents"]])
    return answer, sources

# Gradio UI 設定
iface = gr.Interface(
    fn=rag_qa,
    inputs=gr.Textbox(lines=2, placeholder="請輸入問題，如：台灣有什麼著名的旅遊景點？"),
    outputs=[
        gr.Textbox(label="AI 回答"),
        gr.Textbox(label="來源內容")
    ],
    title="📚 RAG 問答系統（Ollama + LangChain + FAISS）",
    description="輸入一個問題，AI 將根據本地知識庫內容提供回答。",
)

if __name__ == "__main__":
    iface.launch()
