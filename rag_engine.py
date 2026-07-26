"""
RAG 核心引擎：负责文档处理、向量化和检索
严格遵循任务书规范，所有配置项来自 config.py
"""

import os

# ========== 必须在任何库导入前设置环境变量 ==========
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = os.path.join(os.path.dirname(__file__), 'hf_cache')
os.makedirs(os.environ['HF_HOME'], exist_ok=True)
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '600'
os.environ['HF_HUB_ETAG_TIMEOUT'] = '600'

from typing import List, Tuple

# 导入 langchain 相关模块
# 修复弃用警告：优先使用新版 langchain-huggingface
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# 从 config.py 导入所有配置项，避免硬编码
from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    PERSIST_DIR,
    EMBEDDING_MODEL,
    SIMILARITY_THRESHOLD
)


class RAGPipeline:
    """
    RAG 管道类：封装整个检索增强生成流程
    包含：PDF 加载、文本切块、向量化、向量存储、相似性检索
    """
    
    def __init__(self, persist_dir: str = PERSIST_DIR):
        """
        初始化 RAG 管道
        
        Args:
            persist_dir: 向量数据库持久化目录，默认使用 config.py 中的配置
        """
        # 初始化 Embedding 模型
        # 使用 config.py 中配置的 BAAI/bge-large-zh 模型
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'}  # 使用 CPU 运行
        )
        
        # 设置向量数据库存储目录
        self.persist_dir = persist_dir
        
        # 向量数据库实例，初始为 None，需要通过 build 或 load 初始化
        self.vectorstore = None
        
        # 记录已处理的文档名称，用于精准引用
        self.document_name = None
    
    def load_and_split_pdf(self, pdf_path: str) -> List[Document]:
        """
        加载 PDF 文件并切分为文本块，为每个块添加完整的元数据
        
        Args:
            pdf_path: PDF 文件的路径
            
        Returns:
            List[Document]: 切分后的文本块列表
        """
        # 使用 PyPDFLoader 加载 PDF 文件
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        
        # 提取文档名称（从文件路径中获取）
        self.document_name = os.path.basename(pdf_path)
        
        # 创建文本切分器
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""]
        )
        
        # 执行切分
        chunks = text_splitter.split_documents(pages)
        
        # 为每个文本块添加标准化的元数据
        for chunk in chunks:
            original_page = chunk.metadata.get('page', 0)
            chunk.metadata.update({
                'source': self.document_name,
                'page': int(original_page) + 1
            })
        
        print(f"PDF 加载完成：共 {len(pages)} 页，切分为 {len(chunks)} 个文本块")
        print(f"来源文档：{self.document_name}")
        
        return chunks
    
    def build_vectorstore(self, chunks: List[Document]) -> Tuple[Chroma, int]:
        """
        根据文本块构建向量数据库
        
        Args:
            chunks: 切分后的文本块列表
            
        Returns:
            Tuple[Chroma, int]: (构建完成的向量数据库实例, 文本块数量)
        """
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_dir
        )
        
        # 持久化到磁盘
        self.vectorstore.persist()
        
        chunk_count = len(chunks)
        print(f"向量数据库构建完成，已保存至 {self.persist_dir}")
        print(f"共处理 {chunk_count} 个文本块")
        
        return self.vectorstore, chunk_count
    
    def load_existing_vectorstore(self) -> Chroma:
        """
        加载已存在的向量数据库（如果存在）
        
        Returns:
            Chroma: 已加载的向量数据库实例；如果不存在返回 None
        """
        if os.path.exists(self.persist_dir) and os.listdir(self.persist_dir):
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings
            )
            print("已加载现有向量数据库")
            return self.vectorstore
        
        return None
    
    def retrieve(self, query: str, k: int = TOP_K) -> List[Tuple[Document, float]]:
        """
        根据用户查询进行向量相似性检索（含防幻觉机制）
        
        Args:
            query: 用户输入的查询文本
            k: 返回的最相似文本块数量
            
        Returns:
            List[Tuple[Document, float]]: 检索结果列表，空列表表示触发拒绝回答
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化，请先调用 initialize_from_pdf() 构建或加载")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        # ========== 防幻觉机制核心逻辑 ==========
        filtered_results = [
            (doc, distance) for doc, distance in results 
            if distance <= SIMILARITY_THRESHOLD
        ]
        
        print(f"原始检索结果: {len(results)} 条, 过滤后: {len(filtered_results)} 条")
        
        return filtered_results
    
    def initialize_from_pdf(self, pdf_path: str) -> Tuple[bool, int]:
        """
        从 PDF 文件初始化 RAG 管道（加载或构建向量数据库）
        
        Args:
            pdf_path: PDF 文件的路径
            
        Returns:
            Tuple[bool, int]: (初始化是否成功, 处理的文本块数量)
        """
        # 先尝试加载已存在的向量数据库
        existing = self.load_existing_vectorstore()
        if existing:
            return True, 0
        
        # 检查 PDF 文件是否存在
        if not os.path.exists(pdf_path):
            print(f"错误：PDF 文件不存在 - {pdf_path}")
            return False, 0
        
        # PDF 文件存在，执行加载、切分、构建流程
        chunks = self.load_and_split_pdf(pdf_path)
        _, chunk_count = self.build_vectorstore(chunks)
        
        return True, chunk_count
    
    def get_document_name(self) -> str:
        """
        获取当前处理的文档名称
        
        Returns:
            str: 文档名称，如果未初始化返回 "未知文档"
        """
        return self.document_name or "未知文档"


def format_context(results: List[Tuple[Document, float]]) -> str:
    """
    将检索结果格式化为适合 LLM 输入的上下文文本，包含完整的元数据信息
    
    Args:
        results: 检索结果列表
        
    Returns:
        str: 格式化后的上下文文本
    """
    context_parts = []
    
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get('source', '未知来源')
        page = doc.metadata.get('page', '?')
        
        context_parts.append(
            f"【片段{i}】来源：{source}，页码：第{page}页\n{doc.page_content}\n"
        )
    
    return "\n".join(context_parts)