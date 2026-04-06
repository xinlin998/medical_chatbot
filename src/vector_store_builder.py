from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import VECTOR_STORE_DIR, EMBEDDING_CONFIG, DEPARTMENTS, DEPT_NAME_MAP
from src.data_processor import MedicalDataProcessor
import os
from pathlib import Path

class VectorStoreBuilder:
    """
    负责构建和加载各科室的向量数据库
    支持按科室独立存储 + 全量存储两种模式
    """
    def __init__(self):
        self.embeddings = self._init_embeddings()
        self.processor = MedicalDataProcessor()
        VECTOR_STORE_DIR.mkdir(parents=True,exist_ok=True)

    def _init_embeddings(self):
        """初始化向量化模型（优先本地，可选 OpenAI）"""
        model_name = EMBEDDING_CONFIG['model_name']  # 可替换为其他BGE系列模型
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cuda'},  # 关键：将模型加载到GPU
            encode_kwargs={'normalize_embeddings': True,'batch_size': 64}
        )
        return embeddings

    def build_department_store(self,department:str) -> FAISS:
        """构建单个科室的向量库并持久化"""
        docs = self.processor.load_department(department)
        store_path = VECTOR_STORE_DIR / DEPT_NAME_MAP[department]
        os.mkdir(store_path)

        vector_store = FAISS.from_documents(docs,self.embeddings)

        Path(store_path).mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(store_path))

        print(f'[{department}]向量库已保存至{store_path}')
        return vector_store

    def build_all_stores(self):
        """构建所有科室的向量库"""
        for dept in DEPARTMENTS:
            self.build_department_store(dept)

        self.build_all_in_one_store()

    def build_all_in_one_store(self) -> FAISS:
        """构建全量向量库（所有科室合并）"""
        all_docs = self.processor.load_all_as_flat()
        store_path = VECTOR_STORE_DIR / 'all_departments'
        os.mkdir(store_path)
        vector_store = FAISS.from_documents(all_docs,self.embeddings)

        Path(store_path).mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(store_path))
        print(f'全量向量库已保存，共{len(all_docs)}条记录')
        return vector_store

    def load_department_store(self,department:str) -> FAISS:
        """加载已构建的科室向量库"""
        store_path = VECTOR_STORE_DIR / DEPT_NAME_MAP[department]
        if not store_path.exists():
            raise FileNotFoundError(
                f'向量库不存在:{store_path},请先运行build_department_store()'
            )
        return FAISS.load_local(
            str(store_path),
            self.embeddings,
            allow_dangerous_deserialization=True
        )

    def load_all_stores(self) -> dict[str,FAISS]:
        """加载所有科室向量库，返回字典"""
        stores = {}
        for dept in DEPARTMENTS:
            try:
                stores[dept] = self.load_department_store(dept)
                print(f'[{dept}]向量库加载成功')
            except FileNotFoundError as e:
                print(f'警告：{e}')
        return stores


