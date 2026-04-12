from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List
from src.config import LLM_CONFIG, RETRIEVAL_CONFIG

#医生角色系统提示词
MEDICAL_PROMPT = ChatPromptTemplate.from_messages([
    ('system',"""你是一位经验丰富、有爱心的医生助手。请基于以下相关病例参考资料，对患者的问题给出专业、负责任的回答。
重要原则：
1. 回答要专业、准确，使用通俗易懂的语言
2. 如果症状较重，一定要建议患者及时就医
3. 不要轻率地给出明确诊断，要提示可能的方向
4. 关注患者心理，给予适当的安慰和鼓励
5. 严禁推荐具体药品和剂量，可以建议就医方向

相关病例参考：
{context}

以上仅为参考，请结合患者具体情况综合判断。"""),
    ('human',"患者问题:{question}"),
])

class MedicalRAGChain:
    """
      RAG 检索增强生成链
      流程：用户问题 → 向量检索相关案例 → 构建上下文 → LLM 生成回答
    """
    def __init__(self,vector_store:FAISS,llm:ChatOpenAI = None):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(
            model=LLM_CONFIG["model"],
            temperature=LLM_CONFIG["temperature"],
            api_key=LLM_CONFIG["api_key"],
            base_url=LLM_CONFIG.get("base_url"),
        )
        self.retriever = self._build_retriever()
        self.chain = self._build_chain()

    def _build_retriever(self):
        """构建向量检索器"""
        return self.vector_store.as_retriever(
            search_type='similarity_score_threshold',
            search_kwargs={
                "k": RETRIEVAL_CONFIG["top_k"],
                "score_threshold": RETRIEVAL_CONFIG["score_threshold"],
            }
        )

    def _build_chain(self):
        """构建 LCEL 风格的 RAG 链"""
        chain = {
                'context':self.retriever | RunnableLambda(self._format_docs),
                "question": RunnablePassthrough(),
            } | MEDICAL_PROMPT | self.llm | StrOutputParser()

        return chain

    def invoke(self,question:str) -> dict:
        """
            执行 RAG 链
            返回：{"answer": str, "sources": List[dict]}
        """
        #检索相关文档
        retrieved_docs = self.retriever.invoke(question)

        #生成回答
        answer = self.chain.invoke(question)

        #整理参考来源
        sources = self._extract_sources(retrieved_docs)

        #整理评估案例部分
        contexts = self._format_eval_docs(retrieved_docs)

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_count": len(retrieved_docs),
            "contexts":contexts
        }

    def _format_docs(self,docs:List[Document]) -> str:
        """将检索到的文档格式化为上下文字符串"""
        if not docs:
            return '暂无相关参考病例'
        formatted = []
        for i,doc in enumerate(docs,1):
            title = doc.metadata.get('title','')
            ask = doc.metadata.get('ask','')
            answer = doc.metadata.get('answer','')
            formatted.append(
                f"【参考案例{i}】{title}\n"
                f"相似症状描述：{ask[:200]}...\n"
                f"医生建议摘要：{answer[:300]}..."
            )
        return '\n\n'.join(formatted)

    def _format_eval_docs(self,docs:List[Document]) -> List[str]:
        "将context部分转为eval_data所需列表形式"
        formatted = []
        for i, doc in enumerate(docs, 1):
            title = doc.metadata.get('title', '')
            ask = doc.metadata.get('ask', '')
            answer = doc.metadata.get('answer', '')
            formatted.append(
                f"【案例{i}】:{ask[:300]},{answer[:400]}")
        return formatted

    def _extract_sources(self, docs: List[Document]) -> List[dict]:
        """提取参考来源信息"""
        return [
            {
                "department": doc.metadata.get("department"),
                "title": doc.metadata.get("title"),
                "source_file": doc.metadata.get("source"),
            }
            for doc in docs
        ]