from langchain_openai import ChatOpenAI
from src.config import LLM_CONFIG, DEPARTMENTS
from src.vector_store_builder import VectorStoreBuilder
from src.department_router import DepartmentRouter
from src.rag_chain import MedicalRAGChain
from src.session_manager import SessionManager, Session

class MedicalChatbot:
    """
    医疗问诊机器人主类
    整合：科室路由 → 向量检索 → RAG 生成 → 会话管理
    """
    # 欢迎语
    WELCOME_MESSAGE = (
        "您好，我是智能问诊助手。请描述您的症状或问题，"
        "我会为您提供专业的参考建议。\n"
        "⚠️ 本系统仅供参考，不能替代专业医生诊断，如有严重症状请及时就医。"
    )

    # 无法回答的兜底回复
    FALLBACK_MESSAGE = (
        "非常抱歉，我暂时无法找到与您问题相关的参考资料。"
        "建议您：\n"
        "1. 尝试用更详细的症状描述提问\n"
        "2. 前往医院由专业医生面诊\n"
        "3. 拨打急救电话（如症状紧急）：120"
    )

    def __init__(self):
        print('正在初始化医疗问诊机器人.....')

        #初始化LLM
        self.llm = ChatOpenAI(
            model=LLM_CONFIG['model'],
            temperature=LLM_CONFIG['temperature'],
            api_key=LLM_CONFIG['api_key'],
            base_url=LLM_CONFIG['base_url'],
        )

        #加载向量库
        builder = VectorStoreBuilder()
        self.vector_stores = builder.load_all_stores()

        #初始化科室路与器
        self.router = DepartmentRouter()

        #缓存每个科室的RAG Chain
        self._rag_chains = {}

        #会话管理
        self.session_manager = SessionManager()

        print('医疗问诊机器人初始化完成')

    def chat(self,question,session_id):
        """
        核心对话方法

        Args:
            question: 患者的问题
            session_id: 会话 ID（用于多轮对话），None 则自动创建

            Returns:
                {
                    "session_id": str,
                    "answer": str,
                    "department": str,        # 路由到的科室
                    "sources": List[dict],    # 参考来源
                    "patient_info": dict,     # 提取到的患者信息
                }
        """
        #获取或创建会话
        session = self.session_manager.get_or_create(session_id)

        #提取患者信息
        session.extract_patient_info(question)

        #科室路由
        if not session.department:
            department = self.router.route(question)
            session.department = department
        else:
            #检测是否切换话题
            new_dept = self._check_topic_switch(question,session)
            department = new_dept

        #获取对应科室的RAG Chain
        rag_chain = self._get_rag_chain(department)

        if rag_chain is None:
            answer = self.FALLBACK_MESSAGE
            sources = []
            retrieved_count = 0
        else:
            #构建含患者信息的增强问题
            enriched_question = self._enrich_question(question,session)

            #执行RAG
            result = rag_chain.invoke(enriched_question)
            answer = result['answer']
            sources = result['sources']
            retrieved_count = result['retrieved_count']

            #兜底处理
            if retrieved_count == 0:
                answer = self.FALLBACK_MESSAGE + f'\n\n（已为您转至{department}）'

        #记录对话历史
        session.add_turn(question, answer)

        return {
            "session_id": session.session_id,
            "answer": answer,
            "department": department,
            "sources": sources,
            "patient_info": session.patient_info,
        }

    def _get_rag_chain(self, department: str) :
        """加载并缓存 RAG Chain"""
        if department not in self._rag_chains:
            vs = self.vector_stores.get(department)
            if vs is None:
                return None
            self._rag_chains[department] = MedicalRAGChain(
                vector_store=vs,
                llm=self.llm
            )
        return self._rag_chains[department]

    def _enrich_question(self, question: str, session: Session) -> str:
        """将患者信息附加到问题中，提升检索准确性"""
        info = session.patient_info
        prefix_parts = []

        if 'age' in info:
            prefix_parts.append(f'{info['age']}岁')
        if 'gender' in info:
            prefix_parts.append(f'{info['gender']}性')

        if prefix_parts:
            return f'患者信息：{','.join(prefix_parts)}。\n{question}'
        return question

    def _check_topic_switch(self,question,current_dept):
        """检测用户是否切换了话题（简单关键词检测）"""
        new_dept = self.router._keyword_match(question)
        if new_dept and new_dept != current_dept:
            print(f'[路由]检测到话题切换：{current_dept}->{new_dept}')
            return new_dept
        return current_dept

