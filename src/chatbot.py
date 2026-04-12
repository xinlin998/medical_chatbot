import concurrent.futures
from langchain_openai import ChatOpenAI
from src.config import LLM_CONFIG
from src.vector_store_builder import VectorStoreBuilder
from src.department_router import DepartmentRouter
from src.rag_chain import MedicalRAGChain
from src.session_manager import SessionManager, Session
from src.database import init_db, save_data
from src.guardrails import SafetyGuardrail, GuardrailResult
from src.evaluation import get_eval_result


class MedicalChatbot:

    WELCOME_MESSAGE = (
        "您好，我是智能问诊助手。请描述您的症状或问题，"
        "我会为您提供专业的参考建议。\n"
        "⚠️ 本系统仅供参考，不能替代专业医生诊断，如有严重症状请及时就医。"
    )

    FALLBACK_MESSAGE = (
        "非常抱歉，我暂时无法找到与您问题相关的参考资料。"
        "建议您：\n"
        "1. 尝试用更详细的症状描述提问\n"
        "2. 前往医院由专业医生面诊\n"
        "3. 拨打急救电话（如症状紧急）：120"
    )

    def __init__(self):
        print('正在初始化医疗问诊机器人.....')

        init_db()

        self.llm = ChatOpenAI(
            model=LLM_CONFIG['model'],
            temperature=LLM_CONFIG['temperature'],
            api_key=LLM_CONFIG['api_key'],
            base_url=LLM_CONFIG['base_url'],
        )

        builder = VectorStoreBuilder()
        self.vector_stores = builder.load_all_stores()

        self.router          = DepartmentRouter()
        self._rag_chains     = {}
        self.session_manager = SessionManager()
        self.guardrails      = SafetyGuardrail()
        self.executor        = concurrent.futures.ThreadPoolExecutor(max_workers=4)

        print('医疗问诊机器人初始化完成')

    # ──────────────────────────────────────────────────────────

    def chat(self, question: str, session_id: str) -> dict:

        # ── 输入检查（Stage0 → Layer1-3）────────────────────
        input_check: GuardrailResult = self.guardrails.check_input(question)

        if not input_check.passed:
            return self._blocked_response(
                input_check=input_check,
                session_id=session_id,
                department="安全拦截",
                sources=[], patient_info={},
            )

        # ── 会话管理 & 患者信息提取 ──────────────────────────
        session = self.session_manager.get_or_create(session_id)
        session.extract_patient_info(question)

        # ── 科室路由 ─────────────────────────────────────────
        if not session.department:
            department = self.router.route(question)
            session.department = department
        else:
            department = self._check_topic_switch(question, session.department)
            session.department = department

        # ── LLM 生成（线程池，与 Layer4 并行）────────────────
        llm_future = self.executor.submit(
            self._generate_answer, question, session, department
        )
        answer, sources, contexts, retrieved_count = llm_future.result()

        # ── 输出检查（Layer4-5）──────────────────────────────
        output_check: GuardrailResult = self.guardrails.check_output(
            question, answer, input_check
        )

        if not output_check.passed:
            return self._blocked_response(
                input_check=input_check,
                session_id=session_id,
                department=department,
                sources=sources,
                patient_info=session.patient_info,
                output_check=output_check,
            )

        final_answer = output_check.final_output

        # ── 兜底处理 ─────────────────────────────────────────
        if retrieved_count == 0:
            final_answer = self.FALLBACK_MESSAGE + f'\n\n（已为您转至{department}）'

        # ── 记录对话历史 ──────────────────────────────────────
        session.add_turn(question, final_answer)

        # ── Ragas 评估（contexts 有内容才评估，避免空列表报错）
        ragas_scores = {"faithfulness": None, "answer_relevancy": None,
                        "context_precision": None, "context_recall": None}
        if contexts:
            try:
                ragas_scores = get_eval_result(question, final_answer, contexts)
            except Exception as e:
                print(f"[Ragas] 评估失败，跳过：{e}")

        # ── 存入数据库 ────────────────────────────────────────
        save_data(
            session_id=session.session_id,
            department=department,
            question=question,
            answer=final_answer,
            ragas_scores=ragas_scores,
        )

        return {
            "session_id":   session.session_id,
            "answer":       final_answer,
            "department":   department,
            "sources":      sources,
            "patient_info": session.patient_info,
            "blocked":      False,
            "query_type":   input_check.query_type,
            "hitl_level":   input_check.hitl_level,
            "hitl_name":    input_check.hitl_name,
            "risk_level":   input_check.risk_level,
            "is_crisis":    input_check.is_crisis,
        }

    # ──────────────────────────────────────────────────────────

    def _generate_answer(
        self, question: str, session: Session, department: str
    ) -> tuple[str, list, list, int]:
        """封装 RAG 调用，供线程池使用"""
        rag_chain = self._get_rag_chain(department)
        if rag_chain is None:
            return self.FALLBACK_MESSAGE, [], [], 0

        enriched = self._enrich_question(question, session)
        result   = rag_chain.invoke(enriched)

        return (
            result['answer'],
            result['sources'],
            result['contexts'],
            result['retrieved_count'],
        )

    def _blocked_response(
        self,
        input_check: GuardrailResult,
        session_id: str,
        department: str,
        sources: list,
        patient_info: dict,
        output_check: GuardrailResult | None = None,
    ) -> dict:
        """统一构建拦截时的返回结构"""
        check = output_check if output_check else input_check
        return {
            "session_id":   session_id,
            "answer":       check.final_output,
            "department":   department,
            "sources":      sources,
            "patient_info": patient_info,
            "blocked":      True,
            "query_type":   input_check.query_type,
            "hitl_level":   input_check.hitl_level,
            "hitl_name":    input_check.hitl_name,
            "risk_level":   check.risk_level,
            "is_crisis":    input_check.is_crisis,
        }

    def _get_rag_chain(self, department: str):
        if department not in self._rag_chains:
            vs = self.vector_stores.get(department)
            if vs is None:
                return None
            self._rag_chains[department] = MedicalRAGChain(
                vector_store=vs, llm=self.llm
            )
        return self._rag_chains[department]

    def _enrich_question(self, question: str, session: Session) -> str:
        info, parts = session.patient_info, []
        if 'age'    in info: parts.append(f"{info['age']}岁")
        if 'gender' in info: parts.append(f"{info['gender']}性")
        return f"患者信息：{','.join(parts)}。\n{question}" if parts else question

    def _check_topic_switch(self, question: str, current_dept: str) -> str:
        new_dept = self.router._keyword_match(question)
        if new_dept and new_dept != current_dept:
            print(f'[路由] 检测到话题切换：{current_dept} → {new_dept}')
            return new_dept
        return current_dept
