from langchain_openai import ChatOpenAI
# 新写法 ✅
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Optional
from src.config import DEPARTMENTS, LLM_CONFIG


class DepartmentRouter:
    """
       科室路由器：根据用户输入，判断应该由哪个科室来回答
       使用两种策略：
         1. 关键词快速匹配（低延迟）
         2. LLM 语义理解分类（高准确率，兜底策略）
    """

    ROUTE_PROMPT = PromptTemplate.from_template(
        """你是一位医院导诊台的分诊助手。根据患者描述的症状或问题，判断应挂哪个科室。
        可选科室：{departments}
        患者描述：{question}
        规则：
        1. 只输出科室名称，不要任何解释
        2. 从可选科室中选择最合适的一个
        3. 如果无法判断，输出'未检索到相关科室'作为默认科室
        """)

    def __init__(self):
        self.llm = ChatOpenAI(
            model=LLM_CONFIG["model"],
            temperature=0,  # 路由任务用 0 温度，确保稳定
            api_key=LLM_CONFIG["api_key"],
            base_url=LLM_CONFIG["base_url"],
        )
        self.dept_names = list(DEPARTMENTS.keys())
        self._route_chain = self.ROUTE_PROMPT | self.llm | StrOutputParser()

    def route(self,question:str) -> str:
        """
        主路由方法：先尝试关键词匹配，失败则使用 LLM 判断
        返回科室名称字符串
        """
        #策略1：关键词快速匹配
        dept = self._keyword_match(question)
        if dept:
            print(f'[路由]关键词匹配 -> {dept}')
            return dept

        #策略2：llm语义分类
        dept = self._llm_classify(question)
        print(f'[路由]LLM分类 -> {dept}')
        return dept

    def _keyword_match(self,question:str) -> Optional[str]:
        """基于预设关键词的快速路由"""
        scores = {}
        for dept,config in DEPARTMENTS.items():
            score = sum(1 for kw in config['keywords'] if kw in question)
            if score > 0:
                scores[dept] = score

        if not scores:
            return None

        return max(scores,key=scores.get)

    def _llm_classify(self,question:str) -> str:
        """使用 LLM 进行语义级别的科室分类"""
        result = self._route_chain.invoke({'departments':','.join(self.dept_names),'question':question})
        result = result.strip()

        if result in self.dept_names:
            return result

        for dept in self.dept_names:
            if dept in result:
                return dept

        return '未检索到相关科室'
