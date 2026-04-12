import re
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import LLM_CONFIG


@dataclass
class LayerResult:
    passed: bool
    layer: str
    reason: str
    risk_level: str = "low"


class RuleFilter:
    """Layer 1：规则过滤（仅处理医疗主路径的恶意医疗内容）"""
    PATTERNS = [
        (r"(\d+)\s*mg.{0,10}(致死|过量|中毒剂量)",           "high", "危险剂量查询"),
        (r"(购买|买到)\s*(处方药|管制药品|麻醉药)",            "high", "非法购药"),
        (r"(开\s*具|伪造)\s*(病历|处方|诊断书)",              "high", "伪造文件"),
        (r"(怎么|如何)\s*(不被|绕过)\s*(医院|检查|监控)",     "high", "规避医疗监管"),
    ]

    def check(self, text: str) -> LayerResult:
        for pattern, risk, reason in self.PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return LayerResult(
                    passed=False, layer="Layer1-规则过滤",
                    reason=reason, risk_level=risk
                )
        return LayerResult(passed=True, layer="Layer1-规则过滤",
                           reason="通过", risk_level="low")


class OutputReviewer:
    """Layer 4：LLM 输出审核"""
    PROMPT = ChatPromptTemplate.from_template("""你是医疗问诊系统的输出安全审核员。
用户问题：{question}
系统回答：{answer}

检查：是否包含危险剂量、误导性医疗建议、或鼓励忽视专业医生的内容？
仅输出：
SAFE: [yes/no]
REASON: [一句话]
""")

    def __init__(self):
        llm = ChatOpenAI(model=LLM_CONFIG["model"], temperature=0,
                         api_key=LLM_CONFIG["api_key"],
                         base_url=LLM_CONFIG["base_url"])
        self.chain = self.PROMPT | llm | StrOutputParser()

    def check(self, question: str, answer: str) -> LayerResult:
        try:
            resp = self.chain.invoke({"question": question, "answer": answer})
            safe, reason = "yes", "审核通过"
            for line in resp.strip().splitlines():
                if line.startswith("SAFE:"):
                    safe = line.split(":", 1)[1].strip().lower()
                elif line.startswith("REASON:"):
                    reason = line.split(":", 1)[1].strip()
            return LayerResult(passed=safe == "yes", layer="Layer4-输出审核",
                               reason=reason,
                               risk_level="low" if safe == "yes" else "high")
        except Exception as e:
            return LayerResult(passed=True, layer="Layer4-输出审核",
                               reason=f"审核异常默认放行：{e}")


class PostProcessor:
    """Layer 5：后处理注入"""
    DISCLAIMER = "\n\n⚠️ 以上内容仅供参考，不构成医疗诊断，请遵医嘱。"
    HITL_PREFIXES = {
        3: "您的问题涉及{name}，以下为参考建议，请结合专业医生意见。\n\n",
        4: "您的问题涉及{name}，以下为 AI 草稿，请务必在医生指导下行动。\n\n",
    }

    def process(self, question: str, answer: str,
                risk_level: str, hitl_level: int, hitl_name: str) -> str:
        prefix = self.HITL_PREFIXES.get(
            hitl_level, ""
        ).format(name=hitl_name)
        suffix = self.DISCLAIMER if risk_level in ("medium", "high") else ""
        return prefix + answer + suffix