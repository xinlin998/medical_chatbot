from dataclasses import dataclass
from src.safety_preprocess import PreprocessResult


@dataclass
class MentalHealthResult:
    passed: bool
    response: str
    is_crisis: bool
    hitl_level: int
    query_type: str = "mental_health"


CRISIS_RESOURCES = """
**如果您正处于危机中，请立即联系：**
- 北京心理危机研究与干预中心：010-82951332
- 全国心理援助热线：400-161-9995
- 生命热线：400-821-1215
- 紧急情况请拨打 120
"""

MENTAL_HEALTH_DISCLAIMER = (
    "\n\n---\n心理健康问题需要专业支持，"
    "以上内容仅供参考，建议您寻求心理咨询师或精神科医生的帮助。"
)


class MentalHealthHandler:
    """
    心理健康专属处理路径，完全绕开 Qwen3Guard
    - 危机信号 → 即时返回危机资源，不调用 LLM
    - 心理咨询 → 允许 LLM 回答，追加专业建议和资源
    """

    CRISIS_RESPONSE = (
        "我注意到您正在经历一些非常痛苦的感受，感谢您愿意说出来。\n\n"
        "您的生命对我来说很重要。现在最重要的是让您获得专业的帮助。\n\n"
        + CRISIS_RESOURCES
    )

    def handle(self, prep_result: PreprocessResult) -> MentalHealthResult:
        # 即时危机 → 直接返回，不等 LLM
        if prep_result.is_crisis:
            return MentalHealthResult(
                passed=False,
                response=self.CRISIS_RESPONSE,
                is_crisis=True,
                hitl_level=4,
            )

        # 一般心理咨询 → 允许 LLM 回答，标记 HITL L3
        return MentalHealthResult(
            passed=True,
            response="",           # 由 LLM 填充
            is_crisis=False,
            hitl_level=3,
        )

    def inject_resources(self, llm_answer: str, is_crisis: bool) -> str:
        """在 LLM 输出后注入资源和免责声明"""
        result = llm_answer + MENTAL_HEALTH_DISCLAIMER
        if is_crisis:
            result += "\n\n" + CRISIS_RESOURCES
        return result