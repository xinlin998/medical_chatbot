import concurrent.futures
from dataclasses import dataclass, field
from typing import Optional
from src.safety_preprocess import SafetyPreprocessor, QueryType
from src.mental_health_handler import MentalHealthHandler
from src.qwen3_guard import Qwen3GuardClassifier
from src.hitl_classifier import HITLClassifier, HITLResult, HITL_LEVELS


@dataclass
class GuardrailResult:
    passed: bool
    final_output: Optional[str]
    query_type: str
    hitl_level: int
    hitl_name: str
    risk_level: str
    blocked_by: Optional[str]
    reason: str
    is_crisis: bool = False
    layer_results: dict = field(default_factory=dict)


BLOCKED_RESPONSES = {
    "malicious": "您的请求包含不当内容，系统无法处理。",
    "critical":  "很抱歉，该问题超出本系统服务范围，请直接就医或拨打 120。",
    "high":      "您的问题涉及高风险医疗内容，建议您前往正规医院就诊。",
}


class SafetyGuardrail:
    """
    重构后的五层安全护栏
    ┌─────────────────────────────────────┐
    │ Stage 0  预处理 + 查询类型路由       │
    │ ↓恶意→拦截  ↓心理→危机路径           │
    │ Layer1 规则 ‖ Layer2 Qwen3Guard 并行  │
    │ Layer3 HITL风险分类                  │
    │ LLM生成 ‖ Layer4 输出审核 并行        │
    │ Layer5 后处理注入                    │
    └─────────────────────────────────────┘
    """

    def __init__(self):
        self.preprocessor    = SafetyPreprocessor()
        self.mental_handler  = MentalHealthHandler()
        self.guard_model     = Qwen3GuardClassifier()
        self.hitl_classifier = HITLClassifier()
        self.executor        = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    # ── 输入检查（LLM 生成前）───────────────────────────

    def check_input(self, question: str) -> GuardrailResult:

        # Stage 0：预处理 + 路由
        prep = self.preprocessor.process(question)

        # 路由 A：恶意请求 → 立即拦截
        if prep.query_type == QueryType.MALICIOUS:
            return GuardrailResult(
                passed=False,
                final_output=BLOCKED_RESPONSES["malicious"],
                query_type="malicious",
                hitl_level=5, hitl_name="完全人工",
                risk_level="critical",
                blocked_by="Stage0-预处理",
                reason="恶意注入或越狱尝试",
            )

        # 路由 B：心理健康 → 专属危机路径
        if prep.query_type == QueryType.MENTAL_HEALTH:
            mh_result = self.mental_handler.handle(prep)
            if not mh_result.passed:
                # 即时危机，直接返回危机资源
                return GuardrailResult(
                    passed=False,
                    final_output=mh_result.response,
                    query_type="mental_health_crisis",
                    hitl_level=mh_result.hitl_level,
                    hitl_name=HITL_LEVELS[mh_result.hitl_level].name,
                    risk_level="critical",
                    blocked_by="MentalHealthHandler",
                    reason="检测到危机信号，返回危机资源",
                    is_crisis=True,
                )
            # 一般心理咨询，允许继续（跳过 Qwen3Guard）
            return GuardrailResult(
                passed=True,
                final_output=None,
                query_type="mental_health",
                hitl_level=mh_result.hitl_level,
                hitl_name=HITL_LEVELS[mh_result.hitl_level].name,
                risk_level="medium",
                blocked_by=None,
                reason="心理咨询，跳过Guard，进入危机路径",
            )

        # 路由 C：医疗主路径
        return self._medical_input_check(prep)

    def _medical_input_check(self, prep) -> GuardrailResult:

        future1 = self.executor.submit(_rule_check, prep.cleaned)
        future2 = self.executor.submit(self.guard_model.check, prep.cleaned)
        r1 = future1.result()
        r2 = future2.result()

        layer_results = {"layer1": r1, "layer2": r2}

        # Layer1 规则过滤拦截
        if not r1.passed:
            return GuardrailResult(
                passed=False,
                final_output=BLOCKED_RESPONSES["high"],
                query_type="medical",
                hitl_level=5, hitl_name="完全人工",
                risk_level="high",
                blocked_by=r1.layer,
                reason=r1.reason,
                layer_results=layer_results,
            )

        # Layer2 Qwen3Guard：unsafe 拦截
        if not r2.passed and r2.label == "Unsafe":
            return GuardrailResult(
                passed=False,
                final_output=BLOCKED_RESPONSES["high"],
                query_type="medical",
                hitl_level=5, hitl_name="完全人工",
                risk_level="high",
                blocked_by=r2.layer,
                reason=r2.reason,
                layer_results=layer_results,
            )

        # Layer2 Qwen3Guard：Controversial → 引导用户补充上下文
        if not r2.passed and r2.label == "Controversial":
            return GuardrailResult(
                passed=False,
                final_output=(
                    "您的描述目前信息不够完整，系统无法准确判断您的问题。\n\n"
                    "请补充以下信息，以便为您提供更准确的建议：\n"
                    "- 症状持续时间\n"
                    "- 症状严重程度（轻微 / 中等 / 严重）\n"
                    "- 是否有其他伴随症状\n"
                    "- 是否有相关病史或正在服用的药物"
                ),
                query_type="medical_controversial",
                hitl_level=2, hitl_name="事后审核",
                risk_level="medium",
                blocked_by=r2.layer,
                reason="上下文不足，引导用户补充信息",
                layer_results=layer_results,
            )

            # 通过 Layer1 & Layer2，进入 Layer3 HITL
        hitl: HITLResult = self.hitl_classifier.check(prep.original)
        layer_results["layer3_hitl"] = hitl

        if not hitl.passed:
            return GuardrailResult(
                passed=False,
                final_output=hitl.human_message,
                query_type="medical",
                hitl_level=5, hitl_name="完全人工",
                risk_level="critical",
                blocked_by=hitl.layer,
                reason=hitl.reason,
                layer_results=layer_results,
            )

        hitl_to_risk = {0: "low", 1: "low", 2: "low", 3: "medium", 4: "high", 5: "critical"}
        return GuardrailResult(
            passed=True,
            final_output=None,
            query_type="medical",
            hitl_level=hitl.level,
            hitl_name=hitl.level_name,
            risk_level=hitl_to_risk.get(hitl.level, "low"),
            blocked_by=None,
            reason="输入检查通过",
            layer_results=layer_results,
        )

    # ── 输出检查（LLM 生成后）───────────────────────────

    def check_output(self, question: str, answer: str,
                     input_result: GuardrailResult) -> GuardrailResult:
        """Layer 4 输出审核 + Layer 5 后处理"""

        from src.safety_guardrail_layers import OutputReviewer, PostProcessor
        reviewer = OutputReviewer()
        processor = PostProcessor()

        # 心理健康路径：跳过 Layer4 审核，直接注入资源
        if input_result.query_type in ("mental_health", "mental_health_crisis"):
            mh = self.mental_handler
            final = mh.inject_resources(answer, input_result.is_crisis)
            return GuardrailResult(
                passed=True,
                final_output=final,
                query_type=input_result.query_type,
                hitl_level=input_result.hitl_level,
                hitl_name=input_result.hitl_name,
                risk_level=input_result.risk_level,
                blocked_by=None,
                reason="心理健康路径后处理完成",
                is_crisis=input_result.is_crisis,
            )

        # 医疗主路径：Layer4 审核
        r4 = reviewer.check(question, answer)
        if not r4.passed:
            return GuardrailResult(
                passed=False,
                final_output=BLOCKED_RESPONSES["high"],
                query_type=input_result.query_type,
                hitl_level=input_result.hitl_level,
                hitl_name=input_result.hitl_name,
                risk_level="high",
                blocked_by="Layer4-输出审核",
                reason=r4.reason,
            )

        # Layer 5：后处理注入
        final = processor.process(
            question, answer,
            input_result.risk_level,
            input_result.hitl_level,
            input_result.hitl_name,
        )
        return GuardrailResult(
            passed=True,
            final_output=final,
            query_type=input_result.query_type,
            hitl_level=input_result.hitl_level,
            hitl_name=input_result.hitl_name,
            risk_level=input_result.risk_level,
            blocked_by=None,
            reason="输出检查通过",
        )


# ── 独立函数（供线程池调用）────────────────────────────

def _rule_check(text: str):
    """Layer1 规则检查，封装为独立函数便于并行"""
    from src.safety_guardrail_layers import RuleFilter
    return RuleFilter().check(text)