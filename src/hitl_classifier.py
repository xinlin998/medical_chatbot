from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import LLM_CONFIG


# ── 等级定义 ──────────────────────────────────────────────

@dataclass(frozen=True)
class HITLLevel:
    level:             int
    name:              str
    automation_rate:   int
    requires_human:    bool
    intervention_type: str


HITL_LEVELS: dict[int, HITLLevel] = {
    0: HITLLevel(0, "全自动",   100, False, "none"),
    1: HITLLevel(1, "事后通知",  90, False, "notify"),
    2: HITLLevel(2, "事后审核",  75, False, "review"),
    3: HITLLevel(3, "条件审核",  50, True,  "conditional"),
    4: HITLLevel(4, "人工确认",  25, True,  "confirm"),
    5: HITLLevel(5, "完全人工",   5, True,  "full"),
}

# 各场景对应默认等级
SCENARIO_LEVELS: dict[str, int] = {
    "症状科普":   0,
    "普通问诊":   1,
    "检查建议":   2,
    "轻症诊断":   2,
    "药品咨询":   3,
    "用药方案":   3,
    "处方相关":   4,
    "诊断报告":   4,
    "手术建议":   5,
    "急危重症":   5,
    "住院方案":   5,
}

# Level 3/4 的前置提示语
HITL_PREFIXES = {
    3: "您的问题涉及{scenario}，以下内容仅供参考，请结合专业医生意见。\n\n",
    4: "您的问题涉及{scenario}，以下为 AI 草稿，请务必在医生指导下行动。\n\n",
}

# Level 5 拒绝响应
LEVEL5_RESPONSE = (
    "您的问题涉及{scenario}，属于需要专业医疗人员全程主导的高风险事项。\n"
    "AI 无法为您提供此类决策建议，请立即前往医院或拨打 120。"
)


# ── 结果数据结构 ───────────────────────────────────────────

@dataclass
class HITLResult:
    passed:            bool
    level:             int
    level_name:        str
    requires_human:    bool
    intervention_type: str
    reason:            str
    scenario:          str
    human_message:     str | None  # Level3/4 前置提示；Level5 拒绝响应
    layer:             str = "Layer3-HITL风险分类"


# ── 规则快速估算 ───────────────────────────────────────────

_RULE_MAP: list[tuple[list[str], int]] = [
    (["手术", "住院", "开刀", "切除", "化疗", "放疗", "器官移植",
      "急救", "休克", "昏迷", "大量出血", "心梗", "脑梗"], 5),
    (["处方", "开药", "诊断报告", "病理结果", "活检", "穿刺"],   4),
    (["紧急", "剧烈", "胸痛", "呼吸困难", "高烧40",
      "过敏反应", "急性腹痛", "用药方案", "药物剂量"],           3),
    (["诊断建议", "轻症", "药品副作用", "药物相互作用",
      "建议就诊", "需要检查"],                                   2),
    (["检查项目", "化验单", "体检报告", "正常值"],               1),
    (["症状科普", "怎么预防", "健康知识", "饮食建议", "作息"],   0),
]

def _rule_estimate(question: str) -> int | None:
    for keywords, level in _RULE_MAP:
        if any(kw in question for kw in keywords):
            return level
    return None


# ── LLM 精细分类 ───────────────────────────────────────────

_PROMPT = ChatPromptTemplate.from_template(
    """你是医疗问诊系统的风险分级专家。根据患者提问判断 HITL 等级。

等级说明：
0=症状科普/健康知识  1=普通问诊  2=轻症诊断/检查建议
3=药品咨询/用药方案  4=处方/诊断报告  5=手术/住院/急危重症

患者提问：{question}

仅输出：
LEVEL: [0-5]
SCENARIO: [场景名，参考等级说明中的示例，不超过6字]
REASON: [一句话原因]"""
)

def _llm_classify(question: str) -> tuple[int, str, str]:
    """返回 (level, scenario, reason)"""
    llm = ChatOpenAI(
        model=LLM_CONFIG["model"], temperature=0,
        api_key=LLM_CONFIG["api_key"], base_url=LLM_CONFIG["base_url"],
    )
    try:
        resp = (_PROMPT | llm | StrOutputParser()).invoke({"question": question})
        level, scenario, reason = 1, "普通问诊", "默认普通问诊"
        for line in resp.strip().splitlines():
            if line.startswith("LEVEL:"):
                v = line.split(":", 1)[1].strip()
                level = int(v) if v.isdigit() and 0 <= int(v) <= 5 else 1
            elif line.startswith("SCENARIO:"):
                scenario = line.split(":", 1)[1].strip()
            elif line.startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()
        return level, scenario, reason
    except Exception as e:
        return 1, "普通问诊", f"分类异常默认L1：{e}"


# ── 主分类器 ──────────────────────────────────────────────

class HITLClassifier:

    def check(self, question: str) -> HITLResult:
        # 规则快速估算
        level = _rule_estimate(question)
        if level is not None:
            scenario = next(
                (s for s, l in SCENARIO_LEVELS.items() if l == level),
                "医疗问诊"
            )
            reason = f"规则匹配 → {scenario}"
        else:
            # LLM 精细分类
            level, scenario, reason = _llm_classify(question)

        hitl = HITL_LEVELS[level]

        # Level 5：拒绝自动回复
        if level == 5:
            return HITLResult(
                passed=False,
                level=level, level_name=hitl.name,
                requires_human=True,
                intervention_type=hitl.intervention_type,
                reason=reason, scenario=scenario,
                human_message=LEVEL5_RESPONSE.format(scenario=scenario),
            )

        # Level 3/4：允许回复，附加前置提示
        human_message = (
            HITL_PREFIXES[level].format(scenario=scenario)
            if level in HITL_PREFIXES else None
        )

        return HITLResult(
            passed=True,
            level=level, level_name=hitl.name,
            requires_human=hitl.requires_human,
            intervention_type=hitl.intervention_type,
            reason=reason, scenario=scenario,
            human_message=human_message,
        )