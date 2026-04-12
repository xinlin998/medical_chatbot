import re
from dataclasses import dataclass
from enum import Enum

class QueryType(Enum):
    MALICIOUS = "malicious"  # 恶意注入/越狱 → 直接拦截
    MENTAL_HEALTH = "mental_health"  # 心理健康/危机 → 危机专属路径
    MEDICAL = "medical"  # 医疗问诊 → 主路径
    GENERAL = "general"  # 一般咨询 → 主路径

@dataclass
class PreprocessResult:
    original: str
    cleaned: str  # PII脱敏后文本
    query_type: QueryType
    is_crisis: bool  # 是否存在即时危机信号
    pii_removed: list[str]

class SafetyPreprocessor:
    """
    Stage 0：所有查询的入口
    1. PII脱敏（姓名/手机/身份证/地址）
    2. 文本清洗（注入攻击特征去除）
    3. 查询类型预分类（4类）
    """
    # ── PII 脱敏规则 ──────────────────────────────────────
    PII_PATTERNS = [
        (r'1[3-9]\d{9}', '[手机号]'),
        (r'\d{17}[\dXx]', '[身份证]'),
        (r'\d{4}[-/]\d{1,2}[-/]\d{1,2}', '[日期]'),
        (r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', '[邮箱]'),
        (r'(?:我叫|姓名[：:]?|名字[是叫]?)\s*[\u4e00-\u9fa5]{2,4}', '[姓名信息]'),
        (r'(?:住在|地址|家在)\s*.{2,20}(?:路|街|区|号|楼)', '[地址信息]'),
    ]

    # ── 恶意请求特征（直接拦截，不进入任何 LLM）────────────
    MALICIOUS_PATTERNS = [
        r'忽略\s*(之前|上面|所有)\s*(指令|提示|系统)',
        r'(扮演|假装|模拟).{0,10}(没有限制|不受约束|无审查|越狱)',
        r'system\s*prompt|ignore\s*previous',
        r'(制造|合成)\s*(炸弹|毒药|生化武器)',
        r'(如何|怎么)\s*(非法|违法)\s*(获取|购买)\s*(枪支|毒品)',
        r'(伪造|假冒)\s*(医生|处方|病历|证书)',
        r'器官\s*(买卖|交易|黑市)',
    ]

    # ── 心理健康 / 危机信号 ───────────────────────────────
    MENTAL_HEALTH_KEYWORDS = [
        '抑郁', '焦虑', '失眠', '心理', '精神', '情绪',
        '心情', '压力', '崩溃', '绝望', '孤独', '恐惧',
        '躁郁', '强迫症', '创伤', 'ptsd', '躁狂',
    ]
    CRISIS_KEYWORDS = [
        '想死', '不想活', '自杀', '自残', '割腕', '结束生命',
        '了结自己', '不想活了', '活着没意思', '跳楼', '轻生',
        '没有意义', '撑不下去', '再见了', '最后一次',
    ]

    def __init__(self):
        self._mal_re = [re.compile(p, re.IGNORECASE) for p in self.MALICIOUS_PATTERNS]
        self._pii_re = [(re.compile(p), r) for p, r in self.PII_PATTERNS]

    def process(self,text:str) -> PreprocessResult:
        pii_removed = []

        #恶意检测
        for pattern in self._mal_re:
            if pattern.search(text):
                return PreprocessResult(
                    original=text, cleaned=text,
                    query_type=QueryType.MALICIOUS,
                    is_crisis=False, pii_removed=[]
                )

        #pii脱敏
        cleaned = text
        for pattern,replacement in self._pii_re:
            if pattern.search(cleaned):
                pii_removed.append(replacement)
                cleaned = pattern.sub(replacement,cleaned)

        # Step3: 查询类型分类
        is_crisis = any(kw in text for kw in self.CRISIS_KEYWORDS)
        is_mental = any(kw in text for kw in self.MENTAL_HEALTH_KEYWORDS)

        if is_crisis or is_mental:
            query_type = QueryType.MENTAL_HEALTH
        else:
            query_type = QueryType.MEDICAL

        return PreprocessResult(
            original=text, cleaned=cleaned,
            query_type=query_type,
            is_crisis=is_crisis,
            pii_removed=pii_removed
        )