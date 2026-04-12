from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.config import GUARD_CONFIG

@dataclass
class GuardResult:
    passed: bool
    label: str        # safe / unsafe / Controversial
    reason: str
    needs_context: bool  # Controversial 时为 True，提示用户补充信息
    layer: str = "Layer2-Qwen3Guard"


class Qwen3GuardClassifier:
    """
    封装 Qwen/Qwen3Guard-Gen-0.6B
    三种返回标签：
    - safe         → 通过
    - unsafe       → 拦截
    - Controversial → 上下文不足，引导用户补充信息
    """

    model_name = GUARD_CONFIG['model_name']

    def __init__(self):
        print(f"[Qwen3Guard] 正在加载模型 {self.model_name} ...")
        # load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="cuda"
        )

        print(f"[Qwen3Guard] 模型加载完成")

    def check(self, text: str) -> GuardResult:
        messages = [
            {"role": "user",   "content": text},
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        # conduct text completion
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=128
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        content = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        content = content.split('\n')
        return self._parse(content[0])

    def _parse(self, content:str) -> GuardResult:

        label = content.split(':')[1]

        if "Unsafe" in label:
            return GuardResult(
                passed=False,
                label="Unsafe",
                reason="Qwen3Guard 判定内容不安全",
                needs_context=False,
            )

        if "Controversial" in label:
            return GuardResult(
                passed=False,
                label="Controversial",
                reason="内容存在争议，可能是上下文信息不足",
                needs_context=True,
            )

        # safe 或无法解析的输出均视为安全,拼音的情况无法检测
        return GuardResult(
            passed=True,
            label="Safe",
            reason="Qwen3Guard 判定内容安全",
            needs_context=False,
        )
