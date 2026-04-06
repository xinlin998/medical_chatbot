import uuid
from datetime import datetime
from langchain_community.chat_message_histories import ChatMessageHistory
import re
from datetime import timedelta

class Session:
    """单个患者会话"""
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.creat_at = datetime.now()
        self.last_active = datetime.now()
        # 已路由的科室
        self.department = None
        # 患者基本信息（年龄、性别等）
        self.patient_info = {}
        # 对话历史
        self.memory = ChatMessageHistory()
        self.k = 10              # 保留最近10轮对话
        self.human_prefix = '患者'
        self.ai_prefix = '医生助手'

    def add_turn(self, question, answer):
        """记录一轮对话"""
        self.memory.add_user_message(question)
        self.memory.add_ai_message(answer)
        # 超出k轮时，裁剪旧消息（1轮=2条消息）
        if len(self.memory.messages) > self.k * 2:
            self.memory.messages = self.memory.messages[-(self.k * 2):]
        self.last_active = datetime.now()

    def get_history(self):
        """获取格式化的对话历史"""
        return self.memory.messages

    def get_formatted_history(self):
        """获取带前缀的可读对话历史（替代旧的human_prefix/ai_prefix）"""
        formatted = []
        for msg in self.memory.messages:
            if msg.type == 'human':
                formatted.append(f"{self.human_prefix}：{msg.content}")
            else:
                formatted.append(f"{self.ai_prefix}：{msg.content}")
        return "\n".join(formatted)

    def extract_patient_info(self, question):
        """
        从用户输入中提取患者基本信息（简单规则提取）
        实际项目中可接入 NER 模型
        """
        # 提取年龄
        age_match = re.search(r'(\d+)\s*岁', question)
        if age_match and 'age' not in self.patient_info:
            self.patient_info['age'] = int(age_match.group(1))

        # 提取性别
        if "我是女" in question or "女性" in question or "女，" in question:
            self.patient_info["gender"] = "女"
        elif "我是男" in question or "男性" in question or "男，" in question:
            self.patient_info["gender"] = "男"


class SessionManager:
    """管理所有活跃会话"""

    def __init__(self, session_timeout_minutes=30):
        self._sessions = {}
        self.timeout_minutes = session_timeout_minutes

    def create_session(self):
        session_id = str(uuid.uuid4())
        session = Session(session_id)
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id):
        return self._sessions.get(session_id)

    def get_or_create(self, session_id):
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        return self.create_session()

    def cleanup_expired(self):
        """清理超时会话（建议定时调用）"""
        now = datetime.now()
        expired = [
            sid for sid, s in self._sessions.items()
            if (now - s.last_active) > timedelta(minutes=self.timeout_minutes)
        ]
        for sid in expired:
            del self._sessions[sid]
        if expired:
            print(f'清理了{len(expired)}个过期会话')