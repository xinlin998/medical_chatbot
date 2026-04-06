from fastapi import APIRouter, HTTPException
from api.schemas import ChatRequest, ChatResponse
import traceback

router = APIRouter()

# chatbot实例由main.py注入
_chatbot = None

def set_chatbot(bot):
    global _chatbot
    _chatbot = bot

@router.post('/chat', response_model=ChatResponse)
async def chat(request: ChatRequest):
    if _chatbot is None:
        raise HTTPException(status_code=503, detail="chatbot 服务未初始化")
    try:
        result = _chatbot.chat(
            question=request.question,
            session_id=request.session_id,
        )
        return ChatResponse(**result)
    except Exception as e:
        traceback.print_exc()  # ← 加这行，终端会打印完整报错
        raise HTTPException(status_code=500, detail=str(e))

@router.get('/health')
async def health_check():
    return {'status': 'ok', 'service': 'medical-chatbot'}

@router.get('/departments')
async def list_departments():
    from src.config import DEPARTMENTS
    return {'departments': list(DEPARTMENTS.keys())}

