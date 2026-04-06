from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from api.routes import router, set_chatbot
from src.chatbot import MedicalChatbot

@asynccontextmanager
async def lifespan(app:FastAPI):
    # 启动时初始化机器人（耗时操作）
    bot = MedicalChatbot()
    set_chatbot(bot)
    yield

app = FastAPI(
    title='医疗问诊聊天机器人 API',
    version='1.0.0',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(router,prefix='/api/v1')