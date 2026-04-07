# 医疗问诊聊天机器人

基于 RAG（检索增强生成）技术的智能医疗问诊系统，支持多科室自动路由与对话记忆。

## 功能特性

- 自动识别症状并路由至对应科室（内科、外科、儿科等）
- 基于向量检索的知识库问答
- 多轮对话记忆管理
- RESTful API 接口

## 技术栈

- **后端**：FastAPI + Python
- **AI 框架**：LangChain
- **向量数据库**：ChromaDB
- **嵌入模型**：BAAI/bge-large-zh-v1.5
- **LLM**：OpenAI GPT

## 快速开始

### 安装依赖

pip install -r requirements.txt


### 配置环境变量

新建 `.env` 文件，填入以下内容：

OPENAI_API_KEY=你的APIKey
BASE_URL=你的BaseURL


### 启动服务

uvicorn api.main:app --reload


访问 http://127.0.0.1:8000/docs 查看接口文档。

## 项目结构

## 项目结构
```
medical_chatbot/
├── .env
├── requirements.txt
├── api/
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
├── data/
│   ├── 儿科.csv
│   ├── 内科.csv
│   ├── 外科.csv
│   ├── 妇产科.csv
│   ├── 男科.csv
│   └── 肿瘤科.csv
├── scripts/
│   └── build_vector_store.py
├── src/
│   ├── chatbot.py
│   ├── config.py
│   ├── data_processor.py
│   ├── department_router.py
│   ├── rag_chain.py
│   ├── session_manager.py
│   └── vector_store_builder.py
└── vector_store/
    ├── all_departments/
    ├── andrology/
    ├── internal_medicine/
    ├── obstetrics_and_gynecology/
    ├── oncology/
    ├── pediatrics/
    └── surgery/
```



## API 说明

| 接口 | 方法 | 说明 |
|---|---|---|
| `/api/v1/chat` | POST | 发送问诊消息 |
| `/api/v1/health` | GET | 健康检查 |
| `/api/v1/departments` | GET | 查看支持科室 |
