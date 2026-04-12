# 医疗问诊聊天机器人

基于 RAG（检索增强生成）技术的智能医疗问诊系统，支持多科室自动路由与对话记忆，加入HITL，评估与防护功能，同时将有效对话内容进行SQL存储，当其积累到一定数量后可利用微调技术，进一步优化系统功能。

## 功能特性

- 自动识别症状并路由至对应科室（内科、外科、儿科等）
- 基于RAG+BM25的知识库问答
- 多轮对话记忆管理,已具备短期和语义记忆，后续可进一步加入长期记忆Mem0，和情景记忆功能
- 具备用户输入处理系统，可根据用户输入判断风险等级进而决定是否需要转人工
- 采用Qwen/Qwen3Guard-Gen-0.6B和关键词检索，作为安全防护模块
- 对每轮有效对话进行评估，可利用累计数据进行微调
- RESTful API 接口

## 技术栈

- **后端**：FastAPI + Python + Gradio
- **AI 框架**：LangChain
- **向量数据库**：FAISS
- **嵌入模型**：BAAI/bge-large-zh-v1.5
- **防护模型**：Qwen/Qwen3Guard-Gen-0.6B
- **LLM**：deepseek-ai/DeepSeek-V3.2

## 快速开始

### 安装依赖

pip install -r requirements.txt


### 配置环境变量

新建 `.env` 文件，填入以下内容：

OPENAI_API_KEY=你的APIKey
BASE_URL=你的BaseURL
HUGGING_FACE_TOKEN=你的huggingfacetoken

### 向量库生成

运行scripts下的build_vector_store.py文件生成向量库

### 启动服务

uvicorn api.main:app --reload


访问 http://127.0.0.1:8000/docs 查看接口文档。

### 可视化界面

运行app.py弹出可视化界面，用户可在里面进行输入，开发者可进一步完善界面功能。

### 输入防护评估全流程

![alt text](image.png)

## 项目结构

## 项目结构
```
MEDICAL_CHATBOT
│  .env
│  .gitignore
│  chat_history.db
│  README.md
│  requirements.txt
│  structure.txt
│  
├─.idea
│  │  medical_chatbot.iml
│  │  misc.xml
│  │  modules.xml
│  │  vcs.xml
│  │  workspace.xml
│  │  
│  └─inspectionProfiles
│          profiles_settings.xml
│          
├─api
│  │  main.py
│  │  routes.py
│  │  schemas.py
│  │  
│  └─__pycache__
│          main.cpython-313.pyc
│          routes.cpython-313.pyc
│          schemas.cpython-313.pyc
│          
├─app
│      app.py
│      
├─data
│      儿科.csv
│      内科.csv
│      外科.csv
│      妇产科.csv
│      男科.csv
│      肿瘤科.csv
│      
├─scripts
│      build_vector_store.py
│      
├─src
│  │  chatbot.py
│  │  config.py
│  │  database.py
│  │  data_processor.py
│  │  department_router.py
│  │  evaluation.py
│  │  guardrails.py
│  │  hitl_classifier.py
│  │  mental_health_handler.py
│  │  qwen3_guard.py
│  │  rag_chain.py
│  │  safety_guardrail_layers.py
│  │  safety_preprocess.py
│  │  session_manager.py
│  │  vector_store_builder.py
│  │  __init__.py
│  │  
│  └─__pycache__
│          chatbot.cpython-313.pyc
│          config.cpython-313.pyc
│          database.cpython-313.pyc
│          data_processor.cpython-313.pyc
│          department_router.cpython-313.pyc
│          evaluation.cpython-313.pyc
│          guardrails.cpython-313.pyc
│          hitl_classifier.cpython-313.pyc
│          mental_health_handler.cpython-313.pyc
│          qwen3_guard.cpython-313.pyc
│          rag_chain.cpython-313.pyc
│          safety_guardrail_layers.cpython-313.pyc
│          safety_preprocess.cpython-313.pyc
│          session_manager.cpython-313.pyc
│          vector_store_builder.cpython-313.pyc
│          __init__.cpython-313.pyc
│          
└─vector_store
    ├─all_departments
    │      index.faiss
    │      index.pkl
    │      
    ├─andrology
    │      index.faiss
    │      index.pkl
    │      
    ├─internal_medicine
    │      index.faiss
    │      index.pkl
    │      
    ├─obstetrics_and_gynecology
    │      index.faiss
    │      index.pkl
    │      
    ├─oncology
    │      index.faiss
    │      index.pkl
    │      
    ├─pediatrics
    │      index.faiss
    │      index.pkl
    │      
    └─surgery
            index.faiss
            index.pkl
```



## API 说明

| 接口 | 方法 | 说明 |
|---|---|---|
| `/api/v1/chat` | POST | 发送问诊消息 |
| `/api/v1/health` | GET | 健康检查 |
| `/api/v1/departments` | GET | 查看支持科室 |
