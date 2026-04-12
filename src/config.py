from dotenv import load_dotenv
from pathlib import Path
from huggingface_hub import login
import os

#清华源镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

load_dotenv()

#加入HFtoken
login(token=os.getenv('Qwen3Guard-token'))

#路径配置
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
VECTOR_STORE_DIR = BASE_DIR / 'vector_store'

#科室配置
DEPARTMENTS = {
    "男科":  {"file": "男科.csv",  "keywords": ["男性", "前列腺", "阳痿", "早泄", "精子", "睾丸"]},
    "妇产科": {"file": "妇产科.csv", "keywords": ["月经", "妊娠", "宫颈", "卵巢", "子宫", "乳腺", "怀孕"]},
    "内科":  {"file": "内科.csv",  "keywords": ["高血压", "糖尿病", "心脏", "肺", "肝", "胃", "肠"]},
    "肿瘤科": {"file": "肿瘤科.csv", "keywords": ["癌", "肿瘤", "恶性", "化疗", "放疗", "转移", "切除"]},
    "儿科":  {"file": "儿科.csv",  "keywords": ["儿童", "小孩", "宝宝", "发育", "新生儿", "疫苗"]},
    "外科":  {"file": "外科.csv",  "keywords": ["手术", "骨折", "外伤", "阑尾", "疝气", "切除"]},
}
#科室映射，便于FAISS向量库建立
DEPT_NAME_MAP = {
    "男科":  "andrology",
    "妇产科": "obstetrics_and_gynecology",
    "内科":  "internal_medicine",
    "肿瘤科": "oncology",
    "儿科":  "pediatrics",
    "外科":  "surgery",
}
#LLM配置
LLM_CONFIG = {
    'model':'deepseek-ai/DeepSeek-V3.2',
    'temperature':0.3,
    'api_key':os.getenv('OPENAI_API_KEY'),
    'base_url':os.getenv('OPENAI_BASE_URL'),
}

#向量化模型配置
EMBEDDING_CONFIG = {
    'model_name':'BAAI/bge-large-zh-v1.5',
}

#检索配置
RETRIEVAL_CONFIG = {
    'top_k':5,
    'score_threshold':0.5
}

#安全模型配置
GUARD_CONFIG = {
    'model_name':"Qwen/Qwen3Guard-Gen-0.6B"
}