from pydantic import BaseModel
from typing import Optional, List
from typing import Optional

class ChatRequest(BaseModel):
    question:str
    session_id: Optional[str] = None

class Sourceltem(BaseModel):
    department:str
    title:str
    source_file:str

class ChatResponse(BaseModel):
    session_id:str
    answer:str
    department:str
    sources:List[Sourceltem]
    patient_info:dict

