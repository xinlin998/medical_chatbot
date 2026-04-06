import pandas as pd
from langchain_core.documents import Document
from typing import List
from src.config import DATA_DIR,DEPARTMENTS

class MedicalDataProcessor:
    """
    负责读取各科室 CSV 文件，将每一条 Q&A 转化为 LangChain Document 对象
    每条 Document 包含：
        - page_content: 问题+答案的完整文本（用于向量化检索）
        - metadata: 科室、标题、原始问题、原始答案（用于过滤和展示）
    """

    def load_department(self,department:str) -> List[Document]:
        "加载单个科室的csv数据，转换为Document列表"
        dept_config = DEPARTMENTS.get(department)
        if not dept_config:
            raise ValueError(f'未知科室：{department}')

        file_path = DATA_DIR / dept_config['file']
        if not file_path.exists():
            raise FileNotFoundError(f'数据文件不存在：{file_path}')

        df = pd.read_csv(file_path,encoding='gb18030')
        df = self._clean_dataframe(df)

        documents = []
        for _,row in df.iterrows():
            content = self._build_content(row)

            doc = Document(
                page_content=content,
                metadata={
                    'department':department,
                    'title':str(row.get('title','')),
                    'ask':str(row.get('ask','')),
                    'answer': str(row.get('answer', '')),
                    'source': dept_config['file'],
                }
            )
            documents.append(doc)

        print(f'[{department}]成功加载{len(documents)}条数据')
        return documents

    def load_all_departments(self) -> dict[str,List[Document]]:
        """加载所有科室数据，返回 {科室名: [Document, ...]} 的字典"""
        all_docs = {}
        for dept in DEPARTMENTS:
            try:
                all_docs[dept] = self.load_department(dept)
            except FileNotFoundError as e:
                print(f'警告:{e}')
        return all_docs

    def load_all_as_flat(self) -> List[Document]:
        """加载所有科室数据，返回扁平化列表（用于全量索引）"""
        all_docs = []
        for docs in self.load_all_departments().values():
            all_docs.extend(docs)
        return all_docs

    def _clean_dataframe(self,df:pd.DataFrame) -> pd.DataFrame:
        """基础清洗：去除空行、去除极短问答"""
        df = df.dropna(subset=['ask','answer'])
        df = df[df['ask'].str.len() > 5]
        df = df[df['answer'].str.len() > 10]
        df = df.drop_duplicates(subset=['ask'])
        df = df.reset_index(drop=True)
        return df

    def _build_content(self,row:pd.Series) -> str:
        """构建用于向量化的文本内容"""
        title = str(row.get('title','')).strip()
        ask = str(row.get('ask', '')).strip()
        answer = str(row.get('answer', '')).strip()

        # 格式：疾病名称 + 患者问题 + 医生答案
        content = f'疾病:{title}\n患者问题:{ask}\n医生解答:{answer}'
        return content

