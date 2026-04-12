import sqlite3

DB_PATH = "chat_history.db"

def init_db():
    """初始化数据库，创建表"""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_evaluations (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id          TEXT NOT NULL,
            department          TEXT,
            question            TEXT NOT NULL,
            answer              TEXT NOT NULL,
            faithfulness        REAL,
            answer_relevancy    REAL,
            context_precision   REAL,
            context_recall      REAL,
            created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_data(session_id, department, question, answer, ragas_scores: dict):
    """
    保存一条问答记录及其评估分数
    ragas_scores 示例：
    {
        'faithfulness': 0.92,
        'answer_relevancy': 0.88,
        'context_precision': 0.81,
        'context_recall': 0.76
    }
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO chat_evaluations (
            session_id, department, question, answer,
            faithfulness, answer_relevancy, context_precision, context_recall
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        department,
        question,
        answer,
        ragas_scores.get("faithfulness"),
        ragas_scores.get("answer_relevancy"),
        ragas_scores.get("context_precision"),
        ragas_scores.get("context_recall"),
    ))
    conn.commit()
    conn.close()

def get_by_session(session_id: str):
    """查询某个会话的所有问答记录"""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT session_id, department, question, answer,
               faithfulness, answer_relevancy, context_precision, context_recall, created_at
        FROM chat_evaluations
        WHERE session_id = ?
        ORDER BY created_at
    """, (session_id,)).fetchall()
    conn.close()
    return rows

def get_average_scores():
    """查询所有记录的各指标平均分（用于整体质量监控）"""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("""
        SELECT
            COUNT(*)                    AS total,
            AVG(faithfulness)           AS avg_faithfulness,
            AVG(answer_relevancy)       AS avg_answer_relevancy,
            AVG(context_precision)      AS avg_context_precision,
            AVG(context_recall)         AS avg_context_recall
        FROM chat_evaluations
    """).fetchone()
    conn.close()
    return {
        "total":                row[0],
        "avg_faithfulness":     round(row[1] or 0, 4),
        "avg_answer_relevancy": round(row[2] or 0, 4),
        "avg_context_precision":round(row[3] or 0, 4),
        "avg_context_recall":   round(row[4] or 0, 4),
    }

def get_low_quality_records(threshold=0.6):
    """查询低质量回答（任意指标低于阈值）"""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT session_id, department, question, answer,
               faithfulness, answer_relevancy, context_precision, context_recall
        FROM chat_evaluations
        WHERE faithfulness        < ?
           OR answer_relevancy    < ?
           OR context_precision   < ?
           OR context_recall      < ?
        ORDER BY created_at DESC
    """, (threshold, threshold, threshold, threshold)).fetchall()
    conn.close()
    return rows

def get_department_stats():
    """按科室统计平均评分"""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT
            department,
            COUNT(*)                    AS total,
            AVG(faithfulness)           AS avg_faithfulness,
            AVG(answer_relevancy)       AS avg_answer_relevancy
        FROM chat_evaluations
        GROUP BY department
        ORDER BY total DESC
    """).fetchall()
    conn.close()
    return rows

def export_to_csv(output_path="evaluation_export.csv"):
    """导出全部记录为 CSV"""
    import csv
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT * FROM chat_evaluations ORDER BY created_at").fetchall()
    conn.close()
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "session_id", "department", "question", "answer",
            "faithfulness", "answer_relevancy",
            "context_precision", "context_recall", "created_at"
        ])
        writer.writerows(rows)
    print(f"已导出 {len(rows)} 条记录到 {output_path}")