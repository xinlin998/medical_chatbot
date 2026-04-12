import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/api/v1/chat"

session_id = None

def chat(user_message, history):
    global session_id

    payload = {
        "question": user_message,
        "session_id": session_id or ""
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=120)
        result = response.json()

        # 保存 session_id 用于多轮对话
        session_id = result.get("session_id", "")

        answer = result.get("answer", "抱歉，未能获取回复")
        department = result.get("department", "未知")
        sources = result.get("sources", [])

        # 格式化回复
        reply = f"**【{department}】**\n\n{answer}"

        if sources:
            reply += "\n\n---\n📚 **参考来源：**"
            for s in sources[:3]:
                reply += f"\n- {s.get('title', '未知')}"

        return reply

    except requests.exceptions.ConnectionError:
        return "❌ 无法连接到服务器，请确认 uvicorn 正在运行"
    except Exception as e:
        return f"❌ 发生错误：{str(e)}"

def reset_session():
    global session_id
    session_id = None
    return [], ""

with gr.Blocks(title="医疗问诊助手") as demo:

    gr.Markdown("""
    # 🏥 医疗问诊助手
    请描述您的症状，系统将自动为您匹配对应科室并给出建议。
    > ⚠️ 本系统仅供参考，不能替代专业医生诊断，如有紧急情况请及时就医。
    """)

    chatbot = gr.Chatbot(
        label="问诊对话",
        height=500,
        avatar_images=("👤", "🤖"),
    )

    with gr.Row():
        msg = gr.Textbox(
            placeholder="请输入您的症状，例如：我最近头痛、发烧，持续三天了...",
            label="",
            scale=9,
            container=False,
        )
        send_btn = gr.Button("发送", scale=1, variant="primary")

    with gr.Row():
        clear_btn = gr.Button("🗑️ 清空对话", scale=1)
        reset_btn = gr.Button("🔄 重置会话", scale=1)

    gr.Examples(
        examples=[
            "我最近头痛、发烧，持续三天了",
            "我腹部疼痛，有点恶心想吐",
            "我小孩最近咳嗽厉害，该看什么科",
            "我最近总是尿频，有排尿困难",
        ],
        inputs=msg,
        label="常见问题示例"
    )

    # 发送消息
    def respond(user_message, history):
        if not user_message.strip():
            return history, ""
        reply = chat(user_message, history)
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})
        return history, ""

    msg.submit(respond, [msg, chatbot], [chatbot, msg])
    send_btn.click(respond, [msg, chatbot], [chatbot, msg])
    clear_btn.click(fn=lambda: [], outputs=chatbot)
    reset_btn.click(reset_session, outputs=[chatbot, msg])

if __name__ == "__main__":
    # ✅ 新
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft()  # ← 移到这里
    )