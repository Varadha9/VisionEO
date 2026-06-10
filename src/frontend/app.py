"""
VisionEO Gradio Frontend
Natural language interface for querying ISRO satellite imagery.
"""

import os
import uuid

import gradio as gr
import httpx

API_URL = f"http://localhost:{os.getenv('API_PORT', 8000)}"


def query_visioneo(
    image_path: str,
    question: str,
    session_id: str,
    history: list[list[str]],
):
    if image_path is None:
        return history, session_id, "⚠️ Please upload a satellite image first."
    if not question.strip():
        return history, session_id, "⚠️ Please enter a question."

    if not session_id:
        session_id = str(uuid.uuid4())

    try:
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        filename = os.path.basename(image_path)
        response = httpx.post(
            f"{API_URL}/query",
            files={"image": (filename, image_bytes)},
            data={"question": question, "session_id": session_id},
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()
        answer = data["answer"]
        session_id = data["session_id"]

        history.append([question, answer])
        return history, session_id, ""

    except httpx.ConnectError:
        return history, session_id, "❌ Cannot connect to VisionEO API. Is the server running?"
    except Exception as e:
        return history, session_id, f"❌ Error: {e}"


def clear_session(session_id: str):
    if session_id:
        try:
            httpx.delete(f"{API_URL}/history/{session_id}", timeout=5.0)
        except Exception:
            pass
    return [], str(uuid.uuid4()), ""


with gr.Blocks(
    title="VisionEO — ISRO Satellite Image Analyser",
) as demo:

    gr.Markdown(
        """
        # 🛰️ VisionEO
        ### Multimodal Edge AI for ISRO Earth Observation Imagery
        Upload a satellite image and ask questions in plain English — entirely offline.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="Upload Satellite Image",
                type="filepath",
                sources=["upload"],
                height=350,
            )
            gr.Markdown(
                "**Supported formats:** TIFF, PNG, JPG (max 50MB)  \n"
                "**Sources:** ISRO Bhoonidhi, Bhuvan, MOSDAC"
            )
            gr.Examples(
                examples=[
                    ["Which areas appear to be flooded?"],
                    ["What percentage of land shows drought stress?"],
                    ["Identify any urban expansion in this image."],
                    ["Are there signs of deforestation visible?"],
                    ["Describe the water bodies present in this image."],
                ],
                inputs=gr.Textbox(visible=False),
                label="Example Queries",
            )

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="VisionEO Analysis",
                height=400,
                layout="bubble",
            )
            with gr.Row():
                question_input = gr.Textbox(
                    placeholder="Ask a question about the satellite image...",
                    label="Your Question",
                    scale=4,
                    lines=2,
                )
                submit_btn = gr.Button("Analyse", variant="primary", scale=1)

            error_box = gr.Textbox(label="Status", visible=True, interactive=False)

            with gr.Row():
                clear_btn = gr.Button("🗑️ New Session", variant="secondary")

    session_state = gr.State(str(uuid.uuid4()))

    submit_btn.click(
        fn=query_visioneo,
        inputs=[image_input, question_input, session_state, chatbot],
        outputs=[chatbot, session_state, error_box],
    ).then(lambda: "", outputs=question_input)

    question_input.submit(
        fn=query_visioneo,
        inputs=[image_input, question_input, session_state, chatbot],
        outputs=[chatbot, session_state, error_box],
    ).then(lambda: "", outputs=question_input)

    clear_btn.click(
        fn=clear_session,
        inputs=[session_state],
        outputs=[chatbot, session_state, error_box],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("UI_PORT", 7860)),
        share=False,
        theme=gr.themes.Soft(primary_hue="blue"),
    )
