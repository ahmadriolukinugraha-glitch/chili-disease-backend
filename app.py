import gradio as gr
import uvicorn
from main import app as fastapi_app

with gr.Blocks(title="Chilli Leaf Disease Detection API") as demo:
    gr.Markdown("# 🌶️ Chilli Leaf Disease Detection API")
    gr.Markdown("Server Backend FastAPI aktif. Akses `/docs` untuk dokumentasi interaktif API.")

app = gr.mount_gradio_app(fastapi_app, demo, path="/ui")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)