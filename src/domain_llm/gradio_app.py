from __future__ import annotations

import argparse

import gradio as gr
from sentence_transformers import SentenceTransformer

from .chat import RagStore, answer, attach_adapters, load_model
from .utils import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    embedder = SentenceTransformer(cfg.get("embedding_model", "dragonkue/multilingual-e5-small-ko-v2"))
    stores = {d: RagStore(dcfg["index_dir"], embedder) for d, dcfg in cfg["domains"].items()}
    model, tokenizer = load_model(cfg)
    model = attach_adapters(model, cfg)
    model.eval()

    def respond(message, history):
        return answer(model, tokenizer, stores, cfg, message)

    demo = gr.ChatInterface(
        fn=respond,
        title="EXAONE Domain RAG + LoRA Chatbot",
        description="한국사 / LLM과 Agent / 미시경제학 질문에 대해 도메인 router가 adapter와 RAG index를 선택합니다.",
    )
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
