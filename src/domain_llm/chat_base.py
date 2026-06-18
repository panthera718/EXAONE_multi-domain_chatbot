from __future__ import annotations

import argparse
import json
import re
import types
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from .utils import load_config
except Exception:
    load_config = None


DEFAULT_BASE_MODEL = (
    "/root/MyFolder/LLM/private_llm_finetuning_project/"
    "models/EXAONE-3.5-2.4B-Instruct"
)


# -----------------------------------------------------------------------------
# EXAONE compatibility patches
# -----------------------------------------------------------------------------

def patch_attention_interface() -> None:
    """
    Some EXAONE remote-code / transformers combinations call
    ALL_ATTENTION_FUNCTIONS.get_interface(...). This patch keeps the model
    loadable when the installed transformers version does not expose it.
    """
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception as e:
        print(f"[WARN] could not import ALL_ATTENTION_FUNCTIONS: {e}")
        return

    if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
        return

    def get_interface(self, attn_implementation, eager_attention_forward=None):
        try:
            return self[attn_implementation]
        except Exception:
            pass

        if eager_attention_forward is not None:
            return eager_attention_forward

        try:
            return self["eager"]
        except Exception as e:
            raise RuntimeError(
                f"Could not resolve attention implementation: {attn_implementation}"
            ) from e

    ALL_ATTENTION_FUNCTIONS.get_interface = types.MethodType(
        get_interface,
        ALL_ATTENTION_FUNCTIONS,
    )
    print("[INFO] patched ALL_ATTENTION_FUNCTIONS.get_interface")


def patch_get_input_embeddings(model):
    """
    Some EXAONE remote-code models do not expose get_input_embeddings().
    This patch is harmless for base-only inference and useful for compatibility.
    """
    if callable(getattr(model, "get_input_embeddings", None)):
        try:
            emb = model.get_input_embeddings()
            if emb is not None:
                return model
        except Exception:
            pass

    vocab_size = getattr(model.config, "vocab_size", None)
    hidden_size = getattr(model.config, "hidden_size", None)

    candidates = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            ok_vocab = vocab_size is None or module.num_embeddings == vocab_size
            ok_hidden = hidden_size is None or module.embedding_dim == hidden_size
            if ok_vocab and ok_hidden:
                candidates.append((name, module))

    if not candidates:
        all_embeddings = [
            (name, module.num_embeddings, module.embedding_dim)
            for name, module in model.named_modules()
            if isinstance(module, nn.Embedding)
        ]
        raise RuntimeError(
            "Could not find input embedding layer for EXAONE.\n"
            f"vocab_size={vocab_size}, hidden_size={hidden_size}\n"
            f"Found embeddings: {all_embeddings}"
        )

    preferred_keywords = [
        "embed_tokens",
        "word_embeddings",
        "tok_embeddings",
        "wte",
        "embedding",
    ]

    selected_name, selected_embedding = candidates[0]
    for key in preferred_keywords:
        found = False
        for name, module in candidates:
            if key in name:
                selected_name, selected_embedding = name, module
                found = True
                break
        if found:
            break

    print(f"[INFO] patched input embedding: {selected_name}")

    def get_input_embeddings(self):
        return selected_embedding

    model.get_input_embeddings = types.MethodType(get_input_embeddings, model)
    return model


# -----------------------------------------------------------------------------
# Prompting and output cleaning
# -----------------------------------------------------------------------------

def infer_language(question: str) -> str:
    """Return 'ko' for Korean-looking questions, otherwise 'en'."""
    return "ko" if re.search(r"[가-힣]", question) else "en"


def build_base_only_messages(question: str, language: str) -> List[dict]:
    """
    Build a prompt for base-model-only inference.

    Important:
    - No RAG context is provided.
    - No LoRA adapter is used.
    - The model should answer only from its pretrained/instruction-tuned ability.
    """
    if language == "ko":
        system = (
            "당신은 일반 질의응답 보조자입니다. "
            "반드시 한국어로만 답하십시오. "
            "검색 자료, RAG, LoRA, 외부 문서, Source, Evidence를 사용했다고 말하지 마십시오. "
            "모르는 내용은 확정적으로 지어내지 말고, 불확실하면 불확실하다고 말하십시오. "
            "질문에 직접 답하십시오."
        )
        user = f"질문:\n{question}\n\n최종 답변:"
    else:
        system = (
            "You are a general question-answering assistant. "
            "Answer in English only. "
            "Do not claim that you used RAG, LoRA, retrieved documents, Source blocks, or Evidence. "
            "If you are not sure, say so briefly instead of inventing unsupported details. "
            "Answer the question directly."
        )
        user = f"Question:\n{question}\n\nFinal answer:"

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def clean_generated_answer(text: str) -> str:
    cleaned = text.strip()

    for start_tag, end_tag in [
        ("<thought>", "</thought>"),
        ("<think>", "</think>"),
    ]:
        while start_tag in cleaned and end_tag in cleaned:
            s = cleaned.find(start_tag)
            e = cleaned.find(end_tag, s)
            if e == -1:
                break
            cleaned = cleaned[:s] + cleaned[e + len(end_tag):]

    for tag in ["<thought>", "</thought>", "<think>", "</think>"]:
        cleaned = cleaned.replace(tag, "")

    for marker in [
        "**Answer:**", "Answer:", "Final answer:", "[Final Answer]",
        "답변:", "최종 답변:",
    ]:
        pos = cleaned.rfind(marker)
        if pos != -1:
            cleaned = cleaned[pos + len(marker):].strip()

    stop_markers = [
        "\n[Source]", "\n[Source:", "\n[Source ", "\n(Source", "\nSource:",
        "\nRetrieved material:", "\nRetrieved source material:", "\n검색 자료:",
        "\nQuestion:", "\n질문:", "\nAnswer:", "\nFinal answer:",
        "\n답변:", "\n최종 답변:", "\nReferences:", "\n참고문헌:",
    ]
    for marker in stop_markers:
        pos = cleaned.find(marker)
        if pos != -1:
            cleaned = cleaned[:pos].strip()

    cleaned = re.sub(r"\b[Ee]vidence\s*#?\s*\d+\b", "", cleaned)
    cleaned = re.sub(r"\b[Ee]vidence\b", "", cleaned)
    cleaned = re.sub(r"\b[Ss]ource\s*#?\s*\d+\b", "", cleaned)
    cleaned = re.sub(r"\b[Ss]ource\b", "", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"\[(?:Source\s*)?\d+\]", "", cleaned)

    cleaned = cleaned.replace("\\n", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"^\*+\s*", "", cleaned)

    return cleaned.strip()


# -----------------------------------------------------------------------------
# Model loading and generation
# -----------------------------------------------------------------------------

def get_base_model_from_config(config_path: Optional[str]) -> str:
    if not config_path:
        return DEFAULT_BASE_MODEL

    if load_config is None:
        return DEFAULT_BASE_MODEL

    path = Path(config_path)
    if not path.exists():
        return DEFAULT_BASE_MODEL

    try:
        cfg = load_config(str(path))
        return str(cfg.get("base_model") or DEFAULT_BASE_MODEL)
    except Exception:
        return DEFAULT_BASE_MODEL


def load_base_model_and_tokenizer(
    base_model: str,
    use_4bit: bool = True,
):
    patch_attention_interface()

    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
        dtype=compute_dtype,
    )

    model = patch_get_input_embeddings(model)
    model.config._attn_implementation = "eager"
    model.config.use_cache = True
    model.config.pad_token_id = tokenizer.pad_token_id

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id

    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_answer(
    model,
    tokenizer,
    messages: List[dict],
    max_input_tokens: int = 4096,
    max_new_tokens: int = 512,
) -> str:
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = "\n\n".join(
            f"{m['role'].upper()}:\n{m['content']}" for m in messages
        ) + "\n\nASSISTANT:\n"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.12,
        no_repeat_ngram_size=5,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    generated = output_ids[0][prompt_len:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return clean_generated_answer(answer)


# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default=None,
        help=(
            "Path or Hugging Face model id for the base model. "
            f"Default: {DEFAULT_BASE_MODEL}"
        ),
    )
    ap.add_argument(
        "--config",
        default=None,
        help="Optional config file. If --model is omitted, base_model is read from this file.",
    )
    ap.add_argument("--max-input-tokens", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--no-4bit", action="store_true", help="Disable 4-bit loading.")
    args = ap.parse_args()

    base_model = args.model or get_base_model_from_config(args.config)
    use_4bit = not args.no_4bit

    model, tokenizer = load_base_model_and_tokenizer(
        base_model=base_model,
        use_4bit=use_4bit,
    )

    print("")
    print("[INFO] base-only chatbot is ready.")
    print("[INFO] mode: base_only")
    print("[INFO] RAG: off")
    print("[INFO] LoRA: off")
    print("[INFO] base model:", base_model)
    print("[INFO] 4-bit:", "on" if use_4bit else "off")
    print("[INFO] type 'exit' or 'quit' to stop.")
    print("")

    while True:
        question = input("질문> ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        language = infer_language(question)
        messages = build_base_only_messages(question, language)
        answer = generate_answer(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
        )

        print("")
        print("[mode] base_only")
        print("[rag] off")
        print("[adapter] off")
        print("")
        print(answer)
        print("")


if __name__ == "__main__":
    main()
