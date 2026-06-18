from __future__ import annotations

import argparse
import json
import re
import types
from pathlib import Path

import torch
import torch.nn as nn
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from .utils import ensure_dir, load_config


DOMAIN_LABELS = {
    "korean_history": "한국사",
    "llm_agent": "Large Language Models and Agents",
    "economics": "Economics",
}


def patch_attention_interface() -> None:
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


def model_family_tag(model_name_or_path: str) -> str:
    s = str(model_name_or_path).lower()
    if "exaone-deep" in s:
        return "exaone-deep"
    if "exaone-3.5" in s or "exaone35" in s:
        return "exaone-3.5"
    if "exaone-3.0" in s:
        return "exaone-3.0"
    return ""


def assert_no_incompatible_existing_adapter(out_dir: Path, base_model: str) -> None:
    cfg_file = out_dir / "adapter_config.json"
    if not cfg_file.exists():
        return

    try:
        with cfg_file.open("r", encoding="utf-8") as f:
            acfg = json.load(f)
    except Exception:
        return

    old_base = str(acfg.get("base_model_name_or_path", ""))
    old_family = model_family_tag(old_base)
    new_family = model_family_tag(base_model)

    if old_family and new_family and old_family != new_family:
        raise RuntimeError(
            f"Existing adapter in {out_dir} seems incompatible with current base model.\n"
            f"existing adapter base: {old_base}\n"
            f"current base model   : {base_model}\n"
            f"EXAONE-Deep adapter는 EXAONE-3.5에 재사용할 수 없습니다.\n"
            f"해당 adapter 디렉토리를 백업/삭제한 뒤 EXAONE-3.5 기준으로 다시 학습하십시오."
        )


def build_system_prompt(domain: str, dcfg: dict) -> str:
    label = dcfg.get("display_name", DOMAIN_LABELS.get(domain, domain))
    language = dcfg.get("language", "ko")

    if language == "en":
        return (
            f"You are a question-answering assistant specialized in {label}. "
            "Answer in English. Use provided context when available. "
            "If evidence is insufficient, say so. Do not invent unsupported details."
        )

    return (
        f"당신은 {label} 분야의 질의응답 보조자입니다. "
        "반드시 한국어로 답하십시오. 제공된 근거가 있으면 그것을 우선 사용하십시오. "
        "근거가 부족하면 부족하다고 말하고, 모르는 내용을 지어내지 마십시오."
    )


def normalize_sft_example(example: dict, tokenizer, domain: str, dcfg: dict) -> dict:
    """
    다음 세 형식을 모두 지원한다.

    1) {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]}
    2) {"instruction": "...", "input": "...", "output": "..."}
    3) 기존 호환: {"text": "..."}
    """
    if "messages" in example and example["messages"]:
        messages = example["messages"]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    if "instruction" in example and "output" in example:
        user_content = str(example.get("instruction", "")).strip()
        extra_input = str(example.get("input", "")).strip()
        if extra_input:
            user_content = f"{user_content}\n\nContext:\n{extra_input}"

        messages = [
            {"role": "system", "content": build_system_prompt(domain, dcfg)},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": str(example.get("output", "")).strip()},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    if "question" in example and "answer" in example:
        context = str(example.get("context", "")).strip()
        user_content = str(example.get("question", "")).strip()
        if context:
            user_content = f"Context:\n{context}\n\nQuestion:\n{user_content}"

        messages = [
            {"role": "system", "content": build_system_prompt(domain, dcfg)},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": str(example.get("answer", "")).strip()},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    if "text" in example:
        # 기존 prepare_sft.py 출력과의 호환성 유지.
        return {"text": str(example["text"])}

    raise RuntimeError(
        "Unsupported SFT example format. Expected one of: "
        "{messages}, {instruction,input,output}, {question,context,answer}, or {text}."
    )


def train(config_path: str, domain: str) -> None:
    cfg = load_config(config_path)
    dcfg = cfg["domains"][domain]
    train_cfg = cfg.get("training", {})

    base_model = cfg["base_model"]
    train_file = dcfg["sft_jsonl"]
    out_dir = Path(dcfg["adapter_dir"])
    ensure_dir(out_dir)

    assert_no_incompatible_existing_adapter(out_dir, base_model)

    train_path = Path(train_file)
    if not train_path.exists():
        raise FileNotFoundError(
            f"SFT file does not exist: {train_file}\n"
            f"먼저 crawler와 prepare_sft를 실행하십시오."
        )

    if train_path.stat().st_size == 0:
        raise RuntimeError(
            f"SFT file is empty: {train_file}\n"
            f"crawler가 문서를 하나도 수집하지 못했습니다. "
            f"data/raw/{domain}.jsonl 파일과 crawler warning을 먼저 확인하십시오."
        )

    print(f"[INFO] domain     : {domain}")
    print(f"[INFO] base_model : {base_model}")
    print(f"[INFO] train_file : {train_file}")
    print(f"[INFO] adapter_dir: {out_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    if not getattr(tokenizer, "chat_template", None):
        print("[WARN] tokenizer has no chat_template. Raw text SFT fallback will be used.")

    raw_ds = load_dataset("json", data_files=str(train_path), split="train")

    if len(raw_ds) == 0:
        raise RuntimeError(f"SFT dataset has zero examples: {train_file}")

    ds = raw_ds.map(
        lambda ex: normalize_sft_example(ex, tokenizer, domain, dcfg),
        remove_columns=raw_ds.column_names,
        desc="format SFT examples",
    )

    if len(ds) > 200:
        split = ds.train_test_split(test_size=0.05, seed=42)
        train_ds = split["train"]
        eval_ds = split["test"]
    else:
        train_ds = ds
        eval_ds = None

    print(f"[INFO] train samples: {len(train_ds)}")
    if eval_ds is not None:
        print(f"[INFO] eval samples : {len(eval_ds)}")

    patch_attention_interface()

    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
        dtype=compute_dtype,
    )

    model = patch_get_input_embeddings(model)
    model.config._attn_implementation = "eager"
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    # RTX 4050 Laptop 6GB VRAM 기준으로 max_length를 줄이고,
    # gradient checkpointing은 EXAONE remote code/PEFT 호환성 문제가 생기면 false가 안전하다.
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=False,
    )

    lora_r = int(train_cfg.get("lora_r", 8))
    lora_alpha = int(train_cfg.get("lora_alpha", 16))

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=float(train_cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    sft_kwargs = dict(
        output_dir=str(out_dir),
        dataset_text_field="text",
        max_length=int(train_cfg.get("max_length", 768)),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 16)),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type="cosine",
        warmup_steps=int(train_cfg.get("warmup_steps", 0)),
        logging_steps=int(train_cfg.get("logging_steps", 5)),
        save_steps=int(train_cfg.get("save_steps", 100)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        fp16=False,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=False,
        packing=False,
        report_to="none",
        eval_strategy="steps" if eval_ds is not None else "no",
    )

    if eval_ds is not None:
        sft_kwargs["eval_steps"] = int(train_cfg.get("eval_steps", 100))

    args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    print(f"[INFO] saved LoRA adapter -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument(
        "--domain",
        required=True,
        choices=["korean_history", "llm_agent", "economics"],
    )
    args = ap.parse_args()
    train(args.config, args.domain)


if __name__ == "__main__":
    main()
