from __future__ import annotations

import argparse
import json
import re
import types
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch
import torch.nn as nn
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .utils import load_config


DOMAIN_LABELS = {
    "korean_history": "한국사",
    "llm_agent": "Large Language Models and Agents",
    "economics": "Economics",
}


def patch_attention_interface() -> None:
    """
    일부 EXAONE remote code와 transformers 버전 조합에서
    ALL_ATTENTION_FUNCTIONS.get_interface(...)가 없어 생기는 오류를 우회한다.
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
    EXAONE remote code가 get_input_embeddings()를 노출하지 않는 경우
    PEFT adapter load/generation 과정에서 문제가 생길 수 있으므로 보정한다.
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


def model_family_tag(model_name_or_path: str) -> str:
    s = str(model_name_or_path).lower()
    if "exaone-deep" in s:
        return "exaone-deep"
    if "exaone-3.5" in s or "exaone35" in s:
        return "exaone-3.5"
    if "exaone-3.0" in s:
        return "exaone-3.0"
    return ""


def adapter_is_compatible(adapter_dir: Path, base_model: str) -> bool:
    """
    EXAONE-Deep에서 학습한 LoRA adapter를 EXAONE-3.5에 잘못 붙이는 것을 방지한다.
    """
    cfg_file = adapter_dir / "adapter_config.json"
    if not cfg_file.exists():
        return False

    try:
        with cfg_file.open("r", encoding="utf-8") as f:
            acfg = json.load(f)
    except Exception:
        return False

    adapter_base = str(acfg.get("base_model_name_or_path", ""))
    adapter_family = model_family_tag(adapter_base)
    base_family = model_family_tag(base_model)

    if adapter_family and base_family and adapter_family != base_family:
        print(
            f"[WARN] incompatible adapter skipped: {adapter_dir} "
            f"(adapter base={adapter_base}, current base={base_model})"
        )
        return False

    return True


class RagStore:
    def __init__(self, index_dir: Path, embedder: SentenceTransformer):
        self.index_dir = Path(index_dir)
        self.embedder = embedder

        index_file = self.index_dir / "index.faiss"
        docs_file = self.index_dir / "docs.json"

        if not index_file.exists():
            raise FileNotFoundError(f"Missing FAISS index: {index_file}")
        if not docs_file.exists():
            raise FileNotFoundError(f"Missing docs json: {docs_file}")

        self.index = faiss.read_index(str(index_file))

        with docs_file.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            self.docs = data
        elif isinstance(data, dict):
            if "docs" in data:
                self.docs = data["docs"]
            elif "chunks" in data:
                self.docs = data["chunks"]
            else:
                raise RuntimeError(
                    f"Unsupported docs.json format in {docs_file}. "
                    f"keys={list(data.keys())}"
                )
        else:
            raise RuntimeError(f"Unsupported docs.json format in {docs_file}")

        if len(self.docs) == 0:
            raise RuntimeError(f"No documents in {docs_file}")

    def search(self, query: str, top_k: int = 4) -> List[dict]:
        # multilingual-e5 계열은 query/passsage prefix를 쓰는 편이 검색 품질에 유리하다.
        q_emb = self.embedder.encode(
            ["query: " + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        scores, indices = self.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.docs):
                continue

            doc = self.docs[int(idx)]
            if isinstance(doc, str):
                doc = {"text": doc}

            doc = dict(doc)
            doc["_score"] = float(score)
            results.append(doc)

        return results


def index_is_ready(dcfg: dict) -> bool:
    index_dir = Path(dcfg["index_dir"])
    return (index_dir / "index.faiss").exists() and (index_dir / "docs.json").exists()


def adapter_is_ready(dcfg: dict) -> bool:
    adapter_dir = Path(dcfg["adapter_dir"])
    return (adapter_dir / "adapter_config.json").exists() and (
        adapter_dir / "adapter_model.safetensors"
    ).exists()


def load_available_rag_stores(cfg: dict, embedder: SentenceTransformer) -> Dict[str, RagStore]:
    stores = {}
    for domain, dcfg in cfg["domains"].items():
        index_dir = Path(dcfg["index_dir"])
        if not index_is_ready(dcfg):
            print(f"[WARN] skip domain without RAG index: {domain} ({index_dir})")
            continue
        stores[domain] = RagStore(index_dir, embedder)

    if not stores:
        raise RuntimeError(
            "No RAG index found. 먼저 최소 1개 도메인에 대해 build_index.py를 실행하십시오."
        )

    print("[INFO] loaded RAG domains:", ", ".join(stores.keys()))
    return stores


def keyword_score(question: str, domain: str, dcfg: dict) -> int:
    q = question.lower()

    keywords = dcfg.get("router_keywords")
    if not keywords:
        keywords = {
            "korean_history": [
                "한국사", "신라", "고구려", "백제", "조선", "고려", "삼국",
                "왕", "왕조", "역사", "통일신라", "발해", "일제", "독립",
            ],
            "llm_agent": [
                "llm", "large language model", "large language models",
                "language model", "transformer", "transformers",
                "pretraining", "supervised finetuning", "fine-tuning",
                "finetuning", "rlhf", "rag", "lora", "qlora",
                "peft", "prompt engineering", "agent", "agents",
            ],
            "economics": [
                "economics", "demand", "supply",
                "elasticity", "market", "consumer", "producer",
                "utility", "cost", "price", "equilibrium",
                "scarcity", "opportunity cost", "production possibility",
            ],
        }.get(domain, [])

    return sum(1 for kw in keywords if str(kw).lower() in q)


def route_domain_by_rag(
    question: str,
    stores: Dict[str, RagStore],
    cfg: dict,
    route_top_k: int = 1,
) -> Tuple[str, Dict[str, dict]]:
    """
    1차는 keyword, 2차는 모든 domain의 RAG top score를 비교한다.
    질문이 세 분야 중 하나라는 전제에서 가장 점수가 높은 domain으로 보낸다.
    """
    route_scores: Dict[str, dict] = {}

    for domain, store in stores.items():
        docs = store.search(question, top_k=route_top_k)
        best_rag = max((float(d.get("_score", 0.0)) for d in docs), default=0.0)
        kw = keyword_score(question, domain, cfg["domains"][domain])

        # cosine/IP score는 대략 0~1 범위, keyword는 discrete이므로 작은 boost만 부여한다.
        combined = best_rag + 0.05 * kw

        route_scores[domain] = {
            "rag_score": best_rag,
            "keyword_score": kw,
            "combined": combined,
        }

    best_domain = max(route_scores, key=lambda d: route_scores[d]["combined"])
    return best_domain, route_scores


def clean_context_text(text: str) -> str:
    text = text or ""

    # 표/이미지 marker는 제거하지 않는다.
    # 표는 Markdown 형태로 RAG 근거가 될 수 있고,
    # 이미지는 alt/caption/OCR 텍스트가 있는 경우 근거가 될 수 있다.
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue

        # 우리역사넷 footnote 번호성 단독 줄 제거
        if re.match(r"^\d{3,4}\)$", s):
            continue

        # 긴 참고문헌성 줄만 제거. 본문/표는 유지한다.
        if "≪" in s and "≫" in s and ("쪽" in s or "出版社" in s or "學報" in s):
            continue

        # 사이트 footer/navigation 잔여물 제거
        if s in {
            "사이트 소개", "자료별 소개", "이용안내", "공지사항",
            "오류신고", "저작권 정책", "개인정보 처리방침",
            "COPYRIGHT", "ALL RIGHT RESERVED",
        }:
            continue

        lines.append(s)

    return "\n".join(lines).strip()


def format_retrieved_context(docs: List[dict], max_chars_per_doc: int = 1800) -> str:
    context_blocks = []

    for i, doc in enumerate(docs, start=1):
        text = (
            doc.get("text")
            or doc.get("content")
            or doc.get("page_content")
            or ""
        )
        text = clean_context_text(text)

        # docs.json에 tables/images 필드가 별도로 보존된 경우도 함께 사용한다.
        if doc.get("tables") and "[TABLE" not in text and "[표]" not in text:
            table_text = "\n\n".join(str(t) for t in doc["tables"])
            text = f"{text}\n\n[TABLES]\n{table_text}".strip()

        if doc.get("images") and "[IMAGE" not in text and "[이미지]" not in text:
            image_lines = []
            for img in doc["images"]:
                if isinstance(img, dict):
                    alt = img.get("alt", "")
                    src = img.get("src", "")
                    caption = img.get("caption", "")
                    parts = []
                    if alt:
                        parts.append(f"alt={alt}")
                    if caption:
                        parts.append(f"caption={caption}")
                    if src:
                        parts.append(f"src={src}")
                    if parts:
                        image_lines.append("- " + ", ".join(parts))
                else:
                    image_lines.append("- " + str(img))
            if image_lines:
                text = f"{text}\n\n[IMAGES]\n" + "\n".join(image_lines)

        if len(text) > max_chars_per_doc:
            text = text[:max_chars_per_doc].rstrip() + "\n..."

        source = doc.get("url") or doc.get("source") or doc.get("title") or "unknown source"
        title = doc.get("title") or "untitled"

        context_blocks.append(
            f"[Source {i}]\n"
            f"Title: {title}\n"
            f"Source: {source}\n"
            f"{text}"
        )

    return "\n\n".join(context_blocks)


def build_messages(question: str, domain: str, dcfg: dict, docs: List[dict]) -> List[dict]:
    domain_label = dcfg.get("display_name", DOMAIN_LABELS.get(domain, domain))
    language = dcfg.get("language", "ko")

    context = format_retrieved_context(docs)
    evidence = build_evidence_snippets(question, docs)

    if language == "en":
        system = (
            f"You are a question-answering assistant specialized in {domain_label}. "
            "Answer in English only. "
            "Use the retrieved source material as the primary evidence. "
            "If the question asks for a number, amount, year, date, scale, or period, "
            "first look for explicit numerical expressions in the retrieved material. "
            "If an explicit number appears in the retrieved material, state that number directly. "
            "If multiple numbers appear, distinguish their meanings. "
            "Do not say the material is insufficient when the retrieved material contains a direct answer. "
            "Do not invent unsupported details. "
            "Do not reveal hidden reasoning. "
            "Do not output Evidence, Source blocks, URLs, footnote lists, or placeholder citations. "
            "Do not copy long passages verbatim. "
            #"Keep the answer concise and directly answer the question."
        )

        if evidence:
            user = (
                "Key evidence candidates:\n"
                f"{evidence}\n\n"
                "Retrieved source material:\n"
                f"{context}\n\n"
                "Question:\n"
                f"{question}\n\n"
                "Final answer:"
            )
        else:
            user = (
                "Retrieved source material:\n"
                f"{context}\n\n"
                "Question:\n"
                f"{question}\n\n"
                "Final answer:"
            )

    else:
        system = (
            f"당신은 {domain_label} 분야의 질의응답 보조자입니다. "
            "반드시 한국어로만 답하십시오. "
            "검색 자료를 우선 근거로 사용하십시오. "
            "질문이 숫자, 규모, 인원수, 연도, 시기, 기간을 묻는 경우에는 "
            "검색 자료 안의 수치 표현을 먼저 찾으십시오. "
            "검색 자료에 명시적인 수치가 있으면 그 수치를 직접 답하십시오. "
            "여러 수치가 있으면 각각의 의미를 구분해서 답하십시오. "
            "검색 자료에 직접 답이 있는데도 자료가 부족하다고 말하지 마십시오. "
            "근거 없는 내용을 확정적으로 지어내지 마십시오. "
            "내부 추론 과정, Evidence, Source 블록, URL, 각주 목록, 참고문헌 목록을 출력하지 마십시오. "
            "검색 자료를 길게 복사하지 말고 질문에 직접 답하십시오. "
            #"답변은 5문장 이내로 작성하십시오."
        )

        if evidence:
            user = (
                "핵심 근거 후보:\n"
                f"{evidence}\n\n"
                "검색 자료:\n"
                f"{context}\n\n"
                "질문:\n"
                f"{question}\n\n"
                "최종 답변:"
            )
        else:
            user = (
                "검색 자료:\n"
                f"{context}\n\n"
                "질문:\n"
                f"{question}\n\n"
                "최종 답변:"
            )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def load_model_and_tokenizer(
    cfg: dict,
    available_domains: List[str],
    load_adapters: bool = True,
):
    """
    Load the base model once. If load_adapters=False, do not load any LoRA
    adapters. This is used for rag_only mode.

    Important: when load_adapters=True, this keeps the same behavior as the
    original chat.py: it loads only domains whose config has use_adapter: true
    and whose adapter files exist.
    """
    base_model = cfg["base_model"]

    patch_attention_interface()

    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    if cfg.get("use_4bit", True):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        quantization_config = None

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

    adapter_domains: Dict[str, str] = {}

    if not load_adapters:
        print("[INFO] LoRA adapters disabled by --mode; use base model only")
        model.eval()
        return model, tokenizer, adapter_domains

    for domain in available_domains:
        dcfg = cfg["domains"][domain]
        adapter_dir = Path(dcfg["adapter_dir"])

        if not dcfg.get("use_adapter", False):
            print(f"[INFO] adapter disabled for domain: {domain}; use base model + RAG")
            continue

        if not adapter_is_ready(dcfg):
            print(f"[WARN] no LoRA adapter for domain: {domain} ({adapter_dir}); use base model")
            continue

        if not adapter_is_compatible(adapter_dir, base_model):
            continue

        if not isinstance(model, PeftModel):
            model = PeftModel.from_pretrained(
                model,
                str(adapter_dir),
                adapter_name=domain,
            )
        else:
            model.load_adapter(
                str(adapter_dir),
                adapter_name=domain,
            )

        adapter_domains[domain] = domain
        print(f"[INFO] loaded LoRA adapter: {domain} -> {adapter_dir}")

    model.eval()
    return model, tokenizer, adapter_domains

def clean_generated_answer(text: str) -> str:
    cleaned = text.strip()

    # Remove explicit thought blocks if a model emits them despite the prompt.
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

    # If the model emits a final-answer marker, keep only the answer after the last marker.
    for marker in [
        "**Answer:**", "Answer:", "Final answer:", "[Final Answer]",
        "답변:", "최종 답변:",
    ]:
        pos = cleaned.rfind(marker)
        if pos != -1:
            cleaned = cleaned[pos + len(marker):].strip()

    stop_markers = [
        "\n[Source]",
        "\n[Source:",
        "\n[Source ",
        "\n(Source",
        "\nSource:",
        "\nRetrieved source material:",
        "\n검색 자료:",
        "\nQuestion:",
        "\n질문:",
        "\nAnswer:",
        "\nFinal answer:",
        "\n답변:",
        "\n최종 답변:",
        "\nReferences:",
        "\n참고문헌:",
    ]

    for marker in stop_markers:
        pos = cleaned.find(marker)
        if pos != -1:
            cleaned = cleaned[:pos].strip()

    # Remove raw URLs that the model may hallucinate/copy.
    cleaned = re.sub(r"https?://\S+", "", cleaned)

    # Remove bracket-only fake citations like [1], [Source 2].
    cleaned = re.sub(r"\[(?:Source\s*)?\d+\]", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


@torch.inference_mode()
def generate_answer(
    model,
    tokenizer,
    adapter_domains: Dict[str, str],
    domain: str,
    messages: List[dict],
    use_lora: bool = True,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 384,
) -> str:
    if getattr(tokenizer, "chat_template", None):
        # EXAONE-3.5-Instruct safe handling.
        # apply_chat_template may return a string prompt, so tokenize explicitly.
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

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.12,
        no_repeat_ngram_size=5,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    if use_lora and isinstance(model, PeftModel) and domain in adapter_domains:
        model.set_adapter(adapter_domains[domain])
        output_ids = model.generate(**generation_kwargs)
    elif isinstance(model, PeftModel):
        # RAG-only mode or a domain with no adapter: force base model inference.
        with model.disable_adapter():
            output_ids = model.generate(**generation_kwargs)
    else:
        output_ids = model.generate(**generation_kwargs)

    generated = output_ids[0][prompt_len:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return clean_generated_answer(answer)

def print_route_debug(route_scores: Dict[str, dict]) -> None:
    print("\n[DEBUG ROUTER]")
    for domain, s in sorted(route_scores.items(), key=lambda kv: kv[1]["combined"], reverse=True):
        print(
            f"{domain:16s} "
            f"combined={s['combined']:.4f} "
            f"rag={s['rag_score']:.4f} "
            f"kw={s['keyword_score']}"
        )


def split_sentences_ko_en(text: str) -> list[str]:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    parts = re.split(r"(?<=[.!?。])\s+|(?<=다\.)\s+|(?<=다)\s+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 20]


def is_number_question(question: str) -> bool:
    q = question.lower()
    number_keywords = [
        "얼마", "몇", "수", "숫자", "규모", "인원", "명", "기간",
        "how many", "how much", "number", "amount", "population",
    ]
    return any(k in q for k in number_keywords)


def extract_query_terms(question: str) -> list[str]:
    terms = []
    for token in re.findall(r"[가-힣A-Za-z0-9]+", question):
        if len(token) >= 2:
            terms.append(token.lower())
    stop = {
        "은", "는", "이", "가", "을", "를", "에", "의", "로", "으로",
        "대한", "얼마인가", "무엇인가", "what", "how", "many", "much",
    }
    return [t for t in terms if t not in stop]


def build_evidence_snippets(question: str, docs: list[dict], max_snippets: int = 5) -> str:
    terms = extract_query_terms(question)
    want_number = is_number_question(question)

    candidates = []

    for doc_i, doc in enumerate(docs, start=1):
        text = (
            doc.get("text")
            or doc.get("content")
            or doc.get("page_content")
            or ""
        )
        text = clean_context_text(text)

        for sent in split_sentences_ko_en(text):
            sent_lower = sent.lower()

            score = 0
            for term in terms:
                if term in sent_lower:
                    score += 1

            if want_number and re.search(r"\d+\s*여?\s*(년|만|명|개|세기|등위|%)", sent):
                score += 5

            if want_number and re.search(r"\d", sent):
                score += 2

            if score > 0:
                candidates.append((score, doc_i, sent))

    candidates.sort(key=lambda x: x[0], reverse=True)

    lines = []
    seen = set()

    for score, doc_i, sent in candidates:
        key = sent[:120]
        if key in seen:
            continue
        seen.add(key)

        lines.append(f"- {sent}")

        if len(lines) >= max_snippets:
            break

    if not lines:
        return ""

    return "\n".join(lines)




def route_domain_by_keywords(
    question: str,
    available_domains: List[str],
    cfg: dict,
) -> Tuple[str, Dict[str, dict]]:
    """
    Domain routing for lora_only mode. Since RAG is disabled, choose the domain
    using only router keywords and a conservative fallback.
    """
    route_scores: Dict[str, dict] = {}
    for domain in available_domains:
        kw = keyword_score(question, domain, cfg["domains"][domain])
        route_scores[domain] = {
            "rag_score": 0.0,
            "keyword_score": kw,
            "combined": float(kw),
        }

    best_domain = max(route_scores, key=lambda d: route_scores[d]["combined"])

    if route_scores[best_domain]["keyword_score"] == 0:
        if re.search(r"[가-힣]", question) and "korean_history" in available_domains:
            best_domain = "korean_history"
        elif "llm_agent" in available_domains:
            best_domain = "llm_agent"
        else:
            best_domain = available_domains[0]

    return best_domain, route_scores


def build_lora_only_messages(question: str, domain: str, dcfg: dict) -> List[dict]:
    """
    Prompt for LoRA-only mode. This intentionally does not mention retrieved
    context. RAG+LoRA and RAG-only use the original build_messages() unchanged.
    """
    domain_label = dcfg.get("display_name", DOMAIN_LABELS.get(domain, domain))
    language = dcfg.get("language", "ko")

    if language == "en":
        system = (
            f"You are a question-answering assistant specialized in {domain_label}. "
            "Answer in English only. Use the domain LoRA adapter and the base model's general ability. "
            "Do not claim that you searched or retrieved documents. "
            "Do not output URLs, source blocks, Evidence labels, or reference lists. "
            "If you are not sure, say so briefly. Answer directly."
        )
        user = f"Question:\n{question}\n\nFinal answer:"
    else:
        system = (
            f"당신은 {domain_label} 분야의 질의응답 보조자입니다. "
            "반드시 한국어로만 답하십시오. 도메인 LoRA adapter와 기본 모델의 일반 능력을 바탕으로 답하십시오. "
            "검색했다고 말하지 말고, URL, Source 블록, Evidence 라벨, 참고문헌 목록을 출력하지 마십시오. "
            "확실하지 않으면 간단히 불확실하다고 말하십시오. 질문에 직접 답하십시오."
        )
        user = f"질문:\n{question}\n\n최종 답변:"

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument(
        "--mode",
        choices=["rag_lora", "rag_only", "lora_only"],
        default="rag_lora",
        help=(
            "rag_lora: original behavior, use retrieved context and LoRA adapter; "
            "rag_only: use retrieved context but disable LoRA; "
            "lora_only: use LoRA adapter without retrieved context."
        ),
    )
    ap.add_argument(
        "--domain",
        default=None,
        help="Optional fixed domain name. If omitted, the domain router is used.",
    )
    ap.add_argument("--debug-rag", action="store_true")
    ap.add_argument("--debug-router", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)

    use_rag = args.mode in {"rag_lora", "rag_only"}
    use_lora = args.mode in {"rag_lora", "lora_only"}

    stores: Dict[str, RagStore] = {}
    if use_rag:
        embedder = SentenceTransformer(cfg["embedding_model"])
        stores = load_available_rag_stores(cfg, embedder)
        available_domains = list(stores.keys())
    else:
        available_domains = list(cfg["domains"].keys())
        print("[INFO] RAG retrieval disabled by --mode lora_only")

    if args.domain is not None:
        if args.domain not in available_domains:
            raise ValueError(
                f"Requested domain '{args.domain}' is not available. "
                f"Available domains: {', '.join(available_domains)}"
            )
        model_domains = [args.domain]
    else:
        model_domains = available_domains

    model, tokenizer, adapter_domains = load_model_and_tokenizer(
        cfg,
        model_domains,
        load_adapters=use_lora,
    )

    max_input_tokens = int(cfg.get("max_input_tokens", 4096))
    max_new_tokens = int(cfg.get("max_new_tokens", 384))

    print("")
    print("[INFO] chatbot is ready.")
    print("[INFO] mode:", args.mode)
    print("[INFO] base model:", cfg["base_model"])
    print("[INFO] available domains:", ", ".join(available_domains))
    print("[INFO] type 'exit' or 'quit' to stop.")
    print("")

    while True:
        question = input("질문> ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            break

        if not question:
            continue

        if args.domain is not None:
            domain = args.domain
            route_scores = {
                domain: {"combined": 0.0, "rag_score": 0.0, "keyword_score": 0}
            }
        elif use_rag:
            domain, route_scores = route_domain_by_rag(question, stores, cfg)
        else:
            domain, route_scores = route_domain_by_keywords(question, available_domains, cfg)

        if args.debug_router:
            print_route_debug(route_scores)

        docs: List[dict] = []
        if use_rag:
            docs = stores[domain].search(question, top_k=args.top_k)

        if args.debug_rag:
            if not use_rag:
                print("\n[DEBUG RAG] RAG is disabled in lora_only mode.")
            else:
                print("\n[DEBUG RAG]")
                for i, d in enumerate(docs, 1):
                    print("=" * 80)
                    print(f"RAG {i}")
                    print("score:", d.get("_score"))
                    print("title:", d.get("title"))
                    print("url:", d.get("url"))
                    print((d.get("text") or "")[:1200])
                print("=" * 80)

        if use_rag:
            # Keep the original RAG prompt exactly as in the working chat.py.
            messages = build_messages(question, domain, cfg["domains"][domain], docs)
        else:
            messages = build_lora_only_messages(question, domain, cfg["domains"][domain])

        answer = generate_answer(
            model=model,
            tokenizer=tokenizer,
            adapter_domains=adapter_domains,
            domain=domain,
            messages=messages,
            use_lora=use_lora,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )

        print("")
        print(f"[domain] {domain} ({cfg['domains'][domain].get('display_name', DOMAIN_LABELS.get(domain, domain))})")
        print(f"[mode] {args.mode}")
        print(f"[rag] {'on' if use_rag else 'off'}")
        if use_lora and domain in adapter_domains:
            print(f"[adapter] {domain}")
        elif use_lora:
            print("[adapter] requested but unavailable; base model was used")
        else:
            print("[adapter] off")
        print("")
        print(answer)
        print("")


if __name__ == "__main__":
    main()
