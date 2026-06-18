from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .utils import chunk_text, ensure_dir, load_config, read_jsonl

import re


def build(config_path: str, domain: str) -> None:
    cfg = load_config(config_path)
    dcfg = cfg["domains"][domain]
    embed_model_name = cfg.get("embedding_model", "dragonkue/multilingual-e5-small-ko-v2")
    rows = read_jsonl(dcfg["raw_jsonl"])
    index_dir = Path(dcfg["index_dir"])
    ensure_dir(index_dir)

    docs: List[Dict[str, Any]] = []
    for row in rows:
        for i, chunk in enumerate(chunk_text(row["text"], max_chars=1500, overlap=150)):
            if is_bad_chunk(chunk):
                continue
            docs.append({
                "text": chunk,
                "url": row["url"],
                "title": row.get("title", "제목 없음"),
                "chunk_id": i,
                "domain": domain,
            })

    model = SentenceTransformer(embed_model_name)
    texts = ["passage: " + d["text"] for d in docs]
    emb = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    emb = np.asarray(emb, dtype="float32")

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    with open(index_dir / "docs.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"saved {len(docs)} chunks -> {index_dir}")


def is_bad_chunk(text: str) -> bool:
    stripped = text.strip()

    if len(stripped) < 80:
        return True

    bad_keywords = [
        "사이트 소개",
        "자료별 소개",
        "이용안내",
        "공지사항",
        "오류신고",
        "저작권 정책",
        "개인정보 처리방침",
        "이미지 이용 안내",
        "COPYRIGHT",
    ]

    if any(k in stripped for k in bad_keywords):
        return True

    # 권 목록이 너무 많이 들어간 chunk 제거
    volume_count = len(re.findall(r"\d{2}권\s+", stripped))
    if volume_count >= 5:
        return True

    # 목차성 줄이 지나치게 많은 chunk 제거
    toc_like = 0
    for line in stripped.splitlines():
        line = line.strip()
        if re.match(r"^[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+\.", line):
            toc_like += 1
        elif re.match(r"^\d+\)", line):
            toc_like += 1
        elif re.match(r"^\(\d+\)", line):
            toc_like += 1
        elif re.match(r"^[가-하]\.", line):
            toc_like += 1

    if toc_like >= 15:
        return True

    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument("--domain", required=True, choices=["korean_history", "llm_agent", "economics"])
    args = ap.parse_args()
    build(args.config, args.domain)


if __name__ == "__main__":
    main()
