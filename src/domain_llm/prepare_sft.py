from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from .utils import ensure_dir, load_config


def chunk_text(text: str, max_chars: int = 3000, overlap: int = 300) -> List[str]:
    text = text.strip()

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(0, end - overlap)

    return chunks


def build_sft_text(domain: str, dcfg: dict, title: str, url: str, chunk: str) -> str:
    language = dcfg.get("language", "ko")
    display_name = dcfg.get("display_name", domain)

    if language == "en":
        return f"""### Instruction:
You are a helpful assistant specialized in {display_name}.
Answer questions based on the following source material.

### Source:
Title: {title}
URL: {url}

{chunk}

### Response:
This material explains key concepts in {display_name}. Use the source content above to answer user questions accurately. If the source does not contain enough information, say that the source is insufficient rather than inventing unsupported details."""
    else:
        return f"""### 지시:
당신은 {display_name} 분야의 질의응답 보조자입니다.
아래 원문 자료를 바탕으로 질문에 답하십시오.

### 원문:
제목: {title}
URL: {url}

{chunk}

### 답변:
위 자료는 {display_name}와 관련된 핵심 내용을 설명합니다. 사용자의 질문에 답할 때 이 원문 내용을 우선적으로 근거로 사용하십시오. 원문만으로 부족한 내용은 부족하다고 말하고, 근거 없는 내용을 지어내지 마십시오."""


def prepare(
    config_path: str,
    domain: str,
    max_chars: int = 3000,
    overlap: int = 300,
) -> None:
    cfg = load_config(config_path)

    if domain not in cfg["domains"]:
        raise KeyError(
            f"Unknown domain: {domain}. "
            f"Available domains: {list(cfg['domains'].keys())}"
        )

    dcfg = cfg["domains"][domain]

    raw_file = Path(dcfg["raw_jsonl"])
    sft_file = Path(dcfg["sft_jsonl"])

    if not raw_file.exists():
        raise FileNotFoundError(
            f"Raw file does not exist: {raw_file}\n"
            f"먼저 crawler를 실행하십시오."
        )

    ensure_dir(sft_file.parent)

    examples = []

    with raw_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                page = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] skip invalid JSON line {line_no} in {raw_file}: {e}")
                continue

            title = page.get("title", "")
            url = page.get("url", "")
            text = page.get("text", "")

            if not text or len(text.strip()) < 100:
                print(f"[WARN] skip too short page: line={line_no}, url={url}")
                continue

            chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)

            for chunk in chunks:
                examples.append(
                    {
                        "text": build_sft_text(
                            domain=domain,
                            dcfg=dcfg,
                            title=title,
                            url=url,
                            chunk=chunk,
                        ),
                        "domain": domain,
                        "language": dcfg.get("language", "ko"),
                        "title": title,
                        "url": url,
                    }
                )

    with sft_file.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"wrote {len(examples)} SFT examples -> {sft_file}")

    if len(examples) == 0:
        raise RuntimeError(
            f"No SFT examples were created for domain={domain}. "
            f"Check raw file: {raw_file}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument(
        "--domain",
        required=True,
        choices=["korean_history", "llm_agent", "economics"],
    )
    ap.add_argument("--max-chars", type=int, default=3000)
    ap.add_argument("--overlap", type=int, default=300)
    args = ap.parse_args()

    prepare(
        config_path=args.config,
        domain=args.domain,
        max_chars=args.max_chars,
        overlap=args.overlap,
    )


if __name__ == "__main__":
    main()
