from __future__ import annotations

import argparse
import hashlib
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Set
from urllib.parse import urljoin, urlparse, urldefrag

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from .utils import clean_text, ensure_dir, load_config, safe_filename, write_jsonl

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def allowed_url(url: str, domain_cfg: Dict[str, Any]) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.netloc.lower()
    if not any(host.endswith(d.lower()) for d in domain_cfg.get("allowed_domains", [])):
        return False
    includes = domain_cfg.get("include_url_regex") or []
    excludes = domain_cfg.get("exclude_url_regex") or []
    if includes and not any(re.search(p, url) for p in includes):
        return False
    if excludes and any(re.search(p, url) for p in excludes):
        return False
    return True


def normalize_url(url: str) -> str:
    url, _frag = urldefrag(url)
    return url.rstrip("/")


def table_texts(html: str) -> List[str]:
    out: List[str] = []
    try:
        tables = pd.read_html(html)
    except Exception:
        return out
    for i, df in enumerate(tables):
        if df.empty:
            continue
        out.append(f"[표 {i+1}]\n" + df.to_markdown(index=False))
    return out


def image_texts(soup: BeautifulSoup, base_url: str, image_dir: Path, ocr: bool = False) -> List[str]:
    texts: List[str] = []
    image_dir.mkdir(parents=True, exist_ok=True)

    ocr_func = None
    if ocr:
        try:
            import pytesseract
            from PIL import Image
            ocr_func = (pytesseract, Image)
        except Exception:
            ocr_func = None

    for idx, img in enumerate(soup.find_all("img")):
        src = img.get("src")
        if not src:
            continue
        img_url = urljoin(base_url, src)
        alt = clean_text(img.get("alt") or img.get("title") or "")
        caption = ""
        fig = img.find_parent("figure")
        if fig:
            cap = fig.find("figcaption")
            if cap:
                caption = clean_text(cap.get_text(" "))
        line = f"[그림 {idx+1}] URL: {img_url}"
        if alt:
            line += f"\n대체텍스트: {alt}"
        if caption:
            line += f"\n캡션: {caption}"

        # Optional OCR. This is intentionally conservative and failure-tolerant.
        if ocr_func is not None:
            try:
                ext = Path(urlparse(img_url).path).suffix or ".png"
                name = hashlib.sha1(img_url.encode()).hexdigest()[:16] + ext
                path = image_dir / name
                if not path.exists():
                    r = requests.get(img_url, timeout=15)
                    r.raise_for_status()
                    path.write_bytes(r.content)
                pytesseract, Image = ocr_func
                ocr_text = clean_text(pytesseract.image_to_string(Image.open(path), lang="kor+eng"))
                if ocr_text:
                    line += f"\nOCR: {ocr_text}"
            except Exception:
                pass
        texts.append(line)
    return texts


def extract_page(url: str, html: str, crawl_cfg: Dict[str, Any]) -> Dict[str, Any]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    title = clean_text((soup.title.get_text(" ") if soup.title else "") or "")
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = clean_text(main.get_text("\n"))

    extras: List[str] = []
    if crawl_cfg.get("extract_tables", True):
        extras.extend(table_texts(html))
    if crawl_cfg.get("extract_images", True):
        extras.extend(
            image_texts(
                soup,
                url,
                Path(crawl_cfg.get("image_dir", "data/images")),
                ocr=bool(crawl_cfg.get("ocr_images", False)),
            )
        )
    full_text = clean_text("\n\n".join([text] + extras))
    return {"url": url, "title": title or safe_filename(url), "text": full_text}


def crawl(config_path: str, domain: str) -> None:
    cfg = load_config(config_path)
    domain_cfg = cfg["domains"][domain]
    crawl_cfg = {**cfg.get("default_crawl", {}), **domain_cfg}

    max_pages = int(crawl_cfg.get("max_pages", 20))
    delay = float(crawl_cfg.get("delay_sec", 1.0))
    timeout = int(crawl_cfg.get("timeout_sec", 20))
    #headers = {"User-Agent": crawl_cfg.get("user_agent", "domain-exaone-chatbot/0.1")}
    ### headers start ###
    headers = {
        "User-Agent": crawl_cfg.get(
            "user_agent",
            "Mozilla/5.0 (X11; Linux x86_64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
        "Connection": "keep-alive",
        "Referer": "https://contents.history.go.kr/",
    }

    session = requests.Session()
    session.headers.update(headers)

    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    ### headers end ###

    queue = deque(normalize_url(u) for u in domain_cfg["start_urls"])
    seen: Set[str] = set()
    rows: List[Dict[str, Any]] = []

    pbar = tqdm(total=max_pages, desc=f"crawl:{domain}")
    while queue and len(rows) < max_pages:
        url = normalize_url(queue.popleft())
        if url in seen or not allowed_url(url, domain_cfg):
            continue
        seen.add(url)
        try:
            #resp = requests.get(url, headers=headers, timeout=timeout)
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            if "text/html" not in ctype and "html" not in ctype:
                continue
            html = resp.text
            page = extract_page(url, html, crawl_cfg)
            if len(page["text"]) > 200:
                rows.append(page)
                pbar.update(1)

            soup = BeautifulSoup(html, "lxml")
            for a in soup.find_all("a", href=True):
                nxt = normalize_url(urljoin(url, a["href"]))
                if nxt not in seen and allowed_url(nxt, domain_cfg):
                    queue.append(nxt)
            time.sleep(delay)
        except Exception as e:
            print(f"[WARN] skip {url}: {e}")
    pbar.close()

    out = domain_cfg["raw_jsonl"]
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} pages -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument("--domain", required=True, choices=["korean_history", "llm_agent", "economics"])
    args = ap.parse_args()
    crawl(args.config, args.domain)


if __name__ == "__main__":
    main()
