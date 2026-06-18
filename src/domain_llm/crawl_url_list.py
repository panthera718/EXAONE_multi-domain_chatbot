from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from .utils import ensure_dir, load_config


def make_session() -> requests.Session:
    session = requests.Session()

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
        "Connection": "keep-alive",
        "Referer": "https://wikidocs.net/",
    }

    # 본인 브라우저에서 합법적으로 접근 가능한 페이지인데 cookie가 필요한 경우에만 사용하십시오.
    # 사용하지 않으면 비워 두면 됩니다.
    cookie = os.environ.get("WIKIDOCS_COOKIE", "").strip()
    if cookie:
        headers["Cookie"] = cookie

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

    return session


def clean_text(text: str) -> str:
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def table_to_markdown(table) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [
            clean_text(cell.get_text(" ", strip=True))
            for cell in tr.find_all(["th", "td"])
        ]
        if cells:
            rows.append(cells)

    if not rows:
        return ""

    max_cols = max(len(r) for r in rows)
    rows = [r + [""] * (max_cols - len(r)) for r in rows]

    header = rows[0]
    sep = ["---"] * max_cols
    body = rows[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]

    for r in body:
        lines.append("| " + " | ".join(r) + " |")

    return "\n".join(lines)


def extract_page(url: str, html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    title_tag = soup.find("h1") or soup.find("title")
    title = clean_text(title_tag.get_text(" ", strip=True)) if title_tag else url

    # Wikidocs 본문 후보. 사이트 구조가 바뀌어도 최대한 robust하게 fallback.
    candidates = []
    for selector in [
        "div#page-content",
        "div.page-content",
        "div.wiki-content",
        "article",
        "main",
        "body",
    ]:
        found = soup.select_one(selector)
        if found is not None:
            candidates.append(found)

    main = candidates[0] if candidates else soup

    tables = []
    for table in main.find_all("table"):
        md = table_to_markdown(table)
        if md:
            tables.append(md)

    images = []
    for img in main.find_all("img"):
        alt = clean_text(img.get("alt", ""))
        src = img.get("src", "")
        if src:
            src = urljoin(url, src)
        if alt or src:
            images.append({"alt": alt, "src": src})

    text = clean_text(main.get_text("\n", strip=True))

    if tables:
        text += "\n\n[표]\n" + "\n\n".join(tables)

    if images:
        image_lines = []
        for img in images:
            image_lines.append(f"- alt: {img.get('alt','')}, src: {img.get('src','')}")
        text += "\n\n[이미지]\n" + "\n".join(image_lines)

    return {
        "url": url,
        "title": title,
        "text": text,
        "tables": tables,
        "images": images,
    }


def read_urls(path: Path) -> list[str]:
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    return urls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument("--domain", required=True, choices=["llm_agent", "economics"])
    ap.add_argument("--url-list", required=True)
    ap.add_argument("--delay-sec", type=float, default=1.5)
    ap.add_argument("--timeout-sec", type=int, default=30)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["domains"][args.domain]

    out_file = Path(dcfg["raw_jsonl"])
    ensure_dir(out_file.parent)

    url_list = Path(args.url_list)
    urls = read_urls(url_list)

    if not urls:
        raise RuntimeError(f"No URLs in {url_list}")

    session = make_session()
    pages = []

    for url in tqdm(urls, desc=f"crawl-url-list:{args.domain}"):
        try:
            resp = session.get(url, timeout=args.timeout_sec)
            resp.raise_for_status()
            page = extract_page(url, resp.text)

            if len(page["text"]) < 100:
                print(f"[WARN] too short text, skip: {url}")
                continue

            pages.append(page)

        except Exception as e:
            print(f"[WARN] skip {url}: {e}")

        time.sleep(args.delay_sec)

    with out_file.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")

    print(f"wrote {len(pages)} pages -> {out_file}")


if __name__ == "__main__":
    main()
