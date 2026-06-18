from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from tqdm import tqdm

from .utils import ensure_dir, load_config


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
            image_lines.append(
                f"- alt: {img.get('alt', '')}, src: {img.get('src', '')}"
            )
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


def parse_cookie_header(cookie_header: str) -> list[dict]:
    cookies = []

    for part in cookie_header.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue

        name, value = part.split("=", 1)
        name = name.strip()
        value = value.strip()

        if not name:
            continue

        cookies.append(
            {
                "name": name,
                "value": value,
                "domain": "wikidocs.net",
                "path": "/",
            }
        )

    return cookies


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument("--domain", required=True, choices=["llm_agent", "economics"])
    ap.add_argument("--url-list", required=True)
    ap.add_argument("--delay-sec", type=float, default=2.0)
    ap.add_argument("--timeout-ms", type=int, default=60000)
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["domains"][args.domain]

    out_file = Path(dcfg["raw_jsonl"])
    ensure_dir(out_file.parent)

    url_list = Path(args.url_list)
    urls = read_urls(url_list)

    if not urls:
        raise RuntimeError(f"No URLs in {url_list}")

    pages = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=not args.headed,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
            ],
        )

        context = browser.new_context(
            locale="ko-KR",
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )

        cookie_header = os.environ.get("WIKIDOCS_COOKIE", "").strip()
        if cookie_header:
            cookies = parse_cookie_header(cookie_header)
            if cookies:
                context.add_cookies(cookies)
                print(f"[INFO] loaded {len(cookies)} cookies for wikidocs.net")

        page = context.new_page()

        for url in tqdm(urls, desc=f"playwright-crawl:{args.domain}"):
            try:
                response = page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=args.timeout_ms,
                )

                status = response.status if response is not None else None

                # JS나 lazy content를 조금 기다린다.
                page.wait_for_timeout(1500)

                html = page.content()
                body_text = page.locator("body").inner_text(timeout=10000)

                if status == 403 or "403 Forbidden" in body_text:
                    print(f"[WARN] 403 forbidden, skip: {url}")
                    continue

                parsed = extract_page(url, html)

                if len(parsed["text"]) < 100:
                    print(f"[WARN] too short text, skip: {url}")
                    continue

                pages.append(parsed)

            except Exception as e:
                print(f"[WARN] skip {url}: {e}")

            time.sleep(args.delay_sec)

        context.close()
        browser.close()

    with out_file.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")

    print(f"wrote {len(pages)} pages -> {out_file}")


if __name__ == "__main__":
    main()
