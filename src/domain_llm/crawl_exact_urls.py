from __future__ import annotations

import argparse
import json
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


def clean_text(text: str) -> str:
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def clean_korean_history_text(text: str) -> str:
    """
    우리역사넷 신편 한국사 페이지에서 사이트 메뉴, 전체 권 목록, 버튼,
    저작권 문구, 이미지 설명 등을 제거한다.
    """
    raw_lines = [line.strip() for line in text.splitlines()]
    raw_lines = [line for line in raw_lines if line]

    drop_exact = {
        "소개",
        "사이트 소개",
        "자료별 소개",
        "이용안내",
        "공지사항",
        "오류신고",
        "ENG",
        "신편 한국사",
        ">",
        "총설",
        "고대",
        "고려",
        "고려 시대",
        "조선",
        "조선 시대",
        "근대",
        "이전",
        "다음",
        "상위",
        "확대",
        "축소",
        "목차",
        "PDF",
        "인쇄",
        "저작권 정책",
        "데이터 개방",
        "개인정보 처리방침",
        "이미지 이용 안내",
    }

    drop_contains = [
        "COPYRIGHT ©",
        "국사편찬위원회",
        "13809 경기도",
        "ALL RIGHT RESERVED",
    ]

    cleaned = []

    for line in raw_lines:
        if line in drop_exact:
            continue

        if any(x in line for x in drop_contains):
            continue

        # 01권 한국사의 전개, 09권 통일신라, 52권 대한민국의 성립 등 전체 권 목록 제거
        if re.match(r"^\d{2}권\s+", line):
            continue

        # 이미지 설명 제거
        if line.startswith("[그림 ") or line.startswith("[IMAGES]"):
            continue

        if line.startswith("- alt:") or line.startswith("대체텍스트:"):
            continue

        # 너무 짧고 의미 없는 breadcrumb 조각 제거
        if line in {"시대", "개요"}:
            continue

        cleaned.append(line)

    text = "\n".join(cleaned)

    # 실제 본문이 시작되기 전의 긴 목차를 줄인다.
    # 우리역사넷 본문은 보통 전각 공백 제거 후에도 긴 서술형 문장으로 시작한다.
    # 아래 marker 중 하나가 있으면 그 앞의 과도한 navigation/목차를 잘라낸다.
    start_markers = [
        "통일신라는",
        "신라는",
        "7세기",
        "백제",
        "고구려",
        "삼국통일",
        "나당",
        "문무왕",
        "무열왕",
        "당의",
        "대당전쟁",
        "민족융합",
        "비록 국토와 인구는",
        "통일의 주체적",
    ]

    earliest = None
    for marker in start_markers:
        pos = text.find(marker)
        if pos != -1:
            if earliest is None or pos < earliest:
                earliest = pos

    # 단, 너무 앞에서 marker가 잡힌 경우는 그대로 두고,
    # navigation/목차가 길게 있는 경우에만 앞부분 제거
    if earliest is not None and earliest > 300:
        text = text[earliest:]

    # 남아 있는 과도한 연속 공백 정리
    text = re.sub(r"\n{3,}", "\n\n", text)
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


def make_session() -> requests.Session:
    session = requests.Session()

    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
            "Connection": "keep-alive",
        }
    )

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


def choose_main_content(soup: BeautifulSoup):
    selectors = [
        "div.document",
        "div.body",
        "article",
        "main",
        "div.entry-content",
        "div.post-content",
        "div.site-content",
        "body",
    ]

    for selector in selectors:
        found = soup.select_one(selector)
        if found is not None:
            return found

    return soup


def extract_page(url: str, html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()

    title_tag = soup.find("h1") or soup.find("title")
    title = clean_text(title_tag.get_text(" ", strip=True)) if title_tag else url

    main = choose_main_content(soup)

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

    if "contents.history.go.kr" in url:
        text = clean_korean_history_text(text)

    if tables:
        text += "\n\n[TABLES]\n" + "\n\n".join(tables)

    if images and "contents.history.go.kr" not in url:
        image_lines = [
            f"- alt: {img.get('alt', '')}, src: {img.get('src', '')}"
            for img in images
        ]
        text += "\n\n[IMAGES]\n" + "\n".join(image_lines)

    return {
        "url": url,
        "title": title,
        "text": text,
        "tables": tables,
        "images": images,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/domains.yaml")
    ap.add_argument(
        "--domain",
        required=True,
        choices=["korean_history", "llm_agent", "economics"],
    )
    ap.add_argument("--delay-sec", type=float, default=1.5)
    ap.add_argument("--timeout-sec", type=int, default=30)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["domains"][args.domain]

    urls = dcfg.get("seed_urls", [])
    if not urls:
        raise RuntimeError(f"No seed_urls found for domain: {args.domain}")

    out_file = Path(dcfg["raw_jsonl"])
    ensure_dir(out_file.parent)

    session = make_session()
    pages = []

    for url in tqdm(urls, desc=f"crawl-exact:{args.domain}"):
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
