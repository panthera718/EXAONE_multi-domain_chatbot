from __future__ import annotations

from typing import Dict, Tuple

KEYWORDS = {
    "korean_history": ["한국사", "신라", "고구려", "백제", "조선", "고려", "삼국", "통일", "왕", "전쟁", "역사"],
    "llm_agent": ["LLM", "Agent", "에이전트", "랭체인", "RAG", "파인튜닝", "LoRA", "프롬프트", "모델", "토큰"],
    "economics": ["미시경제", "수요", "공급", "탄력성", "효용", "소비자", "생산자", "시장", "독점", "비용", "한계"],
}


def route(question: str) -> Tuple[str, Dict[str, int]]:
    q = question.lower()
    scores: Dict[str, int] = {}
    for domain, kws in KEYWORDS.items():
        score = 0
        for kw in kws:
            if kw.lower() in q:
                score += 1
        scores[domain] = score
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        # 기본값: 모든 분야 중 검색 점수가 가장 높은 곳을 나중에 RAG에서 재판단할 수 있지만,
        # 현재는 한국어 일반 지식 질문에 가장 보수적인 한국사로 두지 않고 LLM/Agent로 둡니다.
        best = "llm_agent"
    return best, scores
