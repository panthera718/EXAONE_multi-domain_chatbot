# Domain EXAONE Chatbot

한국사, LLM과 Agent, 미시경제학 자료를 수집하고, 도메인별 LoRA adapter를 학습한 뒤, 질문이 들어오면 router가 도메인을 선택하여 RAG + LoRA로 답변하는 예제 프로젝트입니다.

## 권장 설계

- 학습: `LGAI-EXAONE/EXAONE-Deep-2.4B` + QLoRA + 도메인별 adapter 3개
- 추론: 같은 2.4B base + adapter 선택 + RAG
- AWQ 모델: 빠른 추론/배포용 후보. 이 프로젝트의 기본 파인튜닝 경로에는 사용하지 않습니다.

## 설치

```bash
sudo apt-get update
sudo apt-get install -y git python3-venv build-essential
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Hugging Face 로그인이 필요할 수 있습니다.

```bash
huggingface-cli login
```

## 실행 순서

```bash
# 1. 웹 자료 수집
python -m domain_llm.crawler --config configs/domains.yaml --domain korean_history
python -m domain_llm.crawler --config configs/domains.yaml --domain llm_agent
python -m domain_llm.crawler --config configs/domains.yaml --domain microeconomics

# 2. SFT 데이터 생성
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain korean_history
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain llm_agent
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain microeconomics

# 3. 도메인별 LoRA 학습
python -m domain_llm.train_lora --config configs/domains.yaml --domain korean_history
python -m domain_llm.train_lora --config configs/domains.yaml --domain llm_agent
python -m domain_llm.train_lora --config configs/domains.yaml --domain microeconomics

# 4. RAG 인덱스 생성
python -m domain_llm.build_index --config configs/domains.yaml --domain korean_history
python -m domain_llm.build_index --config configs/domains.yaml --domain llm_agent
python -m domain_llm.build_index --config configs/domains.yaml --domain microeconomics

# 5. CLI 챗봇
python -m domain_llm.chat --config configs/domains.yaml

# 6. Gradio 웹 UI
python -m domain_llm.gradio_app --config configs/domains.yaml
```

## 주의

웹페이지의 저작권, 이용약관, robots.txt 정책을 확인하고 준수해야 합니다. 이 코드는 개인 학습/포트폴리오 용도의 최소 예제입니다.
