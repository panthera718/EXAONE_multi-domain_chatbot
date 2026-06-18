# EXAONE Multi-Domain Chatbot

EXAONE-3.5-2.4B-Instruct 기반의 multi-domain RAG + LoRA 챗봇 프로젝트입니다.

이 프로젝트는 다음 세 도메인에 대한 질문에 답변하는 것을 목표로 합니다.

1. **Korean history**

   * 사용 언어: 한국어
   * 예시 질문: `신라는 고구려와 백제를 포함한 삼국을 통일하였는가?`

2. **LLM and Agent**

   * 사용 언어: English
   * 예시 질문: `What is the Large Language Model?`

3. **Economics**

   * 사용 언어: English
   * 예시 질문: `Explain the demand curve.`

질문이 들어오면 router가 적절한 domain을 선택하고, 선택된 domain의 FAISS index에서 관련 문서를 검색한 뒤, 해당 domain의 LoRA adapter를 적용하여 답변을 생성합니다.

---

## 1. Project Overview

이 프로젝트는 다음 기능을 포함합니다.

* Web page crawling
* Raw document 저장
* SFT 데이터 생성
* FAISS 기반 RAG index 생성
* Domain-specific LoRA adapter 학습
* 질문 기반 domain routing
* 네 가지 inference mode 비교

  * Base only
  * LoRA only
  * RAG only
  * RAG + LoRA

최종적으로 이 프로젝트는 다음 구조를 검증합니다.

```text
Base model:
  EXAONE-3.5-2.4B-Instruct

Embedding model:
  multilingual-e5-small-ko-v2

Domains:
  korean_history
  llm_agent
  economics

Inference modes:
  base_only
  lora_only
  rag_only
  rag_lora
```

정성 평가 결과, 본 프로젝트의 테스트 질문에서는 대체로 다음 경향을 보였습니다.

```text
RAG + LoRA  ≥  RAG only  >  LoRA only  ≥  Base only
```

다만 이 부등식은 모든 질문에서 항상 성립한다는 뜻이 아니라, 본 프로젝트에서 사용한 예시 질문들에 대한 qualitative evaluation 결과입니다.

---

## 2. Directory Structure

GitHub에는 코드와 설정 파일만 포함합니다. Raw data, SFT data, FAISS index, LoRA adapter weight는 실행 과정에서 다시 생성합니다.

```text
domain_exaone_chatbot/
├── README.md
├── configs/
│   └── domains.yaml
├── data/
│   ├── images/
│   ├── raw/
│   └── sft/
├── outputs/
│   ├── adapters/
│   └── index/
├── pyproject.toml
├── requirements.txt
├── scripts/
└── src/
    └── domain_llm/
        ├── build_index.py
        ├── chat.py
        ├── chat_base.py
        ├── chat_modes.py
        ├── crawl_exact_urls.py
        ├── crawl_url_list.py
        ├── crawl_url_list_playwright.py
        ├── crawler.py
        ├── gradio_app.py
        ├── prepare_sft.py
        ├── router.py
        ├── train_lora.py
        └── utils.py
```

다음 파일과 디렉토리는 Git에 포함하지 않는 것을 권장합니다.

```text
data/raw/*.jsonl
data/sft/*.jsonl
outputs/index/*
outputs/adapters/*
.venv/
__pycache__/
*.safetensors
*.pt
*.bin
*.faiss
```

이 파일들은 용량이 크거나 실행 환경마다 다시 생성되는 산출물이기 때문입니다.

---

## 3. Requirements

개발 및 테스트 환경 예시는 다음과 같습니다.

```text
OS: Ubuntu / WSL
GPU: NVIDIA RTX 4050 Laptop GPU 6GB VRAM
RAM: 15GB
Python: 3.12
Base model: EXAONE-3.5-2.4B-Instruct
Embedding model: multilingual-e5-small-ko-v2
```

6GB VRAM 환경에서는 4-bit quantization과 LoRA/QLoRA 설정을 사용하는 것을 권장합니다.

---

## 4. Installation

먼저 repository를 clone합니다.

```bash
git clone https://github.com/panthera718/EXAONE_multi-domain_chatbot.git
cd EXAONE_multi-domain_chatbot
```

Python 가상환경을 생성하고 활성화합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

`PYTHONPATH`를 설정합니다.

```bash
export PYTHONPATH=$PWD/src
```

필요한 패키지를 설치합니다.

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

CUDA 환경에서 PyTorch가 제대로 설치되어 있지 않다면, 환경에 맞는 PyTorch를 별도로 설치해야 합니다. 예를 들어 CUDA 12.4 환경에서는 다음 명령어를 사용할 수 있습니다.

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Hugging Face model을 다운로드해야 하므로 필요한 경우 로그인합니다.

```bash
huggingface-cli login
```

---

## 5. Model Preparation

이 프로젝트는 로컬에 다운로드된 모델 경로를 사용합니다.

예시 경로:

```text
/root/MyFolder/LLM/private_llm_finetuning_project/models/EXAONE-3.5-2.4B-Instruct
/root/MyFolder/LLM/private_llm_finetuning_project/models/multilingual-e5-small-ko-v2
```

처음 사용하는 사람은 다음과 같이 모델을 다운로드할 수 있습니다.

```bash
mkdir -p ../models/EXAONE-3.5-2.4B-Instruct
mkdir -p ../models/multilingual-e5-small-ko-v2

huggingface-cli download LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct \
  --local-dir ../models/EXAONE-3.5-2.4B-Instruct
```

Embedding model도 Hugging Face에서 직접 받거나, `configs/domains.yaml`에 지정된 경로 또는 모델 이름을 사용할 수 있습니다.

`configs/domains.yaml` 안의 경로가 실제 로컬 경로와 일치해야 합니다.

예시:

```yaml
base_model: /root/MyFolder/LLM/private_llm_finetuning_project/models/EXAONE-3.5-2.4B-Instruct
embedding_model: /root/MyFolder/LLM/private_llm_finetuning_project/models/multilingual-e5-small-ko-v2
```

다른 컴퓨터에서 실행한다면 위 경로를 자신의 환경에 맞게 수정해야 합니다.

---

## 6. Configuration

핵심 설정 파일은 다음입니다.

```text
configs/domains.yaml
```

이 파일에는 다음 정보가 들어갑니다.

* Base model 경로
* Embedding model 경로
* 4-bit quantization 사용 여부
* Domain 목록
* 각 domain의 raw data 경로
* 각 domain의 SFT data 경로
* 각 domain의 FAISS index 경로
* 각 domain의 LoRA adapter 경로
* 각 domain의 router keyword
* 각 domain의 답변 언어

예시 domain 이름은 다음과 같습니다.

```text
korean_history
llm_agent
economics
```

---

## 7. Full Build Pipeline

처음 시작하는 사람은 다음 순서대로 실행하면 됩니다.

```bash
source .venv/bin/activate
export PYTHONPATH=$PWD/src
```

### 7.1 Economics domain

```bash
python -m domain_llm.crawl_exact_urls --config configs/domains.yaml --domain economics
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain economics
python -m domain_llm.build_index --config configs/domains.yaml --domain economics
python -m domain_llm.train_lora --config configs/domains.yaml --domain economics
```

생성되는 주요 파일:

```text
data/raw/economics.jsonl
data/sft/economics.jsonl
outputs/index/economics/index.faiss
outputs/index/economics/docs.json
outputs/adapters/economics/adapter_model.safetensors
```

### 7.2 LLM and Agent domain

```bash
python -m domain_llm.crawl_exact_urls --config configs/domains.yaml --domain llm_agent
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain llm_agent
python -m domain_llm.build_index --config configs/domains.yaml --domain llm_agent
python -m domain_llm.train_lora --config configs/domains.yaml --domain llm_agent
```

만약 ReadTheDocs 페이지에서 HTTP 429 rate limit 오류가 발생하면 Playwright crawler를 대신 사용할 수 있습니다.

```bash
python -m domain_llm.crawl_url_list_playwright \
  --config configs/domains.yaml \
  --domain llm_agent \
  --url-list configs/url_lists/llm_agent_urls.txt \
  --delay-sec 5 \
  --timeout-ms 90000
```

그 후 다시 아래 과정을 실행합니다.

```bash
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain llm_agent
python -m domain_llm.build_index --config configs/domains.yaml --domain llm_agent
python -m domain_llm.train_lora --config configs/domains.yaml --domain llm_agent
```

### 7.3 Korean history domain

```bash
python -m domain_llm.crawl_exact_urls --config configs/domains.yaml --domain korean_history
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain korean_history
python -m domain_llm.build_index --config configs/domains.yaml --domain korean_history
python -m domain_llm.train_lora --config configs/domains.yaml --domain korean_history
```

생성되는 주요 파일:

```text
data/raw/korean_history.jsonl
data/sft/korean_history.jsonl
outputs/index/korean_history/index.faiss
outputs/index/korean_history/docs.json
outputs/adapters/korean_history/adapter_model.safetensors
```

---

## 8. Recommended Build Script

반복 실행을 위해 다음과 같은 script를 만들 수 있습니다.

```bash
mkdir -p scripts
nano scripts/rebuild_all.sh
```

내용:

```bash
#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
export PYTHONPATH=$PWD/src

# economics
python -m domain_llm.crawl_exact_urls --config configs/domains.yaml --domain economics
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain economics
python -m domain_llm.build_index --config configs/domains.yaml --domain economics
python -m domain_llm.train_lora --config configs/domains.yaml --domain economics

# llm_agent
python -m domain_llm.crawl_exact_urls --config configs/domains.yaml --domain llm_agent
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain llm_agent
python -m domain_llm.build_index --config configs/domains.yaml --domain llm_agent
python -m domain_llm.train_lora --config configs/domains.yaml --domain llm_agent

# korean_history
python -m domain_llm.crawl_exact_urls --config configs/domains.yaml --domain korean_history
python -m domain_llm.prepare_sft --config configs/domains.yaml --domain korean_history
python -m domain_llm.build_index --config configs/domains.yaml --domain korean_history
python -m domain_llm.train_lora --config configs/domains.yaml --domain korean_history
```

실행 권한을 부여합니다.

```bash
chmod +x scripts/rebuild_all.sh
```

실행:

```bash
./scripts/rebuild_all.sh
```

주의: 이 script는 raw data, index, adapter를 새로 생성하는 용도입니다. 이미 결과물이 있고 단순히 챗봇만 실행하려는 경우에는 실행할 필요가 없습니다.

---

## 9. Running the Chatbot

이 프로젝트는 여러 inference mode를 지원합니다.

### 9.1 RAG + LoRA mode

가장 권장하는 기본 mode입니다.

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora
```

또는 검색 문서 수를 명시할 수 있습니다.

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora --top-k 3
```

주의: `--top-k`를 너무 크게 하면 prompt가 길어지고, GPU memory 사용량이 증가할 수 있습니다. 6GB VRAM 환경에서는 `--top-k 3` 정도가 안정적입니다.

### 9.2 RAG only mode

LoRA adapter를 사용하지 않고 RAG만 사용합니다.

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_only
```

또는:

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_only --top-k 3
```

### 9.3 LoRA only mode

RAG 검색 없이 domain-specific LoRA adapter만 사용합니다.

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode lora_only
```

이 mode는 FAISS index를 사용하지 않습니다.
따라서 답변은 base model과 LoRA adapter가 학습한 내용에 의존합니다.

### 9.4 Base only mode

RAG와 LoRA를 모두 사용하지 않고, 원래 EXAONE-3.5-2.4B-Instruct 모델만 사용합니다.

```bash
python -m domain_llm.chat_base --config configs/domains.yaml
```

이 mode는 최종 성능 비교용입니다.

---

## 10. Inference Mode Comparison

이 프로젝트는 네 가지 inference mode를 비교할 수 있습니다.

| Mode       | RAG | LoRA | 실행 파일                            | 설명                         |
| ---------- | --: | ---: | -------------------------------- | -------------------------- |
| Base only  |  No |   No | `chat_base.py`                   | 원래 base model만 사용          |
| LoRA only  |  No |  Yes | `chat_modes.py --mode lora_only` | domain-specific LoRA만 사용   |
| RAG only   | Yes |   No | `chat_modes.py --mode rag_only`  | 검색 문서만 사용                  |
| RAG + LoRA | Yes |  Yes | `chat_modes.py --mode rag_lora`  | 검색 문서와 LoRA adapter를 함께 사용 |

테스트 질문 예시는 다음과 같습니다.

```text
신라는 고구려와 백제를 포함한 삼국을 통일하였는가?
삼국통일로 인해 신라로 유입된 고구려인의 수는 얼마인가?
What is the Large Language Model?
Explain the demand curve.
```

정성 평가 결과, 본 프로젝트의 예시 질문들에서는 대체로 다음 경향이 나타났습니다.

```text
RAG + LoRA  ≥  RAG only  >  LoRA only  ≥  Base only
```

특히 한국사와 같이 세부 사실이 중요한 질문에서는 base-only model이 부정확한 연도나 사건을 생성할 수 있었습니다. RAG를 사용하는 mode는 domain document를 검색하여 답변에 반영하므로 factual grounding 측면에서 유리했습니다.

---

## 11. How It Works

### 11.1 Crawling

`crawl_exact_urls.py`는 `configs/domains.yaml`에 정의된 URL을 방문하여 HTML page에서 본문 text를 추출합니다.

결과는 다음 위치에 저장됩니다.

```text
data/raw/{domain}.jsonl
```

예:

```text
data/raw/korean_history.jsonl
data/raw/llm_agent.jsonl
data/raw/economics.jsonl
```

각 줄은 하나의 page 또는 document record입니다.

### 11.2 SFT Data Preparation

`prepare_sft.py`는 raw document를 LoRA 학습용 SFT text로 변환합니다.

결과는 다음 위치에 저장됩니다.

```text
data/sft/{domain}.jsonl
```

예:

```text
data/sft/korean_history.jsonl
data/sft/llm_agent.jsonl
data/sft/economics.jsonl
```

현재 SFT 데이터는 domain text를 기반으로 한 lightweight instruction tuning 용도입니다. 완전한 QA-style SFT dataset은 아니므로, LoRA는 주로 domain adaptation과 답변 스타일 조정 역할을 합니다.

### 11.3 RAG Index Building

`build_index.py`는 raw document를 chunk로 나누고, embedding model을 사용해 vector embedding을 만든 뒤 FAISS index를 생성합니다.

결과는 다음 위치에 저장됩니다.

```text
outputs/index/{domain}/index.faiss
outputs/index/{domain}/docs.json
```

검색 시에는 query를 embedding한 뒤 FAISS에서 가까운 chunk를 찾습니다.

### 11.4 LoRA Training

`train_lora.py`는 base model 위에 domain-specific LoRA adapter를 학습합니다.

결과는 다음 위치에 저장됩니다.

```text
outputs/adapters/{domain}/adapter_model.safetensors
outputs/adapters/{domain}/adapter_config.json
```

각 domain은 별도 adapter를 가집니다.

```text
outputs/adapters/korean_history
outputs/adapters/llm_agent
outputs/adapters/economics
```

### 11.5 Domain Routing

사용자가 질문을 입력하면 router가 질문을 분석하여 다음 domain 중 하나를 선택합니다.

```text
korean_history
llm_agent
economics
```

RAG mode에서는 각 domain의 FAISS index에서 top score를 계산하고, keyword score를 함께 고려하여 가장 적절한 domain을 선택합니다.

LoRA-only mode에서는 RAG를 사용하지 않으므로 keyword 기반 routing을 사용합니다.

### 11.6 Answer Generation

선택된 domain에 따라 다음 단계로 답변이 생성됩니다.

```text
1. 질문 입력
2. domain router가 domain 선택
3. RAG mode라면 해당 domain index에서 관련 문서 검색
4. LoRA mode라면 해당 domain adapter 선택
5. prompt 구성
6. EXAONE-3.5-2.4B-Instruct가 답변 생성
```

RAG + LoRA mode에서는 검색된 문서 context와 domain-specific LoRA adapter를 함께 사용합니다.

---

## 12. Useful Commands

### Base only

```bash
python -m domain_llm.chat_base --config configs/domains.yaml
```

### LoRA only

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode lora_only
```

### RAG only

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_only
```

### RAG + LoRA

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora
```

### Debug router

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora --debug-router
```

### Debug RAG retrieval

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora --debug-rag
```

### Force a specific domain

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora --domain korean_history
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora --domain llm_agent
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora --domain economics
```

---

## 13. Important Notes

### 13.1 Generated files are not committed

이 repository는 raw data, SFT data, FAISS index, LoRA adapter weight를 포함하지 않습니다.

따라서 처음 clone한 사용자는 반드시 다음을 직접 생성해야 합니다.

```text
data/raw/*.jsonl
data/sft/*.jsonl
outputs/index/*
outputs/adapters/*
```

### 13.2 Local model paths must be edited

`configs/domains.yaml`에 들어 있는 model path는 사용자의 로컬 환경에 맞게 수정해야 합니다.

예:

```yaml
base_model: /your/local/path/EXAONE-3.5-2.4B-Instruct
embedding_model: /your/local/path/multilingual-e5-small-ko-v2
```

### 13.3 `llm_agent` crawling may fail with HTTP 429

ReadTheDocs page는 짧은 시간 안에 반복 접근하면 HTTP 429 rate limit 오류를 낼 수 있습니다.
이 경우 다음 중 하나를 사용하십시오.

1. 잠시 기다린 뒤 다시 실행
2. Playwright crawler 사용
3. URL list 기반 crawler 사용
4. 이미 수집한 raw JSONL을 사용

Playwright 예시:

```bash
python -m domain_llm.crawl_url_list_playwright \
  --config configs/domains.yaml \
  --domain llm_agent \
  --url-list configs/url_lists/llm_agent_urls.txt \
  --delay-sec 5 \
  --timeout-ms 90000
```

### 13.4 `--top-k` should not be too large

`--top-k`는 RAG에서 prompt에 넣을 검색 chunk 수를 의미합니다.

```bash
--top-k 3
```

은 검색 결과 3개를 사용합니다.

```bash
--top-k 5
```

는 검색 결과 5개를 사용합니다.

검색 chunk를 많이 넣으면 근거가 늘어날 수 있지만, 관련 없는 chunk도 같이 들어가 답변이 오히려 나빠질 수 있습니다. 또한 prompt가 길어져 VRAM 사용량이 증가할 수 있습니다.

6GB VRAM 환경에서는 `--top-k 3`을 기본으로 권장합니다.

### 13.5 RAG + LoRA is not always strictly better

정성 평가에서는 RAG + LoRA가 전반적으로 가장 좋은 결과를 보였지만, 모든 질문에서 항상 최고라고 보장할 수는 없습니다.

일반 개념 질문은 base model만으로도 충분히 답할 수 있습니다.
반대로 세부 사실, 수치, 특정 문서 기반 질문은 RAG가 있는 mode가 더 유리합니다.

### 13.6 LoRA adapter quality depends on SFT data

현재 SFT 데이터는 자동 생성된 lightweight SFT 데이터입니다.
더 좋은 LoRA 품질을 원한다면 domain별 QA-style SFT dataset을 수동 또는 반자동으로 만드는 것이 좋습니다.

예시 QA-style record:

```json
{
  "question": "Explain the demand curve.",
  "context": "The demand curve shows the quantity demanded at each price...",
  "answer": "The demand curve shows the quantity consumers are willing and able to buy at each price, holding other factors constant."
}
```

### 13.7 This is a study/portfolio project

이 프로젝트는 production chatbot이 아니라 개인 학습 및 포트폴리오 목적의 예제입니다.

따라서 다음 한계가 있습니다.

* 답변이 항상 정확하지 않을 수 있음
* 수치형 질문에서는 수동 검증 필요
* 웹페이지 구조가 바뀌면 crawler가 실패할 수 있음
* URL 접근 제한 또는 rate limit이 발생할 수 있음
* LoRA adapter가 항상 답변 품질을 개선하지는 않음

---

## 14. Troubleshooting

### Problem: `No RAG index found`

아직 `build_index.py`를 실행하지 않은 상태입니다.

해결:

```bash
python -m domain_llm.build_index --config configs/domains.yaml --domain economics
python -m domain_llm.build_index --config configs/domains.yaml --domain llm_agent
python -m domain_llm.build_index --config configs/domains.yaml --domain korean_history
```

### Problem: `no LoRA adapter for domain`

아직 `train_lora.py`를 실행하지 않았거나, adapter path가 잘못되었습니다.

해결:

```bash
python -m domain_llm.train_lora --config configs/domains.yaml --domain economics
python -m domain_llm.train_lora --config configs/domains.yaml --domain llm_agent
python -m domain_llm.train_lora --config configs/domains.yaml --domain korean_history
```

### Problem: CUDA out of memory

해결 방법:

1. `--top-k`를 줄입니다.
2. `configs/domains.yaml`에서 `max_input_tokens`를 줄입니다.
3. LoRA 학습 시 `max_length`, `lora_r`, batch size를 줄입니다.
4. 다른 GPU process를 종료합니다.

권장:

```text
top-k: 3
per_device_train_batch_size: 1
lora_r: 4 or 8
max_length: 512 or 768
```

### Problem: HTTP 429 while crawling

웹사이트에서 crawler 접근을 rate limit한 것입니다.

해결:

```bash
python -m domain_llm.crawl_url_list_playwright \
  --config configs/domains.yaml \
  --domain llm_agent \
  --url-list configs/url_lists/llm_agent_urls.txt \
  --delay-sec 5 \
  --timeout-ms 90000
```

또는 잠시 기다린 뒤 다시 시도하십시오.

### Problem: The answer is worse with larger `top-k`

정상적으로 발생할 수 있습니다.
`top-k`가 커지면 관련 없는 chunk가 prompt에 포함되어 답변 품질이 떨어질 수 있습니다.

해결:

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora --top-k 3
```

### Problem: Base model gives wrong historical facts

Base model은 검색 자료 없이 자체 parametric knowledge만 사용하므로 hallucination이 발생할 수 있습니다.
역사 세부사항이나 수치 질문은 RAG mode를 사용하는 것이 좋습니다.

```bash
python -m domain_llm.chat_modes --config configs/domains.yaml --mode rag_lora
```

---

## 15. Example Questions

```text
신라는 고구려와 백제를 포함한 삼국을 통일하였는가?
삼국통일로 인해 신라로 유입된 고구려인의 수는 얼마인가?
What is the Large Language Model?
Explain the demand curve.
What is retrieval augmented generation?
What is price elasticity of demand?
```

---

## 16. License and Data Use

이 프로젝트는 개인 학습 및 포트폴리오 목적의 예제입니다.

웹페이지를 수집하여 사용할 때는 각 웹사이트의 저작권, 이용약관, robots.txt 정책을 확인하고 준수해야 합니다.
수집된 raw data와 학습된 adapter weight는 repository에 포함하지 않습니다.
