# ReAct Agent Demo (siliconflow)

Minimal local agent loop with OpenAI-compatible endpoint.

## 1) Create venv

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2) Install deps

```powershell
pip install -r requirements.txt
```

## 3) Set env vars

```powershell
$env:SILICONFLOW_API_KEY="your_api_key"
$env:SILICONFLOW_BASE_URL="https://api.siliconflow.cn/v1"
$env:SILICONFLOW_MODEL="Pro/Qwen/Qwen2.5-7B-Instruct"
```

## 4) Run

```powershell
python agent_entry.py
```

## Files

- `agent_entry.py`: entry point and ReAct loop
- `requirements.txt`: dependencies
- `.env.example`: env var template
