# How to Run BFSI Deterministic Audit Studio (Manual & New Machine Guide)

This guide explains:
1. How to run the project **manually on your current PC**.
2. **What happens** when you clone this repository onto a **different system**.
3. Step-by-step instructions to set up and run it on **any new machine** (with or without a GPU / local LLM).

---

## Part 1 — Running Manually on Your Current Windows PC

### Option A: One-Command PowerShell Launcher (Fastest)
Open PowerShell, navigate to the project folder, and run:

```powershell
cd "c:\Users\Windows 11 Pro\Pictures\COGNIOR\BFSI_Deterministic_Audit_Engine"
.\run_bfsi_studio.ps1
```

This automatically:
1. Checks if `llama-server.exe` is already running on `http://127.0.0.1:8081` (and starts it in the background if not).
2. Starts the FastAPI Web UI on `http://127.0.0.1:8000`.
3. Open **`http://127.0.0.1:8000`** in your browser.

---

### Option B: Manual Two-Terminal Startup (Full Control & Live Logs)

If you want to see live server logs in two separate terminals:

#### Terminal 1 — Start `llama-server` (`Ministral-3-14B` + Vision `mmproj`)
```powershell
& "C:\Users\Windows 11 Pro\llama.cpp\llama-server.exe" `
  -m "c:\Users\Windows 11 Pro\Pictures\COGNIOR\ministral3_14b_reasoning_gguf\Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf" `
  --mmproj "c:\Users\Windows 11 Pro\Pictures\COGNIOR\ministral3_14b_reasoning_gguf\Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf" `
  --jinja `
  --chat-template-file "c:\Users\Windows 11 Pro\Pictures\COGNIOR\ministral3_14b_reasoning_gguf\chat_template.jinja" `
  --host 127.0.0.1 `
  --port 8081 `
  --ctx-size 8192 `
  --fit on -fa on -ctk q8_0 -ctv q8_0
```

#### Terminal 2 — Start the FastAPI Web Studio
```powershell
cd "c:\Users\Windows 11 Pro\Pictures\COGNIOR\BFSI_Deterministic_Audit_Engine"
py -3.12 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Then open **`http://127.0.0.1:8000`**.

---

### Option C: Command-Line Interface (CLI) & Test Suite

```powershell
cd "c:\Users\Windows 11 Pro\Pictures\COGNIOR\BFSI_Deterministic_Audit_Engine"

# Run all 44 unit & integration tests
py -3.12 -m pytest tests -v

# Run CLI ingestion & deterministic audit on a sample statement
py -3.12 main.py ingest --input samples/valid_statement.json
py -3.12 main.py process --document-id STMT001
py -3.12 main.py audit --document-id STMT001
```

---

## Part 2 — What Happens When You Clone on a Different System?

When you run `git clone https://github.com/yovyshh/BFSI-Deterministic-Audit-Studio.git` on a different laptop, desktop, or Linux server, here is **exactly what transfers vs. what does not**:

| Component | Included in GitHub? | What Happens on the New Machine? |
| --- | --- | --- |
| **Python Engine, Rules, Zero-Trust Q&A, Web UI, Samples, 44 Tests** | **Yes** | Ready immediately after `git clone`. |
| **SQLite Database (`data/financial_knowledge.db`)** | **No** (excluded via `.gitignore`) | **Auto-created automatically** on first startup with all 11 tables and migrations. |
| **Docling OCR (`docling` Python package)** | Installed via `pip` | Downloads lightweight layout/OCR weights (~300 MB) from Hugging Face automatically on first PDF/image upload. |
| **`Ministral-3-14B` GGUF Weights (~9.1 GB) & `llama-server`** | **No** (too large for Git; excluded via `.gitignore`) | Two choices:<br>1. **Without downloading the 9 GB model:** The app **still runs** in **Deterministic Python Mode (`DETERMINISTIC_ONLY`)** — ingestion, SQLite storage, `Decimal` math, `BAL/INV/DUP` rules, and Python-rendered Markdown tables all work on CPU!<br>2. **With `llama.cpp` + GGUF model:** Download the GGUF files from Hugging Face and start `llama-server` to enable `ONLINE` AI query planning & streaming Auditor Notes. |

---

## Part 3 — Step-by-Step Setup on Any New System

### Step 1: Prerequisites
Install on the new machine:
1. **Git** (`https://git-scm.com/`)
2. **Python 3.12** (`https://www.python.org/downloads/`)
3. *(Optional, for live 14B LLM mode)* **`llama.cpp` (`llama-server`)** prebuilt binary from `https://github.com/ggml-org/llama.cpp/releases` (choose CUDA build for NVIDIA GPUs, Metal for Apple Silicon Mac, or Vulkan/CPU for laptops without NVIDIA GPUs).

---

### Step 2: Clone the Repository & Install Python Dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/yovyshh/BFSI-Deterministic-Audit-Studio.git
cd BFSI-Deterministic-Audit-Studio

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: install Docling for image & scanned-PDF table extraction
pip install docling
```

**Linux / macOS (Bash/Zsh):**
```bash
git clone https://github.com/yovyshh/BFSI-Deterministic-Audit-Studio.git
cd BFSI-Deterministic-Audit-Studio

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install docling   # optional, for image & scanned-PDF table extraction
```

---

### Step 3A: Run Immediately in Deterministic Mode (No GPU / No 9 GB Download)

You can verify and use the engine right away without downloading the 14B model:

```bash
# 1. Verify all 44 tests pass on the new machine
pytest tests -v

# 2. Start the Web Studio UI
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The header will show `OFFLINE` for `Ministral 3 14B`, and any uploaded `.json`, `.csv`, `.md`, `.txt`, `.pdf`, or `.png` document will run through the **Python `Decimal` audit engine (`DETERMINISTIC_ONLY`)** and render verified tables and audit findings!

---

### Step 3B: Enable Full `Ministral 3 14B` AI Mode on the New System

1. **Download the GGUF model & Vision projector from Hugging Face:**
   ```bash
   pip install huggingface_hub
   huggingface-cli download mistralai/Ministral-3-14B-Reasoning-2512-GGUF \
     Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf \
     Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf \
     --local-dir ../ministral3_14b_reasoning_gguf
   ```
   *(By placing `ministral3_14b_reasoning_gguf` right next to `BFSI-Deterministic-Audit-Studio`, the app finds the model automatically with zero config changes!)*

2. **Point to your `llama-server` binary (or put `llama-server` on your `PATH`):**
   - **Windows PowerShell:**
     ```powershell
     $env:BFSI_LLAMA_SERVER_BIN = "C:\path\to\llama-server.exe"
     $env:BFSI_GGUF_DIR = "C:\path\to\ministral3_14b_reasoning_gguf"
     .\run_bfsi_studio.ps1
     ```
   - **Linux / macOS:**
     ```bash
     # Terminal 1: Start llama-server
     ./llama-server \
       -m ../ministral3_14b_reasoning_gguf/Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf \
       --mmproj ../ministral3_14b_reasoning_gguf/Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf \
       --jinja --host 127.0.0.1 --port 8081 --ctx-size 8192 --fit on -fa on

     # Terminal 2: Start FastAPI UI
     export BFSI_LLAMA_SERVER_URL="http://127.0.0.1:8081"
     python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
     ```

3. Open `http://127.0.0.1:8000` — the top-right indicator will turn **`● ONLINE`**, enabling schema-constrained query planning, Vision OCR fallback, and live SSE streaming!

---

## Supported Environment Variables Reference

You never need to edit Python files when moving across machines—override any path with environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `BFSI_LLAMA_SERVER_URL` | `http://127.0.0.1:8081` | URL of running `llama-server` (can even point to a remote GPU server!) |
| `BFSI_LLAMA_SERVER_BIN` | `llama-server` in `PATH` or `~/llama.cpp/llama-server.exe` | Path to `llama-server` executable |
| `BFSI_GGUF_DIR` | `../ministral3_14b_reasoning_gguf` | Directory containing the `.gguf` model files |
| `BFSI_MODEL_PATH` | `$BFSI_GGUF_DIR/Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf` | Exact path to main GGUF model |
| `BFSI_MMPROJ_PATH` | `$BFSI_GGUF_DIR/Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf` | Exact path to multimodal vision projector |
| `BFSI_CHAT_TEMPLATE_PATH` | `$BFSI_GGUF_DIR/chat_template.jinja` | Optional Jinja chat template override |
