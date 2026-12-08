# CS2 Neural Rating, Role, Economy & Coaching Lab

A Counter-Strike 2 analytics and coaching web app that parses local `.dem`, `.dem.zst`, and `.dem.gz` replays (via `demoparser2`), computes **Neural Round Win-Probability-Added (WPA)** & **Duel Swings** with a bundled PyTorch GRU (`CS2WinProbNet`), classifies CT/T roles, renders official 2D map radar heatmaps, audits buy-tier economy ROI, and runs completely locally through an interactive browser UI — **no FACEIT API key required**.

---

## Features

- **100% Local Browser UI Workflow (No API Key Needed):** Upload replay files via drag-and-drop or point the UI at your CS2 replays folder, view interactive breakdowns, retrain the PyTorch neural network on your own matches, and download standalone offline `.html` reports directly from the web UI.
- **Pretrained `CS2WinProbNet` Included Out-of-the-Box:** Ships with bundled checkpoint weights (`src/cs2_rating/weights/wpa_model.pt`) trained on **2,061** rounds across **99** matches (`80` balanced pro tournament matches across all 8 maps + `19` `Vasy7777/cs2-demo-archive` matches). Falls back cleanly to a calibrated analytical prior if weights are missing or incompatible.
- **Round & Duel Swings (Neural WPA):** Causal 2-layer PyTorch GRU + Residual MLP estimating `P(CT wins round | state_<=t)` with terminal elimination clamping, measuring **Round Swing / Rd**, **Duel Swing / Rd**, **Kill Swing (+)**, **Death Swing (-)** (mitigated for traded deaths), **Underdog Duels Won**, **Thrown Advantages**, and top positive/negative duel logs.
- **5-Pillar Hybrid Rating (0–100 & HLTV Scale):** Impact/WPA, Mechanics (counter-strafing, headshot %, median TTK, hit rate), Combat & Trading (KAST, ADR, 5s trades, clutches, multi-kills), Utility, and Economy/Resources.
- **Resources & Economy Audit:** `PISTOL`, `ECO`, `FORCE_BUY`, `HALF_BUY`, `FULL_BUY` breakdown, damage per `$1k` equipment, survival rate, unspent utility on death, and solo-force errors.
- **CT/T Tactical Roles & 2D Radar Overlays:** Role classification (`CT_AWPER`, `CT_ANCHOR_A/B`, `CT_ROTATOR`, `CT_AGGRESSIVE_INFO`, `T_ENTRY`, `T_AWPER`, `T_SUPPORT`, `T_LURKER`, `T_PACK_TRADER`) overlaid on CS2 radar minimaps (`de_mirage`, `de_dust2`, `de_inferno`, `de_ancient`, `de_anubis`, `de_nuke`, `de_overpass`, `de_vertigo`, `de_train`, `de_cache`).
- **Overall vs. Per-Map & Coaching Diagnostics:** Switch between overall stats and individual maps, inspect per-round win-probability timelines, and review strengths, leaks, worst-WPA rounds, and practice drills.

---

## Quick Start (Run Everything Through the UI)

### 1. Prerequisites
- **Python 3.11+** (tested on Python 3.13)
- *(Optional)* NVIDIA GPU with CUDA for faster PyTorch training (CPU works out-of-the-box for all analysis & retraining)

### 2. Clone & Install
```powershell
git clone <your-repo-url> cs2-rating
cd cs2-rating

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e .
```
*(macOS / Linux: replace `.\.venv\Scripts\Activate.ps1` with `source .venv/bin/activate`.)*
*(If you want PyTorch CUDA on Windows, install the matching CUDA wheel from https://pytorch.org/get-started/locally/ before `pip install -e .`.)*

### 3. Launch the Web UI
```powershell
cs2-rating serve --port 8050
```
Open **http://127.0.0.1:8050** in your browser.

---

## How to Load Your Own CS2 Demos in the UI

You do **not** need a FACEIT API key or CLI commands. Everything runs through the **Load Demos** drawer in the web UI (which opens automatically when no matches are loaded yet):

### Where to Get Your Replay Files
- **CS2 Premier / Competitive / Valve Matchmaking (`.dem`):**
  1. In CS2, open **Watch → Your Matches** and download the match replay.
  2. CS2 saves `.dem` files in:
     `C:\Program Files (x86)\Steam\steamapps\common\Counter-Strike Global Offensive\game\csgo\replays\`
- **FACEIT Matches Without an API Key (`.dem.zst`):**
  1. Open any recent match room on `faceit.com` in your browser and click **Watch Demo** to download the `.dem.zst` archive (FACEIT retains demos for ~30 days).
- **HLTV / Tournament / Community Replays (`.dem`, `.dem.zst`, `.dem.gz`):**
  Download the replay archive directly; compressed `.dem.zst` and `.dem.gz` files are decompressed automatically.

### Two Ways to Load Them Inside the UI
1. **Drag & Drop / File Picker (Fastest for 1–5 demos):**
   - Click **Load Demos** in the top bar.
   - Drag `.dem`, `.dem.zst`, or `.dem.gz` files onto the upload box (or click **Choose Replay Files...**).
   - Each demo uploads, parses with `demoparser2`, scores with `CS2WinProbNet`, saves to local DuckDB, and updates the dashboard automatically.
2. **Scan a Local Folder (Fastest for larger replay directories, zero upload copy):**
   - In the **Load Demos** panel under **Or Load Local Folder / Replay Path**, paste the folder path (for example your Steam `...\game\csgo\replays` folder, a single `.dem`/`.dem.zst` file path, or click **Use Default Raw Folder**).
   - Click **Scan & Analyze**.

### Additional UI Controls
- **Filter Player / Map / Match:** Use the top-bar dropdowns or click any row in **Overall vs. Map Breakdown** or **All Analyzed Demos**.
- **Retrain WPA NN (`Retrain WPA NN` button in Load Demos):** Re-trains `CS2WinProbNet` on all currently parsed demos in your local database and rescores your matches.
- **Export Standalone Offline Report (`Export HTML` button in top bar):** Downloads a single self-contained `.html` dashboard with embedded radar images and charts that anyone can open offline in any browser without running Python.

---

## Optional Configuration (`.env`)

Copy [`.env.example`](.env.example) to `.env` only if you want to store DuckDB, raw demos, and parsed Parquet files on another drive (recommended if parsing dozens of matches):
```ini
CS2_RATING_DATA_DIR=D:\cs2-rating-data
```
*(By default everything is stored under `.\data` inside the repo folder, which is ignored by git.)*

---

## Advanced CLI & Optional Integrations

All UI capabilities (plus Hugging Face bulk pretraining and optional FACEIT Data API v4 support if you obtain a key later) are also available from the CLI:

```powershell
# Parse a local demo file or directory (.dem / .dem.zst / .dem.gz)
cs2-rating ingest --demo-path .\path\to\demos

# Download & pretrain CS2WinProbNet on public Hugging Face telemetry + pro demos
cs2-rating fetch-archive --max-matches 19
cs2-rating fetch-pro-archive --max-matches 80 --cleanup-raw
cs2-rating train-nn --epochs 35 --device auto

# Export a static self-contained HTML report from the terminal
cs2-rating export-html --player "<nickname_or_steamid64>" --output my_cs2_report.html

# Print terminal coaching diagnostics
cs2-rating player-report "<nickname_or_steamid64>"

# Optional (requires FACEIT_API_KEY in .env): import FACEIT API stats / auto-download if approved
cs2-rating fetch-faceit-stats "<nickname>" --max-matches 200 --since-year 2026
cs2-rating fetch-faceit "<nickname>" --max-matches 20
```

---

## Running Tests
```powershell
pytest -v
```
