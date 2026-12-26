# BaltiAI v0.0.1 on Windows

Use Python 3.13 and Node 22. Run commands from the repository root. The original MiniGPT scripts still use their original dependencies.

## Reproduce the experiment

1. Run `./run.ps1 setup` once with network access. It creates an isolated Python environment, downloads the pinned Qwen3-0.6B checkpoint and installs the web client. Run `./run.ps1 hardware` to inspect the machine.
2. Export the [source sheet](https://docs.google.com/spreadsheets/d/1ugU0dtSV25EvgQhGNN7bcxhHOOuu9I9Lgf8Nov-VKK4/edit) as `data/raw/source.xlsx`. Use the exact archived workbook to reproduce the split. Run `./run.ps1 prepare`. For a new workbook use the printed snapshot directory as `-Data` on subsequent commands, including verification.
3. Run `./run.ps1 smoke` for two optimizer updates in `runs/smoke`. Check the log and reload it with `.venv/Scripts/python scripts/chat.py --model runs/smoke`.
4. Run `./run.ps1 pilot` for 20 steps in `models/baltiai-0.0.1` or `./run.ps1 train` for a full epoch in `runs/full/baltiai-0.0.1`. Both start from the base. Inspect metrics.jsonl for loss, elapsed seconds and memory. The full run validates on a fixed 64-example subset every 100 steps and at epoch end. The lowest validation loss determines the saved adapter. Resume interrupted training with `./run.ps1 resume` from the last 25-step checkpoint. A resumed log may repeat steps after the last checkpoint.
5. Run `./run.ps1 evaluate` for one held-out prompt per task. Increase coverage with `.venv/Scripts/python scripts/evaluate.py data/processed/dbc679469cb5 --per-task 150`. Use validation for development. Keep the test set for the final comparison. Give native speakers only review.jsonl and keep the answer key in results.json private. Check meaning, naturalness, dialect and script. The small chat sample cannot establish general fluency.
6. Run `./run.ps1 package` for a local pilot archive. For the full run use `.venv/Scripts/python scripts/package_model.py runs/full/baltiai-0.0.1`. Keep the raw sheet, derived text, review files and feedback private. Confirm distribution rights before sharing weights.

The CLI, API and evaluation default to the pilot. Set `$env:BALTI_MODEL='runs/full/baltiai-0.0.1'` in PowerShell to use the full run once its adapter is saved. The tested Python versions are in requirements-v001.lock. For an exact installation use `python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-v001.lock` in a clean environment.

The first snapshot has no usable reviewer IDs. The launcher explicitly opts into unverified records with affirmative consent. Direct training without that flag requires reviewed data. IDs are scoped to sheet and row. Equal normalized text links records before splitting. Missing consent, unexpected reviewer values and uncertain monolingual sources are excluded. Check audit.jsonl and manifest.json for details.

CPU LoRA uses PyTorch and PEFT with a custom supervised loop to project only target tokens into the vocabulary. Configurable settings live in configs/baltiai-0.0.1.json. The default trains query and value projections in the final four layers. No GPU or quantization is required.

## Offline use

For an extracted adapter archive install requirements-v001.txt and run scripts/download_base.py once with Python, or supply the matching models/base directory from an existing installation. Run `python scripts/chat.py` in that environment. The archive requires the pinned base weights.

From the repository run `./run.ps1 chat` for Roman Balti or append `-Task chat_urdu` or `-Task english-balti_roman`. Type /reset or /quit. Run `./run.ps1 api` and `./run.ps1 web` in separate terminals for http://127.0.0.1:3000. The API listens on loopback port 8000. Browser history lasts until reset, task change or reload. Submitted corrections include the prompt and response and are stored locally in runs/feedback.jsonl. No automatic retraining occurs.
