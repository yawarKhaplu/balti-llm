# BaltiAI v0.0.1 — Local fine-tuning plan

**Status** — Planned. No training or evaluation results yet.

The first release will fine-tune Qwen3-0.6B on the existing Balti dataset and deliver reusable weights, a reproducible training pipeline and local chat in Roman Balti and Balti Urdu script. Start with eligible records now. Additional data collection can continue independently.

Keep the v0.0.0 MiniGPT experiment reproducible. Leave its WordTokenizer, training and generation scripts, cleaned corpus and model.pth intact. Use separate scripts, dependencies and output directories for v0.0.1.

Training and inference run locally or on explicitly authorized compute. Use a publicly downloadable, ungated base model. Require no API keys, hosted inference, RAG, vector database or dataset lookup at inference time.

## 1. Establish the run environment

- [ ] Add `scripts/check_hardware.py` to report CPU, available RAM, GPU, VRAM and accelerator support. Record the report with each run.
- [ ] Create an isolated Python environment and pin tested versions of PyTorch, Transformers, Datasets, TRL, PEFT and Safetensors. Test the optional 4-bit backend on the actual device.
- [ ] Download and cache Qwen3-0.6B and its tokenizer. Record the exact model revision. Verify offline generation before training.
- [ ] Prefer 4-bit QLoRA where supported. Otherwise test LoRA at a supported precision. Measure peak memory with a small batch before choosing sequence length, batch size and gradient accumulation. If local resources are insufficient, document the constraint and obtain authorization before using other compute.

## 2. Freeze the dataset and prevent leakage

Export the [source spreadsheet](https://docs.google.com/spreadsheets/d/1ugU0dtSV25EvgQhGNN7bcxhHOOuu9I9Lgf8Nov-VKK4/edit) read-only into a versioned local snapshot under `data/raw/`. The counts below come from the brief. Verify them against the export and explain discrepancies.

| Source | Reported records | Intended use |
| --- | ---: | --- |
| Parallel | 1,831 | Translation and script conversion |
| Chat | 25 | Conversation in both scripts |
| Monolingual | 10 | Language modeling where suitable |
| **Total** | **1,866** | Before filtering or expansion |

- [ ] Record export time, sheet names, column mappings, file hashes and row counts in a manifest. Keep raw and derived text out of Git and release bundles unless redistribution is permitted.
- [ ] Implement `scripts/prepare_dataset.py`. Drop empty rows and placeholders, assign stable source keys to resolve duplicate IDs, and retain provenance when collapsing identical examples. Preserve Unicode, dialects and alternate spellings. Flag conflicting answers for review.
- [ ] Track review status separately from usage permission. Use reviewed, permission-cleared records for the first run. Report unverified records separately. Exclude pending, unknown or unsuitable permissions from the applicable use.
- [ ] Group related originals, duplicates and variants before expansion. Assign groups deterministically to train, validation and test with a proposed 80/10/10 target and seed 42. Balance sources where feasible and report actual counts, especially for small subsets.
- [ ] Generate only directions supported by populated source fields.

| Input | Target |
| --- | --- |
| English | Balti Urdu script or Roman Balti |
| Urdu | Balti Urdu script |
| Roman Balti | Balti Urdu script |
| Balti | English or Urdu |

Use supplied chat turns directly in each available script. Keep eligible monolingual text as a separate language-modeling stream. Never invent missing Balti answers with another model.

**Acceptance check** — Write train, validation and test JSONL files under `data/processed/<snapshot>/`. Report original groups and derived examples separately. Test Unicode round trips, permission filtering, deterministic reruns and zero overlap of source groups or identical examples across splits.

## 3. Establish the baseline and fine-tune

- [ ] Freeze held-out prompts, decoding settings and scoring criteria before training. Save base-model responses. Keep test results out of checkpoint selection.
- [ ] Add `configs/baltiai-0.0.1.yaml` and `scripts/train_sft.py`. Record the dataset manifest, code revision, environment, seed and resolved settings with each run.

| Setting | Initial experiment |
| --- | --- |
| Method | Supervised fine-tuning with LoRA or QLoRA |
| Base | Qwen3-0.6B |
| LoRA rank | Start at 8, compare 16 if feasible |
| Epochs | 1–3 |
| Learning rate | 0.0001 |
| Quantization | 4-bit when supported |

- [ ] Apply the native chat template. Inspect decoded labels in both scripts. Only assistant tokens contribute to conversational loss. Mask padding and reject examples whose entire target was truncated. Use next-token loss for monolingual text.
- [ ] Run a short smoke test on eligible examples. Verify finite loss, updated adapter weights, frozen base weights, successful checkpoint reload and local generation.
- [ ] Run the full experiment. Log training and validation loss, memory use and sample outputs on validation prompts. Stop if validation performance deteriorates and retain the best validation checkpoint.
- [ ] If resources permit, compare Qwen3-1.7B using the same splits and evaluation protocol.

## 4. Package the model and verify offline chat

Export **BaltiAI v0.0.1** to `models/baltiai-0.0.1/`. Provide a downloadable archive with Safetensors adapter weights, adapter and model configurations, tokenizer, exact base revision, training settings, dataset version, sanitized logs, evaluation report, checksums and reload instructions. Identify the required base weights clearly. Optionally merge the checkpoint and export GGUF if resources permit. Verify each exported format before distribution.

Target CLI invocation

```bash
python scripts/chat.py --model models/baltiai-0.0.1
```

- [ ] Reload the packaged adapter with the cached base in a fresh process with networking disabled and dataset files unavailable.
- [ ] Test translation, conversation in both scripts, multi-turn context and history reset. Check that generated output excludes the prompt.

## 5. Evaluate the release

Compare the original base and reloaded fine-tuned model on identical held-out prompts and decoding settings. Include unseen questions, both scripts, translation in each supported direction and multi-turn comprehension.

- [ ] Ask native speakers to review randomized, blinded output pairs for meaning, translation accuracy, fluency and script correctness. Accept valid dialect and spelling variants.
- [ ] Report sample counts, wins, ties, losses and representative errors by task and script. Flag missing coverage and small samples. Mark linguistic conclusions as pending until review is complete.
- [ ] Include results and limitations in the archive. Claim improvement only where the comparison supports it.

## 6. Build the application after the CLI passes

- [ ] Serve the same local model through FastAPI. Build a Next.js chat interface with a Roman Balti / Urdu-script selector, right-to-left rendering, conversation history and reset.
- [ ] Store voluntary corrections and feedback locally, separately from training data. Review permission and quality before future use.
- [ ] Test both scripts and a follow-up question through the browser with external networking disabled. Verify feedback persistence and that no external inference credentials are required.

**Release criteria** — A fresh local environment can reproduce the data split and training run from authorized inputs, reload the downloadable weights, run CLI and browser chat offline, and inspect the base-versus-adapter evaluation.

## Later releases

| Version | Goal |
| --- | --- |
| v0.0.2 | Improve the dataset and retrain |
| v0.0.3 | Expand conversational training |
| v0.1.0 | Evaluate a larger Balti model |
| v1.0.0 | Deliver a production-quality Balti LLM |
