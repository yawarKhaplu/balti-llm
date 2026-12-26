# BaltiAI v0.0.1 evaluation baseline

## Training and reproducibility

- Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- Adapter SHA-256 `cd51d0029c2a2f77bfd1b9171f949ad5753160005679fd35956e2806e0737b15`.
- Dataset SHA-256 `dbc679469cb5fa2bbb5f4b8638e6eb88afac92ea9c3f976fc522f4464f0ba247`.
- Held-out file SHA-256 `29ad89010e0b9f7c26d415d07368ee4ce2467a671b75b34998527ba4cb301819`.
- Frozen suite SHA-256 `d24091897924408451750e381b3a4c2ec1c54cc638752f3ae82e8bb1d4637393`.
- One epoch, 6,505 eligible examples after length filtering, 1,627 optimizer steps, LoRA rank 8 and learning rate 0.0001.
- Best checkpoint at step 1,500 with validation loss 2.905. Final validation loss was 2.910. Validation used 64 examples.

## Held-out comparison

Tested 22 sampled prompts using the same native chat template and greedy decoding with a 48-token output cap. The script guard was disabled to measure raw model output. Sampling used seed 42 and up to three prompts per task.

| Task | Model | Cases | Expected script | Exact reference match | Repetition | Refusal | Median latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balti_roman-balti_urdu | base | 3 | 3 | 0 | 1 | 0 | 5.33 s |
| balti_roman-balti_urdu | adapter | 3 | 3 | 0 | 0 | 0 | 2.12 s |
| balti_roman-english | base | 3 | 3 | 0 | 0 | 0 | 3.28 s |
| balti_roman-english | adapter | 3 | 3 | 0 | 0 | 0 | 2.53 s |
| balti_urdu-urdu | base | 3 | 3 | 0 | 0 | 0 | 2.85 s |
| balti_urdu-urdu | adapter | 3 | 3 | 0 | 0 | 0 | 3.72 s |
| chat | base | 2 | 2 | 0 | 0 | 0 | 8.96 s |
| chat | adapter | 2 | 2 | 0 | 1 | 0 | 14.76 s |
| chat_urdu | base | 2 | 2 | 0 | 0 | 0 | 11.40 s |
| chat_urdu | adapter | 2 | 2 | 0 | 0 | 0 | 11.67 s |
| english-balti_roman | base | 3 | 3 | 0 | 0 | 0 | 6.32 s |
| english-balti_roman | adapter | 3 | 3 | 0 | 0 | 0 | 2.88 s |
| english-balti_urdu | base | 3 | 3 | 0 | 0 | 0 | 2.19 s |
| english-balti_urdu | adapter | 3 | 3 | 0 | 0 | 0 | 1.59 s |
| urdu-balti_urdu | base | 3 | 3 | 0 | 0 | 0 | 3.88 s |
| urdu-balti_urdu | adapter | 3 | 3 | 0 | 1 | 0 | 2.37 s |
| All held-out | base | 22 | 22 | 0 | 1 | 0 | 4.03 s |
| All held-out | adapter | 22 | 22 | 0 | 2 | 0 | 3.06 s |

Exact match ignores case and whitespace and can miss valid alternative wording or dialects. Script checks require every letter to use the expected script. Repetition flags a sequence of one to three words repeated at least three times consecutively. Refusal counts use an English phrase heuristic. Latency measures CPU generation in one process and may vary with system load.

- **base** reached the output cap on 1/22 cases and returned 0/22 script failures, including 0 empty replies.
- **adapter** reached the output cap on 0/22 cases and returned 0/22 script failures, including 0 empty replies.

## Multi-turn Roman Balti regression

Each model received its own previous replies. These familiar prompts measure the reported chat failure and are tracked separately from held-out results.

| User message | Base reply | v0.0.1 reply |
| --- | --- | --- |
| chenaa lay | Chenaa lay | چانگا لا |
| tk youtaa | Chenaa lay. | کھانگا لا |
| yang zaree | Chenaa lay. | کھانگا لا |
| khang ga na in | Chenaa lay. | کھانگا لا |

## Native-speaker review

One native speaker completed all 26 blinded comparisons. Votes were scored against the saved A/B answer key.

| Set | Cases | Base preferred | v0.0.1 preferred | Tie | Both wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out | 22 | 1 | 1 | 0 | 20 |
| Roman Balti multi-turn regression | 4 | 0 | 0 | 0 | 4 |
| Total | 26 | 1 | 1 | 0 | 24 |

The base was preferred once on Roman Balti → English. v0.0.1 was preferred once on Roman Balti → Balti Urdu script. All reviewed Roman Balti chat cases and all English → Roman Balti cases were marked both wrong. The equal preference counts and high failure count provide no evidence of overall improvement on this suite. A preference vote measures relative quality and does not establish that the preferred answer was fully correct.

## Compare the next version

Reuse the frozen suite, decoding settings and evaluation scripts. Compare by task, including exact match, script adherence, repetition, refusal and native-speaker judgments. Keep the frozen suite out of training. The sample is small, particularly for conversation, so report counts alongside any gains.

Local artifacts in `runs/baseline-v0.0.1/` include the frozen suite, metadata, raw outputs and blinded review.

```powershell
.venv/Scripts/python scripts/evaluate_baseline.py data/processed/dbc679469cb5 --model runs/full/baltiai-0.0.1 --suite runs/baseline-v0.0.1/suite.json --output runs/baseline-replay
.venv/Scripts/python scripts/report_baseline.py runs/baseline-replay --metrics runs/full/baltiai-0.0.1/metrics.jsonl --report runs/baseline-replay/report.md
```
