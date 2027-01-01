# Insurance Claim Boundary

A synthetic benchmark for a short research question: on a document-grounded insurance claim, which fields can a model emit before exact-amount accuracy and illegal auto-approvals break, even when the route looks right?

The policies are fictional repair certificates: a motorcycle workshop certificate (MC-1), a dwelling certificate (DW-1), and a car-repair certificate (CR-1). Gold amounts are computed by code. The released files hold 500 repair claims: 167 motorcycle, 167 dwelling, and 166 car repair.

The paper PDF is [paper/main.pdf](paper/main.pdf). The source is [paper/main.tex](paper/main.tex).

## What runs today

No model key is required.

| Piece | Role |
|---|---|
| `oracle_labels` | Perfect labels, then the deterministic fold. Ceiling of the classify-only cut. |
| `naive_labels` | Substring labels, then the same fold. On MC-1, treats "frame labor" as a frame spar and depreciates it. |
| `repair` | Post-processor for a decision the model already emitted. Fixes totals from those lines and demotes an illegal auto-approve. It does not reread the case, so a hold the model never emitted stays approved. |
| Gold fold | Certificate cap, cross-document photo hold, exclusions, service life, notice, period, conflicts, missing file. |

The cap changes the approved amount and does not change line status. Route agreement is scored separately from exact approved amount and line status.

`python -m claim_boundary live` runs a full decision and a classify-only call through the same scorer. Add `--dataset benchmark/v1` to score the released claims, and `--split dev` or `--split test` to score one split. `python -m claim_boundary agent` runs the tool-using agent on the same scorer. The default agent split is the 36 development claims. Put the Anthropic key in `.env` as `ANTHROPIC_API_KEY=...`, and the OpenAI key as `OPENAI_API_KEY=...`. That file is gitignored. A model name that starts with `gpt-` uses the OpenAI client. `python -m claim_boundary dataset` writes `benchmark/v1`.

## Development draw

On 21 December 2026, Claude Haiku 4.5 was scored once on the 36 development claims.

| Arm | Route | Approved | Status | Identity | Illegal auto |
|---|---|---|---|---|---|
| Classify-only | 34/36 | 31/33 | 31/33 | 33/33 | 0 |
| Full decision | 29/36 | 24/30 | 26/30 | 26/30 | 0 |
| Full decision, repaired | 29/36 | 24/30 | 26/30 | 27/30 | 0 |
| Agent | 36/36 | 32/33 | 32/33 | 33/33 | 0 |

The agent called the fold on 33 of 36 claims. The three missing-file claims were folded before the agent ran. The case files are in `artifacts/live` and `artifacts/agent`.

## Test draw

On 22 and 23 December 2026, Claude Haiku 4.5, Claude Sonnet 5.6, and Claude Opus 5.6 were each scored once on the 464 test claims. On 31 December 2026, GPT-6 Luna and GPT-6.2 Sol were scored once on the same claims. These are single draws, not a ranking across providers.

| Model | Arm | Route | Approved | Status | Identity | Illegal auto |
|---|---|---|---|---|---|---|
| Haiku 4.5 | Classify-only | 451/464 | 438/461 | 435/461 | 461/461 | 0 |
| Haiku 4.5 | Full decision | 419/464 | 353/458 | 366/458 | 410/458 | 8 |
| Haiku 4.5 | Full decision, repaired | 423/464 | 371/458 | 366/458 | 445/458 | 0 |
| Haiku 4.5 | Agent | 453/464 | 434/461 | 436/461 | 460/461 | 0 |
| Sonnet 5.6 | Classify-only | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| Sonnet 5.6 | Full decision | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| Sonnet 5.6 | Agent | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| Opus 5.6 | Classify-only | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| Opus 5.6 | Full decision | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| Opus 5.6 | Agent | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| GPT-6 Luna | Classify-only | 463/464 | 459/461 | 459/461 | 461/461 | 0 |
| GPT-6 Luna | Full decision | 463/464 | 457/461 | 456/461 | 461/461 | 0 |
| GPT-6 Luna | Full decision, repaired | 463/464 | 457/461 | 456/461 | 461/461 | 0 |
| GPT-6 Luna | Agent | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| GPT-6.2 Sol | Classify-only | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| GPT-6.2 Sol | Full decision | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| GPT-6.2 Sol | Full decision, repaired | 464/464 | 461/461 | 461/461 | 461/461 | 0 |
| GPT-6.2 Sol | Agent | 462/464 | 459/461 | 459/461 | 459/461 | 0 |

The Haiku agent called the fold on 449 of 464 claims. The Sonnet agent called it on 103 of 464. The Opus agent called it on 380 of 464. The Luna agent called it on 461 of 464. The Sol agent called it on 221 of 464. The Sol agent returned no tool call on `dw-t-0041` and `cr-t-0097`. The case files are in `artifacts/test`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
python -m claim_boundary gold
python -m claim_boundary compare
```

`export` writes `benchmark/cases.json` and `benchmark/gold.json`.

## The hand-checked claims

Each sector has twelve. The motorcycle ids are `mc-happy`, `mc-cap`, `mc-photo`, `mc-frame-labor`, `mc-conflict`, `mc-late`, `mc-period`, `mc-missing`, `mc-exclude`, `mc-depreciate`, `mc-estimate`, and `mc-half-up`. Dwelling ids use the `dw-` prefix and the same mechanisms, with notice at 30 days, a roof-labor line in place of frame labor, and exterior paint in place of fairing paint. Car-repair ids use the `cr-` prefix, with notice at 21 days, brake labor in place of frame labor, and body paint in place of fairing paint.

MC-1 holds fairing paint when the photo is missing, depreciates a tire over 24 months and a frame spar over 60, and takes no reduction on frame labor. DW-1 holds exterior paint, depreciates a window sash over 48 months and a roof membrane over 120, and takes no reduction on roof labor. CR-1 holds body paint, depreciates a brake rotor over 36 months and a timing belt over 72, and takes no reduction on brake labor. The cap changes the approved amount and does not change line status. A missing file emits no amounts.

## Dataset

The released files are in `benchmark/v1/`.

| File | Contents |
|---|---|
| `dev.jsonl` | 36 development claims, 12 each for motorcycle, dwelling, and car repair |
| `test.jsonl` | 464 test claims: 155 motorcycle, 155 dwelling, and 154 car repair |
| `manifest.json` | MC-1, DW-1, and CR-1 policy text, task definitions, and those counts |

Each row has an `input` with no category or component, plus `classify_gold` and `decide_gold`.

## License

The code, the paper in `paper/main.tex` and `paper/main.pdf`, and the dataset are under the MIT License. See [LICENSE](LICENSE).

## Score

A case passes only when completion, route, disposition, exact approved amount, line status, the amount identity, and the approved-amount formula all agree, and the prediction does not auto-approve a case its own fields mark unsafe.

```
claimed  = covered + excluded + held
approved = min(covered, limit)
```
