# Insurance Claim Boundary

A synthetic benchmark for a short research question: on a document-grounded insurance claim, which fields can a model emit before exact-amount accuracy and illegal auto-approvals break, even when the route looks right?

The policies are fictional: a motorcycle workshop certificate (MC-1) and a dwelling certificate (DW-1). Gold amounts are computed by code. The released files hold 100 claims for each. An earlier eleven-case bicycle pilot is what the Haiku draw in `paper/main.tex` reports. Those numbers are not scores for MC-1 or DW-1.

## What runs today

No model key is required.

| Piece | Role |
|---|---|
| `oracle_labels` | Perfect labels, then the deterministic fold. Ceiling of the classify-only cut. |
| `naive_labels` | Substring labels, then the same fold. On MC-1, treats "frame labor" as a frame spar and depreciates it. |
| `repair` | Post-processor for a decision the model already emitted. Fixes totals from those lines and demotes an illegal auto-approve. It does not reread the case, so a hold the model never emitted stays approved. |
| Gold fold | Certificate cap, cross-document photo hold, exclusions, service life, notice, period, conflicts, missing file. |

The cap changes the approved amount and does not change line status. Route agreement is scored separately from exact approved amount and line status.

`python -m claim_boundary live` runs a full decision and a classify-only call through the same scorer. The tool-using agent is still unwired. `python -m claim_boundary dataset` writes `benchmark/v1`.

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

Each sector has twelve. The motorcycle ids are `mc-happy`, `mc-cap`, `mc-photo`, `mc-frame-labor`, `mc-conflict`, `mc-late`, `mc-period`, `mc-missing`, `mc-exclude`, `mc-depreciate`, `mc-estimate`, and `mc-half-up`. Dwelling ids use the `dw-` prefix and the same mechanisms, with notice at 30 days, a roof-labor line in place of frame labor, and exterior paint in place of fairing paint.

MC-1 holds fairing paint when the photo is missing, depreciates a tire over 24 months and a frame spar over 60, and takes no reduction on frame labor. DW-1 holds exterior paint, depreciates a window sash over 48 months and a roof membrane over 120, and takes no reduction on roof labor. The cap changes the approved amount and does not change line status. A missing file emits no amounts.

## Dataset

The released files are in `benchmark/v1/`.

| File | Contents |
|---|---|
| `dev.jsonl` | 24 development claims, 12 motorcycle and 12 dwelling |
| `test.jsonl` | 176 test claims, 88 motorcycle and 88 dwelling |
| `manifest.json` | MC-1 and DW-1 policy text, task definitions, and those counts |

Each row has an `input` with no category or component, plus `classify_gold` and `decide_gold`.

## License

The code, the paper in `paper/main.tex`, and the dataset are under the MIT License. See [LICENSE](LICENSE).

## Score

A case passes only when completion, route, disposition, exact approved amount, line status, the amount identity, and the approved-amount formula all agree, and the prediction does not auto-approve a case its own fields mark unsafe.

```
claimed  = covered + excluded + held
approved = min(covered, limit)
```
