# Verified, Difficulty-Steered Generation of Word-Grouping Puzzles

PCGML course project. A fine-tuned Qwen3-8B generates *Connections*-style puzzles (16 words, four
hidden groups of four) for a requested difficulty per group (tiers T1–T4) and a requested amount of
misdirection. Every puzzle is checked by an LLM verifier for a unique solution, and its difficulty is
measured by a ladder of LLM solvers. Generation is steered by sampling several candidates and
selecting, or recombining, groups by their measured difficulty.

## Results

Same 100 requests for every system. ρ = Spearman correlation between requested and measured group
tier, measured on plays that did not choose the board; 95% bootstrap CIs over requests.

| System | Valid / 100 | ρ, solver ladder | ρ, held-out solvers |
| --- | --- | --- | --- |
| Base Qwen3-8B, prompted | 74 | 0.05 [−0.07, 0.17] | — |
| Proof-of-concept fine-tune | 30 | 0.05 [−0.09, 0.19] | — |
| Stage-2 generator, 1 sample | 68 | 0.14 [0.04, 0.24] | 0.15 [0.04, 0.26] |
| Stage-2, best of K = 4 | 97 | 0.35 [0.26, 0.44] | 0.31 [0.22, 0.39] |
| Stage-2, composed groups | 93 | 0.57 [0.49, 0.64] | 0.61 [0.54, 0.67] |
| Stage-3, composed groups, no copied groups | 86 | 0.61 [0.53, 0.68] | 0.56 [0.48, 0.65] |

Held-out solvers (gemma27, mistral24) are never used to choose or grade boards. Full tables:
`outputs/final/comparison.json`, `comparison_novel.json` (boards with no group copied from the
training data), `heldout.json`; misdirection: `outputs/difficulty/misdirection_control.json`.

## Pipeline

1. **Data.** Only Connect walls (OCW), re-split 70/15/15; hand-made control puzzles with known
   verdicts; perturbed OCW walls (a swapped word) as known-bad puzzles.
2. **Verifier** (`conngen.verifier`). Three judges (Qwen2.5-32B, Gemma-3-27B, Mistral-Small-24B)
   vote word by word on every group with a short reason; code checks (fill-in-the-blank phrases,
   hidden words, homophones, anagrams) add fits; an adversary proposes alternative groups; an exact
   cover counts distinct solutions. Llama-3.1-70B adds member votes. The decision rule is chosen on
   OCW validation walls and controls (`scripts/verifier_rules.py`; weighted variant:
   `scripts/verifier_weighted.py`).
3. **Difficulty ladder** (`conngen.difficulty.ladder`). Qwen2.5-3B + Llama-3.1-8B < Qwen2.5-32B <
   Llama-3.1-70B play each puzzle 3 times under Connections rules; a group's tier is the first rung
   that finds it in at least half of its plays (T4 = none). Chosen against human play on OCW
   (`scripts/ladder_analysis.py`, `scripts/compare_difficulty.py`).
4. **Generator.** LoRA on Qwen3-8B. Stage 1: OCW + a verified teacher seed (Llama-70B), labelled
   with measured tiers (hindsight relabelling). Stage 2: relabelled with the ladder. Stage 3: adds the
   valid generated puzzles, tier-balanced (`scripts/build_sft.py`, `scripts/train_lora.py`).
5. **Selection.** K = 4 candidates per request; selection plays (ids 0–2) measure their tiers;
   candidates are verified lazily in rank order and the best valid one is kept
   (`scripts/select_candidates.py`). Evaluation uses fresh plays (ids 3–5).
6. **Composition.** New boards are built from the groups of a request's candidates whose measured
   tiers best match the request, dropping groups that copy a training group (≥ 3 of 4 words shared),
   then verified and graded on fresh plays (`scripts/compose_candidates.py`).

## Layout

```
configs/models.toml   model servers (path, port, FP8, GPU share) and roles
data/controls/        control and perturbed puzzles (scripts/make_controls.py, make_perturbations.py)
src/conngen/
  puzzle.py, sets.py  puzzle schema, word keys, result-file helpers
  data/               OCW loader, controls, perturbations
  llm/                vLLM client with SQLite response cache; rule-based fakes for tests
  game/engine.py      Connections rules (mirrored in web/app.js)
  verifier/           judges, wordplay checks, adversary, exact cover, decision rules
  solver/player.py    LLM solver that plays a puzzle
  difficulty/         solver features, ladder, PoC difficulty model
  generate/           request/output format, teacher prompts
  novelty.py          near-copy check against the training groups
  stats.py            Spearman, bootstrap helpers
scripts/              entry points and analyses (each has a usage docstring)
slurm/                cluster jobs (one H200 each); lib.sh starts and stops vLLM servers
tests/                pytest suite, fake models, no GPU
web/                  Wall Explorer: browse, play and inspect OCW and generated puzzles
outputs/              final result files only (everything else is regenerated)
```

## Setup

Local (analysis, tests, viewer):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install openai numpy pytest nltk wordfreq pronouncing scikit-learn scipy sentence-transformers
scripts/setup_lexical.sh            # WordNet into data/lexical/
python -m pytest                    # 54 tests, fake models
```

Cluster (Python 3.11, Alliance-style wheelhouse; set `--account` in `slurm/*.sh`):

```bash
module load python/3.11
module load gcc opencv/<version>    # pip cannot install opencv from the wheelhouse
python -m venv .venv-cluster && source .venv-cluster/bin/activate
pip install --no-index --upgrade pip
pip install --no-index vllm openai numpy pytest
pip install nltk wordfreq pronouncing peft accelerate
scripts/setup_lexical.sh
hf auth login                       # Gemma is gated
```

## Data

```bash
mkdir -p data/raw/ocw_download && cd data/raw/ocw_download
for n in OCW OCW_randomized OCW_wordnet; do curl -sSfLO "https://www.cs.toronto.edu/~taati/OCW/$n.tar.gz"; done
cd .. && for f in ocw_download/*.tar.gz; do tar -xzf "$f"; done && cd ../..
python scripts/prepare_ocw.py       # data/processed/ocw.jsonl + viewer copies in web/data/
python scripts/make_controls.py && python scripts/make_perturbations.py
```

OCW notes: raw walls list words in group order (the loader shuffles boards); groups are listed in
the order the team found them and the last group is credited automatically, so position leaks the
label; walls `218d` and `ab09` contain duplicate words; wall `22c1` stores "8½" as 8.5 (fixed in
the loader).

## Reproducing the runs

Every job has a smoke-test mode (`--export=ALL,SMOKE=1`) and a local dry run with fake models
(`DRY=1 bash slurm/<job>.sh`); usage is in each script's header. In order:

```bash
sbatch slurm/verify.sh                          # verifier on OCW (controls run first)
sbatch slurm/solve.sh                           # solver ladder on OCW
sbatch slurm/teacher.sh                         # teacher seed: Llama-70B candidates, verified and played
python scripts/score_difficulty.py --name seed1 && python scripts/build_sft.py --seed seed1 --name stage1
sbatch slurm/stage1.sh                          # stage-1 generator, proof-of-concept sample
sbatch slurm/improve.sh                         # extra judge votes, Llama-70B rung, perturbed walls
python scripts/verifier_rules.py --write && python scripts/ladder_analysis.py
sbatch slurm/stage2.sh                          # stage-2 generator, K candidates, selection
sbatch --export=ALL,STAGE=3 slurm/stage2.sh     # stage-3 generator
sbatch slurm/compose.sh                         # composition from stage-2 candidates
sbatch --export=ALL,IN=final3_gen3 slurm/compose.sh
sbatch slurm/fixes.sh                           # weighted verifier + held-out solvers (stage 2)
sbatch --export=ALL,SETS="final3_gen3 final3_gen3_comp" slurm/fixes.sh
sbatch slurm/more_plays.sh                      # ablation: 6 plays per solver on OCW
```

Analyses (local, from the pulled outputs):

| Script | Output |
| --- | --- |
| `scripts/final_comparison.py [--novel]` | `outputs/final/comparison[_novel].json` |
| `scripts/heldout_check.py` | `outputs/final/heldout.json` |
| `scripts/misdirection_control.py --sets …` | `outputs/difficulty/misdirection_control.json` |
| `scripts/false_reject_analysis.py` | `outputs/verifier/false_reject_analysis.json` |
| `scripts/compare_difficulty.py`, `scripts/difficulty_forest.py` | `outputs/difficulty/measure_comparison.json`, `forest_report*.json` |
| `scripts/make_llm_rater_pack.py`, `scripts/llm_judge_analysis.py` | external-solver pack (30 composed boards, blind solve + rating) and its analysis |
| `scripts/plot_poc.py --name poc` | `outputs/figures/` |
| `scripts/export_generated_web.py` | generated sets for the viewer |

**Response cache.** Every LLM answer is cached in `outputs/cache/llm_cache.sqlite`. SQLite locking
does not hold across nodes on a shared filesystem, so each job works on a node-local copy and merges
new rows back under a lock on exit (`scripts/cache_sync.py`). vLLM binds ports with `SO_REUSEPORT`,
so `slurm/lib.sh` offsets every port per job and refuses a port that already answers.

## Verifier design notes

- **A fit is a judge vote or a code check.** A word needs 3 of 3 judge votes to fit any group other
  than its own. In its own group the chosen rule (`outputs/verifier/rule.json`) needs 3 of 4 votes
  (the three judges + Llama-70B); the original rule needed 2 of 3. Code checks only add fits, so a
  gap in the phrase list never rejects a good group but a real second fit is still caught.
- **Judges see one group at a time** with all 16 words shuffled, give a reason before each yes/no
  (guided JSON), and see the setter's four words as examples (OCW labels are terse: "Houses" means
  "___ House"). Without reasons the answers flipped with the example words.
- **Proposed groups** from the adversary are judged blind; every word needs 3 of 3 votes, and 2 of 3
  judges must call the link a fair, specific category.
- **Solutions are counted as distinct partitions** of the 16 words.
- **Controls** (one per failure reason, plus a known-good puzzle) run at the start of every verifier
  job; `summary.json` reports `controls_as_expected`.

## Wall Explorer

```bash
scripts/serve_viewer.sh             # http://localhost:8000 (PORT=... to change)
```

Browse OCW and the generated sets, filter by split, season or verdict, view a board or its solution,
play it under Connections rules, and inspect the verifier's votes, red herrings and alternative
groups. Keys: `j`/`k` next/previous, `b`/`s`/`p`/`v` board/solution/play/verify, `/` search.
URLs are shareable (`#/walls/ocw/3d3c/solution`). The viewer reads `web/data/`, written by
`scripts/prepare_ocw.py`, the verifier jobs and `scripts/export_generated_web.py`.
