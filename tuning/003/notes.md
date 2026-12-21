# Tuning 003 notes

## Purpose

An exploratory v2 session used to exercise the training, tuning, and reporting
workflow and identify promising settings. The main goal was to establish a
comparison pipeline for later architecture experiments, rather than produce a
complete controlled study. This is a selected snapshot of that experimentation.

## Session status

The session was manually cancelled after 11 completed runs out of 20. `runs.json`
records the interrupted run as failed and the eight unstarted runs as pending.
The interrupted entry links to `runs/031-tune-003`, so the regenerated report
includes its partial metrics. Here, failed denotes cancellation, not a model or
training error. No remaining configurations were executed.

The saved reports can be reviewed from this snapshot. Individual run folders
and checkpoints remain outside Git, so regenerating the reports requires those
local artifacts.

Generate the report from the project directory with:

```bash
python report.py --session tuning/003
```

## Selected results

Lower validation loss is better. Times are total recorded training durations,
not time to the best checkpoint. Width means embedding dimension.

| Run | Width | Layers | Heads | Peak learning rate | Steps | Best validation loss | Total time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 021 | 128 | 2 | 4 | 0.001 | 6,000 | 3.922 | 7.0 min |
| 030 | 128 | 8 | 2 | 0.001 | 2,000 | 3.951 | 8.5 min |
| 022 | 128 | 2 | 8 | 0.001 | 4,000 | 3.980 | 7.2 min |
| 023 | 128 | 8 | 4 | 0.001 | 2,000 | 3.985 | 8.8 min |
| 029 | 64 | 2 | 4 | 0.001 | 6,000 | 4.252 | 5.1 min |

## Findings

- **Run 021 is the strongest completed result.** It achieved the lowest best
  validation loss with approximately 692,000 parameters. Its best checkpoint
  was at step 5,000.
- **Increasing width helped in a controlled comparison.** Runs 021 and 029
  have matching recorded training settings apart from embedding dimension.
  Increasing width from 64 to 128 reduced best validation loss from 4.252 to
  3.922, for about two additional minutes of training.
- **Extra depth has not justified its cost in these results.** Run 030 used
  approximately 1.88 million parameters, took longer than 021, and achieved a
  slightly worse validation loss. Their training schedules differ, so this
  does not isolate the effect of depth.
- **Run 021 shows mild late overfitting.** Validation loss increased from its
  best value of 3.922 at step 5,000 to 3.934 at step 6,000 while training loss
  continued falling. Prefer its best checkpoint over its final weights.
- **The smallest learning rate appears too slow for the tested budget.** Run
  027 used a peak learning rate of 0.0001 for 2,000 steps and finished with
  training loss 5.836 and validation loss 5.866. This suggests insufficient
  learning within that budget; it does not establish that the learning rate
  is unsuitable for longer training.
- **The interrupted run is still inconclusive.** Run 031 reached step 2,500,
  with validation loss 4.505 and still improving. Its final statistics were
  not saved, so the zero tokens and null duration in `run_stats.json` should
  not be interpreted as actual training measurements.

## Interpretation and next experiment

A wider, shallow model is the most promising direction from this session.
Use run 021 as the baseline: embedding dimension 128, two layers, four heads,
and 6,000 training steps. Vary only the peak learning rate while keeping the
other settings fixed to make the next comparison easier to interpret.

All completed runs used training seed 0. Small differences between the top
runs are provisional until repeated with additional seeds. Most configurations
also changed several settings together, so the ranking alone cannot establish
which individual setting caused an improvement. The matched width comparison
provides stronger evidence than the precise ordering of the top runs.
