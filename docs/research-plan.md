# Research plan and handover

## Where to resume

The repository has a command recorder and tests. No model has been evaluated. Bring the agreed decisions from *MSc Thesis*, *MSc Thesis Continuation_1* and *MSc Thesis Continuation_2* into this file. Record the source of each decision and flag any conflicts for review.

## Decisions to recover

| Decision | What we need to know |
| --- | --- |
| Question | What claim will we test, and what outcome would count against it? |
| Method | What changes between the proposed approach and the baseline? |
| Baseline | Which implementation, version and weights form the comparison? |
| Data or simulator | Which version, tasks, splits and access conditions apply? |
| Evaluation | What is the primary metric, its direction, unit, denominator and failure rule? |
| Resources | What hardware, time and storage are available? |

## Proposed first experiment

1. Write down the baseline inputs and expected outputs. Check the metric against a tiny example calculated by hand, including a failure case.
2. Run the baseline on a small development sample. Inspect a prediction and follow it through the metric calculation. Keep final evaluation data separate.
3. Repeat the command and compare outputs. Document any variation. Treat this as a pipeline check only.

## Before reporting a comparison

Define the evaluation protocol before looking at final outcomes. Record the data version and split, code revision, dependency versions, hardware, configuration, seeds, trial count and how failures will be handled. Keep conditions comparable across methods. Retain individual outcomes and report uncertainty appropriate to the independent units of analysis.

For each reported number, link the run records, analysis command and reviewed results table. Explain what the evidence supports and what remains uncertain. Keep negative findings and failed attempts visible.

## Session log

| Milestone | Evidence | Next action |
| --- | --- | --- |
| Project setup | Recorder and tests in the repository | Recover the agreed thesis plan and identify the smallest baseline run |
