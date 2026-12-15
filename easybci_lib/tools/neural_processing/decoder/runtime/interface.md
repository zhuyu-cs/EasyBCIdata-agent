# Deep decoder interface (decoder-guided search)

EasyBCI trains and evaluates a frozen deep decoder through two scripts. The
architecture and training recipe stay the user's; EasyBCI only chooses the
preprocessing and owns the data split.

## train

    python train.py --train <dir> --val <dir> --out <checkpoint> [--max-epochs N]

- `<dir>` holds one pickle per input file: `epochs` (trials × channels × samples,
  float32), `labels`, `frequency`, `channels`, `trial_index`, `file_id`.
- Fit only on `--train`. `--val` may be used for early stopping: it holds the
  latest 20% (per class) of the training trials, never test trials.
- `--max-epochs` is passed for cheap screening runs; honour it when given.
- Seed: read `EASYBCI_SEED` and seed every random generator with it.
- Write the trained model to `<checkpoint>`.

## eval

    python eval.py --data <dir> --ckpt <checkpoint> --out <predictions.json>

- `<dir>` has the same pickles **without `labels`**.
- Write `{"predictions": [...]}`: one prediction per trial, files in name order,
  trials in file order. EasyBCI computes the score (accuracy for
  classification, R² for regression; balanced accuracy is reported alongside).

## Smoke run

Before the user is asked to confirm the search, EasyBCI trains one epoch on
about 16 training trials and predicts 8 other training trials (test trials are
not touched). A failing script, a missing checkpoint, a wrong
prediction count or predictions that are not training labels stop the search
with `deep_interface_mismatch`, the command that was run and the stderr tail.

## Adapter

Scripts with another command line are wrapped by an `adapter.py` that EasyBCI
writes and the user approves. It is called as `adapter.py train <train args>`
and `adapter.py eval <eval args>` and may only convert data formats and
arguments. Its sha256 is frozen with the user's files; a changed file fails
the search.

## What EasyBCI cannot check

A script that reads data other than the directories it is given is not
detected at run time; the search report states that the result relies on the
scripts following this interface.
