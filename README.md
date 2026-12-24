# wear-on-watch: activity recognition that fits the watch that recorded it

The [WEAR dataset](https://mariusbock.github.io/wear/) (Bock, Kuehne, Van Laerhoven, Moeller, IMWUT 2024)
has people doing 18 outdoor workouts with a Bangle.js smartwatch on each wrist and ankle. Those watches
have a 64 MHz processor, 512 kB of flash and 64 kB of RAM.

**Question:** how little sensing and how small a model are enough to recognise the workouts on the watch
itself, and *which activities and people* pay for the savings?

## What is compared

| Axis | Options |
|---|---|
| Watches | all four; right wrist + right ankle; right wrist only (what one normal smartwatch can do alone) |
| Sampling rate | 50, 25, 10 Hz (groups of samples averaged) |
| Model size | full; 50 % and 75 % of filters pruned, then fine-tuned |
| Control | the same small sizes trained from scratch, with the same total number of epochs |
| Precision | float32 and int8 |

## Results

18 people, 6 people-disjoint folds, 1-second windows, int8 models. Scores are macro-F1 over 19 classes, averaged over
people, with recordings used exactly as distributed. Brackets: 95 % paired-bootstrap interval over people, not
corrected for the number of comparisons. Full tables: [results/wear/summary.md](results/wear/summary.md).

| Model (int8) | Macro-F1 | Flash | RAM | Time per window (at least) |
|---|---|---|---|---|
| Four watches, 50 Hz | 62.8 | 57.5 kB | 5.9 kB | 62 ms |
| Four watches, 50 Hz, half the filters, trained small | 62.4 | 17.6 kB | 4.2 kB | 18 ms |
| Wrist + ankle, 25 Hz | 61.5 | 56.5 kB | 2.6 kB | 29 ms |
| Right wrist, 50 Hz | 50.9 | 55.9 kB | 4.1 kB | 57 ms |
| Right wrist, 25 Hz | 51.1 | 56.0 kB | 2.3 kB | 29 ms |

1. **Every model fits the watch.** Int8 costs at most 0.3 points.
2. **25 Hz is enough.** On one wrist, halving the rate halves the compute with no measurable loss (+0.2 [-0.3, +0.8]).
   10 Hz costs 2.4 points [1.4, 3.3].
3. **Pruning lost to simply training a small model**, at both sizes and for both sensor setups (by 2.1 to 9.4 points).
   This is one-shot L1 pruning with 10 fine-tuning epochs; gradual pruning might do better.
4. **Small size has a price.** A DeepConvLSTM trained the same way on four watches scores 67.9, which is 5.1 points
   [3.2, 7.0] above the float32 WatchNet. It has about 574,000 weights, so it would not fit in 512 kB of flash even at one
   byte per weight.
5. **One wrist loses the stretches.** They drop by 23 to 41 points, while plain jogging does not change.

![](results/wear/activities.png)

### One wrongly worn watch matters more than any compression

`sbj_9` scored 6.5 with four watches but 53.6 with one, which makes no sense for a working setup. Comparing the average
sensor direction per activity across people pointed to `sbj_9` and `sbj_2`. Both were then tested for mounting mistakes,
using the trained models without retraining (`scripts/06_mounting.py`):

| Person | As recorded | Change applied | After |
|---|---|---|---|
| `sbj_9`, four watches | 6.5 | left ankle watch turned by 180 degrees | 56.9 |
| `sbj_2`, four watches | 44.8 | left and right wrist swapped | 80.3 |
| `sbj_2`, right wrist only | 31.9 | left and right wrist swapped | 60.9 |

For all 17 other people, turning the left ankle watch made the four-watch score worse; swapping the wrists did so for 16 of
the other 17 (the exception is `sbj_9`, 6.5 to 8.7). Full table: [results/wear/mounting.md](results/wear/mounting.md).

The same test shows how fragile the models are. With one watch turned upside down, the average four-watch score falls from
62.8 to between 10.3 (right ankle) and 43.1 (left wrist). That is worse than using one correctly worn watch (50.9).

This suggests, but does not prove, that one watch was worn upside down and two were swapped in these recordings. It has
not been confirmed by the dataset authors. The main results are **not** corrected for it. `sbj_5` also scores low (43.3), for reasons
not yet explained. Without `sbj_9`, four watches
reach 66.1 and beat wrist + ankle by 4.8 points [3.0, 6.4]; with `sbj_9` that difference is hidden (1.5 [-5.9, 6.1]).

## How it works

1. **Model.** `WatchNet`: four 1-D convolutions, an average over time, one linear layer (about 54,000 weights).
   Input is a 1-second window, 50 % overlap.
2. **Fair testing.** Cross-validation over *people*: nobody is in both training and test. Training runs for a
   fixed number of epochs, so test people never influence when it stops. Only `sbj_0` to `sbj_17` are used,
   because the extra test recordings include two people who are already among them.
3. **Compression.** Structured pruning (L1 norm, filters physically removed) and post-training int8
   quantisation, both written by hand in `wearwatch/compress.py`.
4. **On the watch.** `c/engine.c` is a small int8 inference engine in plain C: no libraries, no `malloc`.
   It is compiled for the Cortex-M4 and the resulting machine code is run in an emulator. Python, PC and
   Cortex-M4 must give **identical numbers for every class**, or the script stops.
5. **Statistics.** One macro-F1 per person, then a paired bootstrap over people, because windows from
   the same person are not independent.

## Set up (macOS, VS Code)

Needs Python 3.10 or newer.

```bash
cd wear-on-watch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Get the data

Open the download link on the [WEAR page](https://mariusbock.github.io/wear/). The full set is over 200 GB, but
only the inertial CSV files are needed: folder `raw/inertial/50hz`, files `sbj_0.csv` to `sbj_17.csv`.
**Do not download the video or `processed` folders.** Put the files in `data/wear/`.

```bash
python scripts/02_check_data.py
```

## Run

```bash
python scripts/03_run.py --quick      # does it run? (writes to a separate folder)
python scripts/03_run.py              # full run; can be stopped and restarted
python scripts/04_to_watch.py         # C code, Cortex-M4 check, flash / RAM / instructions
python scripts/05_report.py           # results/wear/summary.md and figures
python scripts/06_mounting.py         # upside-down and swapped watches, no retraining
python scripts/03_run.py --reference  # optional: adds a DeepConvLSTM for comparison, then rerun 05
```

No data yet? `python scripts/01_fake_data.py`, then add `--data data/fake` to each command. Everything it
produces is stamped as synthetic.

## Limits

- The Cortex-M4 code runs in an **emulator, not on a real watch**. It counts instructions, not clock cycles, so
  the milliseconds are lower bounds, and energy is not measured.
- RAM covers the model and its input window, not the watch firmware.
- `sbj_10` has no left-wrist signal for 26 % of the recording. The gap is filled with zeros, which affects only the
  four-watch models.
- The four-watch model assumes the other three watches send their data by radio. That cost is not modelled.
- Lower sampling rates are simulated by averaging 50 Hz data, not recorded by a slower sensor.
- One training seed by default, and 6 folds of 3 people instead of the paper's leave-one-person-out
  (`--folds 18`), so scores are not directly comparable with the published ones.

## Licence

Code: MIT. WEAR is CC BY-NC-SA 4.0: the data, and models trained on it, are not in this repository.
