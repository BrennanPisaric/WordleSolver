# Wordle Solver

Wordle Solver is a Python command-line tool for playing Wordle and benchmarking a guessing strategy against historical answers. It starts with `salet` and uses a decision tree to pick the next guess from the feedback on each tile.

The solver filters the dictionary to words consistent with the feedback, accounting for repeated letters. With more than 12 candidates, it uses information entropy to favor guesses that split the remaining possibilities. With 4 to 12 candidates, it minimizes the size of the largest possible feedback group. Historical answers help break ties and are preferred when three or fewer candidates remain.

## Setup

Open a terminal in the repository root. The project uses Python 3.12, and the script reads its word lists and tree relative to the current working directory.

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python WordleSolver.py
```

**Windows**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe WordleSolver.py
```

The script loads `wordle_tree.pkl` at startup. If the file is missing, it builds the tree, benchmarks it, displays the results chart, and saves a new cache before showing the menu. Close the chart window to continue.

## Menu options

1. **Play Live Game.** Enter each suggested word in Wordle, then type the five tile values from left to right using `0` for gray, `1` for yellow, and `2` for green. For example, `20100` means green, gray, yellow, gray, gray. Enter `22222` when the guess solves the game. The board shows previous guesses and their feedback. Set the `NO_COLOR` environment variable to use plain-text tiles. The main menu reappears when the game ends.
2. **Run Full Test/Benchmark.** Rebuild the tree in memory and simulate up to six guesses for each historical answer. The script reports the number solved, accuracy, and average guesses, counting unsolved games as seven guesses for the average. It also shows a chart of guess counts. Close the chart and press Enter to return to the main menu. Start the script with `--verbose` to see each guess and the list of unsolved words.
3. **Exit.** Close the program.

## Update the answer history

`python WordleSolver.py` automatically syncs missing answers from the [NYT Wordle game endpoint](https://www.nytimes.com/svc/wordle/v2/2026-05-01.json) on startup. It fetches missing dates through yesterday in your local time and updates `past-answers.txt` after all requested dates are retrieved. If the sync fails, the solver uses the saved history. To update the file without opening the solver, run `python sync_answers.py`.

Older entries use one word per line. The May 1, 2026 starting point and subsequent entries use `YYYY-MM-DD WORD`, so repeated solutions can be recorded under their own dates. The solver reads both formats.

## Project files

| File | Purpose |
| --- | --- |
| `WordleSolver.py` | Feedback scoring, decision-tree construction, live play, and benchmarking. |
| `valid-wordle-words.txt` | Five-letter words used as the starting candidate pool. |
| `past-answers.txt` | Historical answers used for benchmarking and prioritizing candidates. |
| `sync_answers.py` | Downloads missing daily answers from NYT. |
| `wordle_tree.pkl` | Precomputed decision tree used at startup. |
| `requirements.txt` | Python dependencies. pandas reads the word lists and Matplotlib plots the benchmark results. |
