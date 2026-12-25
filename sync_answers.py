"""Append previous daily Wordle answers from the NYT game endpoint."""

import json
import re
import time
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ANSWERS_FILE = Path(__file__).with_name("past-answers.txt")
ENDPOINT = "https://www.nytimes.com/svc/wordle/v2/{}.json"


def sync_answers(path, today):
    original = path.read_bytes()
    lines = original.decode("utf-8").splitlines()
    last_entry = lines[-1].split() if lines else []
    if len(last_entry) != 2:
        raise ValueError("The last answer must have a date in YYYY-MM-DD format.")
    last_date = date.fromisoformat(last_entry[0])
    yesterday = today - timedelta(days=1)
    if last_date >= yesterday:
        print(f"Answer history is already current through {last_date}.")
        return

    entries = []
    day = last_date + timedelta(days=1)
    print(f"Fetching NYT Wordle answers for {day} through {yesterday}...", flush=True)
    while day <= yesterday:
        try:
            with urlopen(ENDPOINT.format(day), timeout=15) as response:
                data = json.load(response)
            solution = data.get("solution") if isinstance(data, dict) else None
            if (not isinstance(solution, str) or not re.fullmatch("[a-zA-Z]{5}", solution)
                    or data.get("print_date") != day.isoformat()):
                raise ValueError("expected a dated five-letter answer")
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not retrieve the answer for {day}: {error}") from error

        entries.append(f"{day} {solution.upper()}")
        day += timedelta(days=1)
        if day <= yesterday:
            time.sleep(0.15)

    newline = b"\r\n" if b"\r\n" in original else b"\n"
    updated = newline.join([original.rstrip(b"\r\n"), *(entry.encode("ascii") for entry in entries), b""])
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        temporary_path.write_bytes(updated)
        if path.read_bytes() != original:
            raise ValueError("The answer file changed during the sync. Run the sync again.")
        temporary_path.replace(path)
    print(f"Added {len(entries):,} daily answers through {yesterday}.")


if __name__ == "__main__":
    try:
        sync_answers(ANSWERS_FILE, date.today())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
