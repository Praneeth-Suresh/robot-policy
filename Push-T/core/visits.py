"""Episode-sequence runner with visit-indexed metrics and resume (issue #25).

``run_visits(labels, visit_fn, log_path)`` runs a sequence such as ``A B A C B A``. The
caller's ``visit_fn(label, state) -> (metrics, state)`` runs one episode and returns
whatever method state should carry to the next visit (weights, a world model, a buffer).
Each completed visit appends one JSON line to ``log_path`` with its index, label and
visit-kind flags. If the log already holds visits, the run resumes after them; ``state``
is then the caller's responsibility to restore (``on_resume(rows) -> state``).
"""

import json
from pathlib import Path

__all__ = ["visit_flags", "run_visits"]


def visit_flags(labels):
    """Per visit: ``first_visit``, ``return_visit`` and ``new_object`` (same thing as first),
    plus ``visit_number`` for the label, so first versus return metrics can be grouped."""
    seen = {}
    rows = []
    for index, label in enumerate(labels):
        seen[label] = seen.get(label, 0) + 1
        rows.append({"visit": index, "label": label, "visit_number": seen[label],
                     "first_visit": seen[label] == 1, "return_visit": seen[label] > 1,
                     "new_object": seen[label] == 1})
    return rows


def _read_log(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_visits(labels, visit_fn, log_path, state=None, on_resume=None):
    """Run the labelled sequence, appending a row per visit; returns all rows."""
    path = Path(log_path)
    rows = _read_log(path)
    flags = visit_flags(labels)
    for done, row in zip(rows, flags, strict=False):
        if done["label"] != row["label"]:
            raise ValueError(f"log {path} does not match the sequence at visit {row['visit']}")
    if len(rows) > len(labels):
        raise ValueError(f"log {path} has more visits than the sequence")
    if rows and on_resume is not None:
        state = on_resume(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    for row in flags[len(rows):]:
        metrics, state = visit_fn(row["label"], state)
        entry = {**row, **metrics}
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
        rows.append(entry)
    return rows
