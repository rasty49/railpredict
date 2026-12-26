"""Builds and executes ``notebooks/results.ipynb``. Needs the built examples."""

from __future__ import annotations

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from railpredict.config import ROOT

CELLS = [
    ("md", """# RailPredict: exploration and results

The exploration uses the **training period only**. The test month appears only as the stored result of its single evaluation."""),
    ("py", """import json

import duckdb
import pandas as pd
from IPython.display import Image

from railpredict.config import PROCESSED, REPORTS

con = duckdb.connect()
con.execute(f\"\"\"CREATE VIEW train AS SELECT * FROM '{(PROCESSED / "examples").as_posix()}/*.parquet'
WHERE split = 'train'\"\"\")
con.sql("SELECT horizon, count(*) AS examples, count(DISTINCT trip) AS trips, count(DISTINCT service_date) AS days FROM train GROUP BY 1 ORDER BY 1").df()"""),
    ("md", """## How are delays distributed?

Most delays are small, but the tail is long. This is why the mean lies far above the median, and why absolute error is the main metric."""),
    ("py", """con.sql(\"\"\"SELECT horizon, round(avg(delay), 1) AS mean, median(delay) AS median,
quantile_cont(delay, 0.9) AS p90, quantile_cont(delay, 0.99) AS p99, round(avg((delay >= 6)::INT), 2) AS late_share
FROM train GROUP BY 1 ORDER BY 1\"\"\").df()"""),
    ("md", "## What happens to a delay on the way?\n\nOn average delays grow a little, whatever their size. The larger the current delay, the less certain its future."),
    ("py", """con.sql(\"\"\"SELECT CASE WHEN origin_delay < 1 THEN '0: none' WHEN origin_delay < 6 THEN '1: 1 to 5'
WHEN origin_delay < 16 THEN '2: 6 to 15' ELSE '3: over 15' END AS current_delay,
count(*) AS examples, round(avg(delay - origin_delay), 2) AS mean_change,
median(delay - origin_delay) AS median_change, round(avg(abs(delay - origin_delay)), 2) AS mean_absolute_change
FROM train WHERE horizon = 30 GROUP BY 1 ORDER BY 1\"\"\").df()"""),
    ("md", "## Missing values\n\nEarlier stops do not exist when the forecast starts at the first or second stop."),
    ("py", """from railpredict.examples import NUMERIC

missing = con.sql("SELECT " + ", ".join(f"avg(({name} IS NULL)::INT) AS {name}" for name in NUMERIC) + " FROM train").df().T[0]
missing[missing > 0].sort_values(ascending=False).map("{:.1%}".format).to_frame("missing")"""),
    ("md", "## Test result"),
    ("py", """test = json.loads((REPORTS / "test.json").read_text())
rows = [{"horizon": int(h), "model": m["model"], "mae": m["mae"]} for h, r in test.items() for m in r["models"]]
pd.DataFrame(rows).pivot(index="model", columns="horizon", values="mae").sort_values(60, ascending=False).round(2)"""),
    ("py", """Image(REPORTS / "figures" / "improvement.png", width=800)"""),
    ("md", "## What does the model use?"),
    ("py", """Image(REPORTS / "figures" / "importance.png", width=600)"""),
    ("md", """## Do disruption patterns recur?

Hours form a continuum from calm to disrupted. k-means cuts this line into pieces but finds no separate types, and the pieces do not improve the forecast."""),
    ("py", """Image(REPORTS / "figures" / "disruption_patterns.png", width=700)"""),
    ("py", """pd.DataFrame(json.loads((REPORTS / "clusters.json").read_text())["ablation"]).T"""),
]  # fmt: skip


def main() -> None:
    make = {"md": new_markdown_cell, "py": new_code_cell}
    notebook = new_notebook(cells=[make[kind](text) for kind, text in CELLS])
    notebook.metadata.kernelspec = {"name": "python3", "display_name": "Python 3"}
    NotebookClient(notebook, timeout=300).execute()
    nbformat.write(notebook, ROOT / "notebooks" / "results.ipynb")


if __name__ == "__main__":
    main()
