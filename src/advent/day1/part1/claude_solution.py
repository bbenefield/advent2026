import math
from pathlib import Path

import polars as pl

INPUT = Path(__file__).parents[1] / "input.txt"


def solve(path: Path) -> int:
    top_three = (
        pl.read_lines(path, name="id")
        .select(pl.col("id").str.strip_chars())
        .filter(pl.col("id") != "")
        .select(pl.col("id").cast(pl.Int64))
        .group_by("id")
        .len()
        .sort(["len", "id"], descending=[True, True])  # tie-break: larger id wins
        .head(3)
        .get_column("id")
        .to_list()
    )
    return math.prod(top_three)


if __name__ == "__main__":
    print(solve(INPUT))