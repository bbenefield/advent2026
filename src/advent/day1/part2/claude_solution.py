import math
from pathlib import Path

import polars as pl

INPUT = Path(__file__).resolve().parents[1] / "input.txt"


def least_frequent_product(path: Path) -> int:
    bottom_three = (
        pl.read_lines(path, name="id")
        .select(pl.col("id").str.strip_chars())
        .filter(pl.col("id") != "")
        .select(pl.col("id").cast(pl.Int64))
        .group_by("id")
        .len()
        .sort(["len", "id"], descending=[False, True])
        .head(3)
        .get_column("id")
        .to_list()
    )
    return math.prod(bottom_three)


if __name__ == "__main__":
    print(least_frequent_product(INPUT))