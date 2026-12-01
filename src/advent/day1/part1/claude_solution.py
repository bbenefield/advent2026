"""Compute the product of the three most frequent IDs in a puzzle input file.

The input is a plain-text file with one integer ID per line. Surrounding
whitespace on each line is ignored, and so are blank lines. IDs are ranked by
how often they occur, most first, and the three most frequent are multiplied
together.

Primary exports:
    most_frequent_product: Read an ID file and return the product.
    INPUT: Default path to the puzzle input, one directory above this file.

Dependencies:
    polars: Used to parse lines and count how often each ID occurs.

I/O and side effects:
    Reads ``input.txt`` from disk. When run as a script, prints the result to
    stdout.
"""

import math
from pathlib import Path

import polars as pl

# Anchored to this file's location, not the working directory, so the script
# runs the same way from any directory. resolve() normalizes a relative or
# symlinked __file__ before walking up to the parent directory.
INPUT: Path = Path(__file__).resolve().parents[1] / "input.txt"


def _id_counts(path: Path) -> pl.DataFrame:
    """Return one row per distinct ID, with columns ``id`` and ``len`` (its count)."""
    return (
        pl.read_lines(path, name="id")
        # Strip before counting so "123", "123 " and "123\r" (CRLF input)
        # are counted as one ID instead of three.
        .select(pl.col("id").str.strip_chars())
        # Drop blank lines (e.g. a trailing newline) before the integer cast,
        # which would otherwise fail on an empty string.
        .filter(pl.col("id") != "")
        .select(pl.col("id").cast(pl.Int64))
        .group_by("id")
        .len()
    )


def most_frequent_product(path: Path) -> int:
    """Return the product of the three most frequent IDs in a file.

    Each line is stripped of surrounding whitespace, and blank lines are
    dropped. The remaining values are parsed as 64-bit integers and grouped
    by value. IDs are ordered by occurrence count, descending. Ties on count
    go to the larger ID, so the result is deterministic.

    If the file has fewer than three distinct IDs, all of them are
    multiplied. An empty file returns 1, the empty product.

    Args:
        path: Path to a text file with one integer ID per line.

    Returns:
        The exact product of the selected IDs, as an arbitrary-precision
        Python int.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        polars.exceptions.InvalidOperationError: If a non-blank line cannot
            be parsed as a 64-bit integer.

    Example:
        Given a file whose lines are ``5, 3, 5, 7, 3, 5, 9``, the counts are
        5 -> 3, 3 -> 2, 7 -> 1, 9 -> 1. Both 7 and 9 tie for third; the
        tie-break picks 9, so the result is ``5 * 3 * 9 == 135``.
    """
    top_three = (
        _id_counts(path)
        # group_by output order is not guaranteed, so a tie at third place
        # would otherwise pick a different ID from run to run. The secondary
        # key on "id" makes the pick deterministic; the choice is arbitrary,
        # not puzzle-defined.
        .sort(["len", "id"], descending=[True, True])
        .head(3)
        .get_column("id")
        .to_list()
    )
    # Multiply in Python rather than with Polars' .product(): Int64 wraps
    # silently past ~9.2e18, while Python ints never overflow.
    return math.prod(top_three)


if __name__ == "__main__":
    print("most frequent: ", most_frequent_product(INPUT))