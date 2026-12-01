from pathlib import Path
import polars as pl


def main(file_path: str):
    df = pl.read_lines(file_path, name="ids")
    total_count = df["ids"].value_counts(sort=True)
    top_three = total_count.head(3)
    value = top_three.select(
        pl.col("ids").str.strip_chars().cast(pl.Int64).product()
    ).item()

    print(value)


if __name__ == "__main__":
    working_dir = Path.cwd()
    file_path = working_dir / "src" / "advent" / "day1" / "input.txt"

    main(file_path)
