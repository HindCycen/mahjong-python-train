import argparse
import zipfile
import io
import shutil
from pathlib import Path
from urllib.request import urlopen

RELEASE_URL = (
    "https://github.com/NikkeTryHard/tenhou-to-mjai/releases/download/v2.0.0"
)

YEARLY_ARCHIVES = {
    2009: (32, 8_000), 2010: (311, 80_000), 2011: (449, 115_000),
    2012: (521, 135_000), 2013: (585, 150_000), 2014: (625, 160_000),
    2015: (672, 170_000), 2016: (702, 180_000), 2017: (743, 190_000),
    2018: (760, 195_000), 2019: (751, 190_000), 2020: (958, 245_000),
    2021: (820, 210_000), 2022: (1100, 280_000), 2023: (1200, 310_000),
    2024: (1300, 335_000), 2025: (861, 197_692), 2026: (60, 13_639),
}


def human_size(mb: int) -> str:
    if mb >= 1000:
        return f"{mb / 1000:.1f}GB"
    return f"{mb}MB"


def progress_bar( downloaded: int, total: int, width: int = 40):
    if total == 0:
        return
    pct = downloaded / total
    filled = int(width * pct)
    bar = "=" * filled + " " * (width - filled)
    print(f"  [{bar}] {downloaded / 1_000_000:.1f}/{total / 1_000_000:.0f}MB", end="\r")


def download_year(year: int, output_dir: Path):
    url = f"{RELEASE_URL}/{year}.zip"
    out_path = output_dir / f"{year}.zip"
    extract_dir = output_dir / str(year)

    if out_path.exists():
        print(f"  {year}.zip already downloaded, skipping download")
    else:
        print(f"  Downloading {year}.zip ({human_size(YEARLY_ARCHIVES[year][0])})...")
        try:
            resp = urlopen(url)
            total = int(resp.headers.get("Content-Length", 0))
            chunk_size = 8192
            downloaded = 0
            buf = io.BytesIO()
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                buf.write(chunk)
                downloaded += len(chunk)
                progress_bar(downloaded, total)
            print()
            out_path.write_bytes(buf.getvalue())
            print(f"  Saved to {out_path}")
        except Exception as e:
            print(f"  Download failed: {e}")
            if out_path.exists():
                out_path.unlink()
            return

    if extract_dir.exists():
        print(f"  {extract_dir} already exists, skipping extract")
        return

    print(f"  Extracting to {extract_dir}...")
    try:
        with zipfile.ZipFile(out_path) as zf:
            zf.extractall(extract_dir)
        print(f"  Extracted {len(list(extract_dir.rglob('*')))} files")
    except Exception as e:
        print(f"  Extract failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download Tenhou Phoenix room data")
    parser.add_argument("--years", type=str, default="2021-2024",
                        help="Year range, e.g. 2021-2024")
    parser.add_argument("--output", type=str, default="data/tenhou",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "-" in args.years:
        start, end = args.years.split("-")
        years = range(int(start), int(end) + 1)
    else:
        years = [int(y) for y in args.years.split(",")]

    total_download_mb = sum(YEARLY_ARCHIVES[y][0] for y in years if y in YEARLY_ARCHIVES)
    total_games = sum(YEARLY_ARCHIVES[y][1] for y in years if y in YEARLY_ARCHIVES)
    print(f"Downloading {len(years)} years: ~{human_size(total_download_mb)}, ~{total_games:,} games")
    print(f"Output: {output_dir.resolve()}")
    print()

    for year in years:
        if year not in YEARLY_ARCHIVES:
            print(f"  Year {year} not available, skipping")
            continue
        download_year(year, output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
