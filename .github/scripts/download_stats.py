#!/usr/bin/env python3
"""Record the total number of release downloads once a day, and draw it.

GitHub shows a download count for every release file but keeps no history. This script reads the
current counts, keeps one row per day in downloads.csv and draws the rows as downloads-light.svg
and downloads-dark.svg. The three files live on a side branch (stats). The main branch is never
written.

    python3 download_stats.py              in a GitHub workflow: update the branch "stats"
    python3 download_stats.py --out DIR    only write the three files into DIR, without git

Only the Python standard library is used.
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BRANCH = "stats"
CSV_NAME = "downloads.csv"
SVG_NAMES = {"light": "downloads-light.svg", "dark": "downloads-dark.svg"}
BOT = ("github-actions[bot]", "41898282+github-actions[bot]@users.noreply.github.com")

# Totals read by hand on the days before the recorder ran for the first time.
SEED = (("2026-12-30", 916), ("2026-12-31", 1097), ("2027-01-01", 1126))

THEMES = {
    "light": {"surface": "#ffffff", "border": "#e7e7e7", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "ink": "#191919", "ink2": "#666666", "series": "#257de0"},
    "dark": {"surface": "#191919", "border": "#303030", "grid": "#303030", "axis": "#474747",
             "ink": "#efefef", "ink2": "#9c9c9c", "series": "#338ced"},
}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"

# Picture size and the plot area inside it.
WIDTH, HEIGHT = 680, 300
LEFT, RIGHT, TOP, BOTTOM = 64, WIDTH - 92, 80, HEIGHT - 44

Rows = list[tuple[dt.date, int]]


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


# ---------------------------------------------------------------- the number

def fetch_total(repo: str, token: str, api: str) -> int:
    """Sum of the download counts of every file of every published release."""
    total, releases_seen, page = 0, 0, 1
    while True:
        url = f"{api}/repos/{repo}/releases?per_page=100&page={page}"
        request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                       "User-Agent": "download-stats"})
        if token:
            request.add_header("Authorization", "Bearer " + token)
        releases = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=60) as answer:
                    releases = json.load(answer)
                break
            except (urllib.error.URLError, TimeoutError) as err:
                if attempt == 2:
                    raise RuntimeError(f"the releases could not be read: {err}") from err
                time.sleep(10)
        if not isinstance(releases, list):
            raise RuntimeError("the releases answer is not a list")
        for release in releases:
            if release.get("draft"):
                continue
            releases_seen += 1
            for asset in release.get("assets", []):
                total += int(asset["download_count"])
        if len(releases) < 100:
            break
        page += 1
    if releases_seen == 0:
        raise RuntimeError("no published release was found: nothing is recorded")
    return total


# ---------------------------------------------------------------- the rows

def read_rows(path: Path) -> Rows:
    if not path.is_file():
        return [(dt.date.fromisoformat(day), total) for day, total in SEED]
    rows: Rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            rows.append((dt.date.fromisoformat(record["date"]), int(record["total"])))
    return sorted(rows)


def with_row(rows: Rows, day: dt.date, total: int) -> Rows:
    """The rows with the row of `day` set to `total`: a second run on one day replaces its row."""
    return sorted([row for row in rows if row[0] != day] + [(day, total)])


def write_rows(path: Path, rows: Rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("date", "total"))
        for day, total in rows:
            writer.writerow((day.isoformat(), total))


# ---------------------------------------------------------------- the picture

def y_axis(highest: int) -> tuple[int, int]:
    """Top of the y axis and the tick step: 1, 2 or 5 times a power of ten, at most 5 steps."""
    highest = max(highest, 1)
    power = 0
    while True:
        for factor in (1, 2, 5):
            step = factor * 10 ** power
            if highest / step <= 5:
                return step * math.ceil(highest / step), step
        power += 1


def tick_text(value: int) -> str:
    if value < 10_000:
        return f"{value:,}"
    if value < 1_000_000:
        return f"{value / 1000:g}k"
    return f"{value / 1_000_000:g}M"


def day_text(day: dt.date, year: bool = False) -> str:
    return f"{day.day} {MONTHS[day.month - 1]}" + (f" {day.year}" if year else "")


def x_ticks(first: dt.date, last: dt.date) -> list[tuple[dt.date, str]]:
    """Dates to label on the x axis: days for a short span, starts of months for a long one."""
    span = (last - first).days
    ticks: list[tuple[dt.date, str]] = []
    if span <= 45:
        step = next(s for s in (1, 2, 7, 14) if span / s <= 5)
        days = [first + dt.timedelta(days=k * step) for k in range(span // step + 1)]
        for index, day in enumerate(days):
            ticks.append((day, day_text(day, index == 0 or day.year != days[index - 1].year)))
        return ticks
    starts = []
    year, month = first.year, first.month
    while True:
        month += 1
        if month == 13:
            year, month = year + 1, 1
        if dt.date(year, month, 1) > last:
            break
        starts.append(dt.date(year, month, 1))
    every = next((m for m in (1, 2, 3, 6, 12) if len(starts) / m <= 6), 12 * math.ceil(len(starts) / 72))
    kept = [day for day in starts if (day.year * 12 + day.month - 1) % every == 0] or starts[:1]
    for index, day in enumerate(kept):
        new_year = index == 0 or day.year != kept[index - 1].year
        ticks.append((day, MONTHS[day.month - 1] + (f" {day.year}" if new_year else "")))
    return ticks


def draw(rows: Rows, theme: str) -> str:
    """The rows as one SVG line chart: total downloads over time."""
    c = THEMES[theme]
    first, last = rows[0][0], rows[-1][0]
    span = max((last - first).days, 1)
    top, step = y_axis(max(total for _, total in rows))

    def x(day: dt.date) -> float:
        if len(rows) == 1:
            return float(RIGHT)
        return LEFT + (day - first).days / span * (RIGHT - LEFT)

    def y(total: int) -> float:
        return BOTTOM - total / top * (BOTTOM - TOP)

    points = [(x(day), y(total)) for day, total in rows]
    line = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(points))
    area = f"{line} L{points[-1][0]:.1f},{BOTTOM} L{points[0][0]:.1f},{BOTTOM} Z"
    end_x, end_y = points[-1]
    last_total = rows[-1][1]
    period = (f"One point per day, {day_text(first, True)} to {day_text(last, True)}." if len(rows) > 1
              else f"First point: {day_text(last, True)}.")
    summary = (f"{last_total:,} downloads in total on {day_text(last, True)}"
               + (f", up from {rows[0][1]:,} on {day_text(first, True)}." if rows[0][1] < last_total else "."))

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'role="img" aria-labelledby="title desc" font-family="{FONT}">',
        '<title id="title">Release downloads over time</title>',
        f'<desc id="desc">Line chart. {summary}</desc>',
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="8" fill="{c["surface"]}" stroke="{c["border"]}"/>',
        f'<text x="24" y="34" font-size="16" font-weight="600" fill="{c["ink"]}">Release downloads</text>',
        f'<text x="24" y="54" font-size="12" fill="{c["ink2"]}">Total of all release files, as counted by GitHub. {period}</text>',
    ]
    for value in range(step, top + 1, step):
        out.append(f'<line x1="{LEFT}" y1="{y(value):.1f}" x2="{RIGHT}" y2="{y(value):.1f}" stroke="{c["grid"]}" stroke-width="1"/>')
    for value in range(0, top + 1, step):
        out.append(f'<text x="{LEFT - 10}" y="{y(value):.1f}" dy="0.35em" font-size="12" text-anchor="end" '
                   f'fill="{c["ink2"]}">{tick_text(value)}</text>')
    out.append(f'<line x1="{LEFT}" y1="{BOTTOM}" x2="{RIGHT}" y2="{BOTTOM}" stroke="{c["axis"]}" stroke-width="1"/>')
    ticks = x_ticks(first, last) if len(rows) > 1 else [(last, day_text(last, True))]
    for day, text in ticks:
        out.append(f'<text x="{x(day):.1f}" y="{BOTTOM + 22}" font-size="12" text-anchor="middle" fill="{c["ink2"]}">{text}</text>')
    if len(rows) > 1:
        out.append(f'<path d="{area}" fill="{c["series"]}" fill-opacity="0.1"/>')
        out.append(f'<path d="{line}" fill="none" stroke="{c["series"]}" stroke-width="2" stroke-linejoin="round" '
                   f'stroke-linecap="round"/>')
    out.append(f'<circle cx="{end_x:.1f}" cy="{end_y:.1f}" r="5" fill="{c["series"]}" stroke="{c["surface"]}" stroke-width="2"/>')
    out.append(f'<text x="{end_x + 12:.1f}" y="{end_y:.1f}" dy="0.35em" font-size="14" font-weight="600" '
               f'fill="{c["ink"]}">{last_total:,}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_files(folder: Path, day: dt.date, total: int) -> Rows:
    """Bring downloads.csv and the two pictures in `folder` up to date."""
    rows = read_rows(folder / CSV_NAME)
    if rows and rows[-1][0] < day and total < rows[-1][1]:
        say(f"note: the total fell from {rows[-1][1]} to {total} (a release file was removed or replaced)")
    rows = with_row(rows, day, total)
    write_rows(folder / CSV_NAME, rows)
    for theme, name in SVG_NAMES.items():
        (folder / name).write_text(draw(rows, theme), encoding="utf-8", newline="\n")
    return rows


# ---------------------------------------------------------------- the branch

def git(*args: str, cwd: Path) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True)
    if done.returncode:
        raise RuntimeError(f"git {args[0]} failed: {(done.stderr or done.stdout).strip()[-400:]}")
    return done.stdout


def update_branch(day: dt.date, total: int) -> None:
    """Commit the three files to the side branch and push it. Fetch and push run in the checkout
    the workflow made, so they use its sign-in; the files are written in a separate work folder."""
    root = Path(git("rev-parse", "--show-toplevel", cwd=Path.cwd()).strip())
    work = Path(tempfile.mkdtemp(prefix="stats-"))
    if git("ls-remote", "--heads", "origin", BRANCH, cwd=root).strip():
        git("fetch", "--quiet", "--depth=1", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}", cwd=root)
        git("worktree", "add", "--quiet", "-B", BRANCH, str(work), f"origin/{BRANCH}", cwd=root)
    else:
        say(f'the branch "{BRANCH}" does not exist yet: it starts now')
        git("worktree", "add", "--quiet", "--orphan", "-b", BRANCH, str(work), cwd=root)
    try:
        rows = write_files(work, day, total)
        git("add", "--", CSV_NAME, *SVG_NAMES.values(), cwd=work)
        if not git("status", "--porcelain", cwd=work).strip():
            say(f"{day}: {total} downloads, already recorded: nothing to commit")
            return
        git("-c", f"user.name={BOT[0]}", "-c", f"user.email={BOT[1]}", "commit", "--quiet",
            "-m", f"downloads {day}: {total}", cwd=work)
        git("push", "--quiet", "origin", f"refs/heads/{BRANCH}:refs/heads/{BRANCH}", cwd=root)
        say(f"{day}: {total} downloads recorded ({len(rows)} days on the branch \"{BRANCH}\")")
    finally:
        git("worktree", "remove", "--force", str(work), cwd=root)


def main() -> int:
    parser = argparse.ArgumentParser(description="Record the total release downloads of one day and draw the chart.")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""), help="owner/name of the repository")
    parser.add_argument("--out", type=Path, help="write the files into this folder and do not use git")
    parser.add_argument("--date", type=dt.date.fromisoformat, help="day of the row (default: today, UTC)")
    parser.add_argument("--total", type=int, help="use this total and do not ask GitHub (for tests)")
    args = parser.parse_args()
    day = args.date or dt.datetime.now(dt.timezone.utc).date()
    try:
        if args.total is not None:
            total = args.total
        else:
            if not args.repo:
                parser.error("--repo is needed (or GITHUB_REPOSITORY)")
            total = fetch_total(args.repo, os.environ.get("GITHUB_TOKEN", ""),
                                os.environ.get("GITHUB_API_URL", "https://api.github.com"))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            rows = write_files(args.out, day, total)
            say(f"{day}: {total} downloads; {len(rows)} days written to {args.out}")
        else:
            update_branch(day, total)
    except (RuntimeError, ValueError, KeyError, OSError) as err:
        say(f"error: {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
