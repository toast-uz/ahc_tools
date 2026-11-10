#!python

import argparse
import csv
import json
import os
import re
from datetime import datetime

import bs4
import requests

DEFAULT_COOKIE_JSONL_PATH = os.path.expanduser(
    "~/Library/Application Support/cargo-compete/cookies.jsonl"
)
DEFAULT_OUT_DIR = "standings"


def get_contest_name() -> str:
    return os.path.basename(os.getcwd())


def load_atcoder_cookies(cookie_jsonl_path: str) -> dict[str, str]:
    if not os.path.isfile(cookie_jsonl_path):
        raise FileNotFoundError(f"Cookie file not found: {cookie_jsonl_path}")

    cookies: dict[str, str] = {}
    with open(cookie_jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            domain = entry.get("domain", "")
            if isinstance(domain, dict):
                domain_text = " ".join(str(v) for v in domain.values())
            else:
                domain_text = str(domain)
            if "atcoder.jp" not in domain_text:
                continue

            raw_cookie = entry.get("raw_cookie", "")
            cookie_pair = raw_cookie.split(";", 1)[0].strip()
            if "=" not in cookie_pair:
                continue
            name, value = cookie_pair.split("=", 1)
            cookies[name] = value

    if not cookies:
        raise RuntimeError(f"No usable AtCoder cookies in {cookie_jsonl_path}")
    return cookies


def download_standings_json(
    contest_name: str,
    cookies: dict[str, str],
    standings_view: str = "auto",
) -> tuple[str, str]:
    urls = {
        "with-ai": f"https://atcoder.jp/contests/{contest_name}/standings/with_ai/json",
        "standard": f"https://atcoder.jp/contests/{contest_name}/standings/json",
    }
    if standings_view == "auto":
        views = ("with-ai", "standard")
    elif standings_view in urls:
        views = (standings_view,)
    else:
        raise ValueError(f"Unknown standings view: {standings_view}")

    for view in views:
        response = requests.get(urls[view], cookies=cookies, timeout=30)
        if response.status_code == 404 and standings_view == "auto" and view == "with-ai":
            continue
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            if standings_view == "auto" and view == "with-ai":
                continue
            raise
        if not isinstance(payload, dict) or "StandingsData" not in payload:
            if standings_view == "auto" and view == "with-ai":
                continue
            raise ValueError(f"Unexpected standings response from {urls[view]}")
        return response.text, view

    raise RuntimeError(f"No standings endpoint is available for {contest_name}")


def download_my_submissions(contest_name: str, cookies: dict[str, str]) -> str:
    url = f"https://atcoder.jp/contests/{contest_name}/submissions/me"
    response = requests.get(url, cookies=cookies, timeout=30)
    response.raise_for_status()
    return response.text


def parse_my_submissions(html_text: str) -> list[list[str]]:
    soup = bs4.BeautifulSoup(html_text, "html.parser")
    # Find the table that contains submissions
    # Usually it's the main table with class "table-bordered" or similar, 
    # but simplest is just finding the first table inside table-responsive or just 'table'
    table = soup.find("table")
    if not table:
        return []

    rows = []
    # Header - fixed columns based on standard AtCoder format
    header = [
        "Submission Time",
        "Task",
        "User",
        "Language",
        "Score",
        "Code Length",
        "Status",
        "Exec Time",
        "Memory",
        "Submission ID"
    ]
    rows.append(header)
    
    tbody = table.find("tbody")
    if not tbody:
        return rows

    for tr in tbody.find_all("tr"):
        cols = tr.find_all("td")
        if len(cols) < 10:
            continue
        
        # 0: Time
        time_str = cols[0].get_text(strip=True)
        # 1: Task
        task_str = cols[1].get_text(strip=True)
        # 2: User
        user_str = cols[2].get_text(strip=True)
        # 3: Language
        lang_str = cols[3].get_text(strip=True)
        
        # 4: Score (often has data-id attribute)
        score_cell = cols[4]
        score_str = score_cell.get_text(strip=True)
        sub_id = score_cell.get("data-id", "")
        
        # If data-id not in score cell, try to find it in detail link
        if not sub_id:
            detail_link = cols[9].find("a")
            if detail_link:
                href = detail_link.get("href")
                # href format: /contests/{contest}/submissions/{id}
                match = re.search(r"/submissions/(\d+)", href)
                if match:
                    sub_id = match.group(1)

        # 5: Code Length
        len_str = cols[5].get_text(strip=True)
        # 6: Status
        status_str = cols[6].get_text(strip=True)
        # 7: Exec Time
        exec_time_str = cols[7].get_text(strip=True)
        # 8: Memory
        memory_str = cols[8].get_text(strip=True)
        
        row = [
            time_str,
            task_str,
            user_str,
            lang_str,
            score_str,
            len_str,
            status_str,
            exec_time_str,
            memory_str,
            sub_id
        ]
        rows.append(row)
    return rows


def save_my_submissions(rows: list[list[str]], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "my_submissions.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return path


def save_standings(text: str, out_dir: str, view: str = "standard") -> str:
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    suffix = "_with_ai" if view == "with-ai" else ""
    path = os.path.join(out_dir, f"standings{suffix}_{timestamp}.json")
    with open(path, "w") as f:
        f.write(text)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AtCoder standings json with cookie.")
    parser.add_argument("--contest", default=get_contest_name(), help="Contest name (default: cwd basename)")
    parser.add_argument("--cookie-path", default=DEFAULT_COOKIE_JSONL_PATH, help="Path to cookies.jsonl")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument(
        "--standings-view",
        choices=("auto", "standard", "with-ai"),
        default="auto",
        help="Standings endpoint (auto prefers with_ai and falls back to standard)",
    )
    args = parser.parse_args()

    cookies = load_atcoder_cookies(args.cookie_path)
    standings, standings_view = download_standings_json(
        args.contest,
        cookies,
        args.standings_view,
    )
    saved_path = save_standings(standings, args.out_dir, standings_view)
    print(f"Saved {standings_view} standings to {saved_path}")

    print("Downloading my submissions...")
    try:
        my_html = download_my_submissions(args.contest, cookies)
        rows = parse_my_submissions(my_html)
        if rows:
            saved_path_csv = save_my_submissions(rows, args.out_dir)
            print(f"Saved my submissions to {saved_path_csv}")
        else:
             print("No submissions found.")
    except Exception as e:
        print(f"Failed to fetch my submissions: {e}")


if __name__ == "__main__":
    main()
