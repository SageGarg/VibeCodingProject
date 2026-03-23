import os
import re
import time
import random
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from radon.complexity import cc_visit
from typing import Optional, Dict, List, Tuple

# -----------------------------
# CONFIG
# -----------------------------
OWNER = "huggingface"
REPO = "transformers"

BUG_LABELS = ["bug"]
FEATURE_LABELS = ["Feature request"]

# Increase these as desired — more PRs = richer analysis
MAX_BUG_PRS = 10
MAX_FEATURE_PRS = 10

# Spread queries over this many random historical windows to avoid
# always pulling the same recent PRs
NUM_TIME_WINDOWS = 6          # how many random windows to sample
WINDOW_SIZE_DAYS = 60         # each window covers ~2 months

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
BASE_URL = "https://api.github.com"
HEADERS = {"Accept": "application/vnd.github+json"}
if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

# Cyclomatic complexity requires 2 extra API calls per Python file per PR
# (one for base SHA, one for head SHA). Disable by default to conserve quota.
# Set to True only if you have a token and a small PR set.
ENABLE_COMPLEXITY = False
MAX_PY_FILES_FOR_CC = 3   # cap even when enabled

# Pause between PRs (seconds) so we don't burst through the rate limit.
# GitHub allows 5 000 req/hour authenticated → ~1.4/sec. 1 s gives headroom.
COURTESY_SLEEP = 1.0

# Conventional commit prefixes for commit message analysis
CONVENTIONAL_PREFIXES = [
    "fix", "feat", "chore", "refactor", "docs", "test",
    "style", "perf", "build", "ci", "revert",
]


# -----------------------------
# HELPERS — HTTP
# -----------------------------
def github_get(url: str, params: Optional[dict] = None) -> requests.Response:
    """GET with automatic rate-limit back-off and proactive headroom check."""
    while True:
        r = requests.get(url, headers=HEADERS, params=params, timeout=30)

        # Proactive: if remaining quota is very low, pause before the next call
        remaining = r.headers.get("X-RateLimit-Remaining")
        if remaining is not None and int(remaining) < 10:
            reset = r.headers.get("X-RateLimit-Reset")
            wait = max(int(reset) - int(time.time()) + 5, 10) if reset else 60
            print(f"  ⚠ Only {remaining} requests left — sleeping {wait}s to refill …")
            time.sleep(wait)

        # Reactive: already rate-limited (403)
        if r.status_code == 403 and "rate limit" in r.text.lower():
            reset = r.headers.get("X-RateLimit-Reset")
            wait = max(int(reset) - int(time.time()) + 5, 5) if reset else 60
            print(f"  Rate limited — sleeping {wait}s …")
            time.sleep(wait)
            continue

        r.raise_for_status()
        return r


# -----------------------------
# HELPERS — PR SEARCH (with time windows)
# -----------------------------
def _random_date_window() -> Tuple[str, str]:
    """Return a random (start, end) ISO-date pair within the past 4 years."""
    now = datetime.now(timezone.utc)
    max_days_back = 4 * 365
    start_offset = random.randint(WINDOW_SIZE_DAYS, max_days_back)
    start = now - timedelta(days=start_offset)
    end = start + timedelta(days=WINDOW_SIZE_DAYS)
    end = min(end, now)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def search_merged_prs(query: str, max_items: int = 10) -> List[dict]:
    url = f"{BASE_URL}/search/issues"
    items, seen, page = [], set(), 1
    while len(items) < max_items:
        params = {"q": query, "sort": "updated", "order": "desc",
                  "per_page": 30, "page": page}
        data = github_get(url, params=params).json()
        batch = data.get("items", [])
        if not batch:
            break
        for item in batch:
            if item["number"] not in seen:
                seen.add(item["number"])
                items.append(item)
        page += 1
    return items[:max_items]


def collect_prs_across_windows(
    owner: str,
    repo: str,
    labels: List[str],
    keywords: List[str],
    limit: int,
) -> List[dict]:
    """
    Sample PRs from NUM_TIME_WINDOWS random historical date windows so the
    dataset is spread across the repo's history instead of always being the
    same recent items.
    """
    collected: Dict[int, dict] = {}

    for _ in range(NUM_TIME_WINDOWS):
        if len(collected) >= limit:
            break
        start, end = _random_date_window()
        date_filter = f"merged:{start}..{end}"

        # Try labels first, then keywords
        for label in labels:
            q = f'repo:{owner}/{repo} is:pr is:merged label:"{label}" {date_filter}'
            for item in search_merged_prs(q, max_items=limit):
                collected.setdefault(item["number"], item)
                if len(collected) >= limit:
                    break
            if len(collected) >= limit:
                break

        if len(collected) < limit:
            for kw in keywords:
                q = f'repo:{owner}/{repo} is:pr is:merged "{kw}" {date_filter}'
                for item in search_merged_prs(q, max_items=limit):
                    collected.setdefault(item["number"], item)
                    if len(collected) >= limit:
                        break
                if len(collected) >= limit:
                    break

    # Shuffle so downstream ordering isn't always newest-first
    items = list(collected.values())
    random.shuffle(items)
    return items[:limit]


# -----------------------------
# HELPERS — PR DATA FETCHING
# -----------------------------
def get_pr(owner: str, repo: str, pr_number: int) -> dict:
    return github_get(f"{BASE_URL}/repos/{owner}/{repo}/pulls/{pr_number}").json()


def get_pr_files(owner: str, repo: str, pr_number: int) -> List[dict]:
    files, page = [], 1
    while True:
        batch = github_get(
            f"{BASE_URL}/repos/{owner}/{repo}/pulls/{pr_number}/files",
            params={"per_page": 100, "page": page},
        ).json()
        if not batch:
            break
        files.extend(batch)
        page += 1
    return files


def get_pr_commits(owner: str, repo: str, pr_number: int) -> List[dict]:
    commits, page = [], 1
    while True:
        batch = github_get(
            f"{BASE_URL}/repos/{owner}/{repo}/pulls/{pr_number}/commits",
            params={"per_page": 100, "page": page},
        ).json()
        if not batch:
            break
        commits.extend(batch)
        page += 1
    return commits


def get_file_content(owner: str, repo: str, path: str, ref: str) -> Optional[str]:
    """Fetch file content at a specific git ref via the Contents API."""
    url = f"{BASE_URL}/repos/{owner}/{repo}/contents/{path}"
    try:
        r = github_get(url, params={"ref": ref})
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None
        raise
    data = r.json()
    if isinstance(data, dict) and data.get("encoding") == "base64":
        import base64
        try:
            return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        except Exception:
            return None
    return None


# -----------------------------
# HELPERS — COMMIT MESSAGE ANALYSIS
# -----------------------------
def analyze_commit_messages(commits: List[dict]) -> dict:
    """
    Extract useful signals from the list of commit objects returned by GitHub.
    """
    messages = []
    for c in commits:
        msg = (c.get("commit") or {}).get("message") or ""
        messages.append(msg)

    if not messages:
        return {
            "commit_count": 0,
            "avg_msg_length": None,
            "conventional_commits_pct": None,
            "fix_keyword_commits": 0,
            "feat_keyword_commits": 0,
            "refactor_keyword_commits": 0,
            "merge_commits": 0,
            "unique_authors": 0,
        }

    # Conventional commit detection (e.g. "fix: …", "feat(scope): …")
    cc_pattern = re.compile(
        r"^(" + "|".join(CONVENTIONAL_PREFIXES) + r")(\([^)]*\))?!?:", re.IGNORECASE
    )
    conventional_count = sum(1 for m in messages if cc_pattern.match(m))

    # Simple keyword presence
    fix_kw = sum(1 for m in messages if re.search(r"\bfix\b", m, re.IGNORECASE))
    feat_kw = sum(1 for m in messages if re.search(r"\bfeat\b", m, re.IGNORECASE))
    refactor_kw = sum(1 for m in messages if re.search(r"\brefactor\b", m, re.IGNORECASE))
    merge_commits = sum(1 for m in messages if m.lower().startswith("merge"))

    # Author diversity
    authors = set()
    for c in commits:
        author = (c.get("commit") or {}).get("author") or {}
        if author.get("email"):
            authors.add(author["email"])

    subject_lengths = [len(m.splitlines()[0]) for m in messages if m]

    return {
        "commit_count": len(messages),
        "avg_msg_length": round(sum(subject_lengths) / len(subject_lengths), 1) if subject_lengths else None,
        "conventional_commits_pct": round(conventional_count / len(messages) * 100, 1),
        "fix_keyword_commits": fix_kw,
        "feat_keyword_commits": feat_kw,
        "refactor_keyword_commits": refactor_kw,
        "merge_commits": merge_commits,
        "unique_commit_authors": len(authors),
    }


# -----------------------------
# HELPERS — DIFF / PATCH ANALYSIS
# -----------------------------
def parse_patch(patch: str) -> dict:
    """
    Parse a unified-diff patch string to count:
      - lines added / removed
      - Python functions added / removed  (lines starting with 'def ')
      - Python classes added / removed    (lines starting with 'class ')
    """
    if not patch:
        return {
            "patch_lines_added": 0,
            "patch_lines_removed": 0,
            "functions_added": 0,
            "functions_removed": 0,
            "classes_added": 0,
            "classes_removed": 0,
        }

    lines_added = lines_removed = 0
    funcs_added = funcs_removed = 0
    classes_added = classes_removed = 0

    for line in patch.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            lines_added += 1
            stripped = line[1:].lstrip()
            if stripped.startswith("def "):
                funcs_added += 1
            elif stripped.startswith("class "):
                classes_added += 1
        elif line.startswith("-") and not line.startswith("---"):
            lines_removed += 1
            stripped = line[1:].lstrip()
            if stripped.startswith("def "):
                funcs_removed += 1
            elif stripped.startswith("class "):
                classes_removed += 1

    return {
        "patch_lines_added": lines_added,
        "patch_lines_removed": lines_removed,
        "functions_added": funcs_added,
        "functions_removed": funcs_removed,
        "classes_added": classes_added,
        "classes_removed": classes_removed,
    }


def aggregate_diff_metrics(files: List[dict]) -> dict:
    """Sum patch metrics across all files in a PR."""
    totals = {
        "patch_lines_added": 0,
        "patch_lines_removed": 0,
        "functions_added": 0,
        "functions_removed": 0,
        "classes_added": 0,
        "classes_removed": 0,
    }
    py_totals = {k: 0 for k in totals}  # Python-files only

    for f in files:
        patch = f.get("patch") or ""
        metrics = parse_patch(patch)
        for k in totals:
            totals[k] += metrics[k]
            if f.get("filename", "").endswith(".py"):
                py_totals[k] += metrics[k]

    # Rename python-only keys
    result = dict(totals)
    for k, v in py_totals.items():
        result[f"py_{k}"] = v
    return result


# -----------------------------
# HELPERS — COMPLEXITY
# -----------------------------
def compute_avg_cc(code: Optional[str]) -> Optional[float]:
    if not code:
        return None
    try:
        blocks = cc_visit(code)
        if not blocks:
            return 0.0
        return sum(b.complexity for b in blocks) / len(blocks)
    except Exception:
        return None


def summarize_complexity_delta(
    owner: str, repo: str, pr: dict, files: List[dict], max_py_files: int = 10
) -> Tuple[Optional[float], int]:
    base_ref = pr["base"]["sha"]
    head_ref = pr["head"]["sha"]
    deltas, checked = [], 0

    for f in files:
        filename = f.get("filename", "")
        status = f.get("status", "")
        if not filename.endswith(".py") or status not in {"modified", "added"}:
            continue
        if checked >= max_py_files:
            break
        before_cc = compute_avg_cc(get_file_content(owner, repo, filename, base_ref))
        after_cc = compute_avg_cc(get_file_content(owner, repo, filename, head_ref))
        if after_cc is not None:
            deltas.append(after_cc if before_cc is None else after_cc - before_cc)
            checked += 1

    return (sum(deltas) / len(deltas) if deltas else None), checked


# -----------------------------
# HELPERS — MISC
# -----------------------------
def is_test_file(path: str) -> bool:
    p = path.lower()
    return "/test" in p or p.startswith("test") or "/tests/" in p or \
           p.endswith("_test.py") or p.startswith("tests/")


def classify_change_type(files: List[dict]) -> Dict[str, int]:
    counts = {"modified": 0, "added": 0, "removed": 0, "renamed": 0}
    for f in files:
        status = f.get("status")
        if status in counts:
            counts[status] += 1
    return counts


# -----------------------------
# CORE — METRIC EXTRACTION
# -----------------------------
def extract_pr_metrics(owner: str, repo: str, issue_item: dict, category: str) -> dict:
    pr_number = issue_item["number"]
    pr = get_pr(owner, repo, pr_number)
    files = get_pr_files(owner, repo, pr_number)
    commits = get_pr_commits(owner, repo, pr_number)

    change_counts = classify_change_type(files)
    test_files_changed = sum(1 for f in files if is_test_file(f.get("filename", "")))
    python_files_changed = sum(1 for f in files if f.get("filename", "").endswith(".py"))

    avg_cc_delta, cc_files_checked = (None, 0)
    if ENABLE_COMPLEXITY:
        avg_cc_delta, cc_files_checked = summarize_complexity_delta(
            owner, repo, pr, files, max_py_files=MAX_PY_FILES_FOR_CC
        )

    # --- new: commit message signals ---
    commit_metrics = analyze_commit_messages(commits)

    # --- new: granular diff metrics ---
    diff_metrics = aggregate_diff_metrics(files)

    return {
        # Identifiers
        "category": category,
        "pr_number": pr_number,
        "title": pr.get("title"),
        "merged_at": pr.get("merged_at"),
        "state": pr.get("state"),
        "html_url": pr.get("html_url"),
        "author": (pr.get("user") or {}).get("login"),

        # Review signals
        "comments": pr.get("comments", 0),
        "review_comments": pr.get("review_comments", 0),

        # High-level file change counts (GitHub reported)
        "changed_files": pr.get("changed_files", 0),
        "additions": pr.get("additions", 0),
        "deletions": pr.get("deletions", 0),
        "total_churn": pr.get("additions", 0) + pr.get("deletions", 0),
        "modified_files": change_counts["modified"],
        "added_files": change_counts["added"],
        "removed_files": change_counts["removed"],
        "renamed_files": change_counts["renamed"],
        "test_files_changed": test_files_changed,
        "python_files_changed": python_files_changed,
        "touches_tests": test_files_changed > 0,

        # Complexity
        "avg_cc_delta": avg_cc_delta,
        "cc_files_checked": cc_files_checked,

        # Commit message analysis (NEW)
        **commit_metrics,

        # Granular diff metrics — all files (NEW)
        "patch_lines_added": diff_metrics["patch_lines_added"],
        "patch_lines_removed": diff_metrics["patch_lines_removed"],
        "patch_total_churn": diff_metrics["patch_lines_added"] + diff_metrics["patch_lines_removed"],
        "functions_added": diff_metrics["functions_added"],
        "functions_removed": diff_metrics["functions_removed"],
        "classes_added": diff_metrics["classes_added"],
        "classes_removed": diff_metrics["classes_removed"],

        # Granular diff metrics — Python files only (NEW)
        "py_patch_lines_added": diff_metrics["py_patch_lines_added"],
        "py_patch_lines_removed": diff_metrics["py_patch_lines_removed"],
        "py_functions_added": diff_metrics["py_functions_added"],
        "py_functions_removed": diff_metrics["py_functions_removed"],
        "py_classes_added": diff_metrics["py_classes_added"],
        "py_classes_removed": diff_metrics["py_classes_removed"],
    }


# -----------------------------
# MAIN
# -----------------------------
def main():
    print(f"Collecting PRs from {OWNER}/{REPO} …")
    print(f"Sampling across {NUM_TIME_WINDOWS} random {WINDOW_SIZE_DAYS}-day windows "
          f"(target: {MAX_BUG_PRS} bug PRs, {MAX_FEATURE_PRS} feature PRs)\n")

    bug_prs = collect_prs_across_windows(
        OWNER, REPO,
        labels=BUG_LABELS,
        keywords=["fix", "bug", "error", "regression"],
        limit=MAX_BUG_PRS,
    )
    feature_prs = collect_prs_across_windows(
        OWNER, REPO,
        labels=FEATURE_LABELS,
        keywords=["add support", "implement", "feature", "enable", "introduce"],
        limit=MAX_FEATURE_PRS,
    )

    print(f"Found {len(bug_prs)} bug-fix PR candidates")
    print(f"Found {len(feature_prs)} feature PR candidates\n")

    rows = []

    for i, item in enumerate(bug_prs, 1):
        print(f"[Bug {i}/{len(bug_prs)}] PR #{item['number']}")
        try:
            rows.append(extract_pr_metrics(OWNER, REPO, item, "bug_fix"))
        except Exception as e:
            print(f"  Skipping PR #{item['number']}: {e}")
        time.sleep(COURTESY_SLEEP)

    for i, item in enumerate(feature_prs, 1):
        print(f"[Feature {i}/{len(feature_prs)}] PR #{item['number']}")
        try:
            rows.append(extract_pr_metrics(OWNER, REPO, item, "feature"))
        except Exception as e:
            print(f"  Skipping PR #{item['number']}: {e}")
        time.sleep(COURTESY_SLEEP)

    df = pd.DataFrame(rows)
    if df.empty:
        print("No data collected.")
        return

    out_csv = f"{OWNER}_{REPO}_pr_analysis.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved detailed PR data → {out_csv}  ({len(df)} rows)")

    summary_cols = [
        "changed_files", "additions", "deletions", "total_churn",
        "test_files_changed", "avg_cc_delta",
        # commit message
        "commit_count", "avg_msg_length", "conventional_commits_pct",
        # diff
        "patch_lines_added", "patch_lines_removed",
        "functions_added", "functions_removed",
        "py_functions_added", "py_functions_removed",
        "classes_added", "py_classes_added",
    ]
    available = [c for c in summary_cols if c in df.columns]
    summary = df.groupby("category")[available].mean(numeric_only=True).round(2)

    print("\n=== Summary by category ===")
    print(summary.T.to_string())   # transpose so metrics are rows — easier to read

    summary_csv = f"{OWNER}_{REPO}_summary.csv"
    summary.to_csv(summary_csv)
    print(f"\nSaved summary → {summary_csv}")


if __name__ == "__main__":
    main()