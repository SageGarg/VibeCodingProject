import os
import re
import time
import requests
import pandas as pd
from radon.complexity import cc_visit
from typing import Optional, Dict, List, Tuple

# -----------------------------
# CONFIG
# -----------------------------
OWNER = "huggingface"
REPO = "transformers"

# Change these based on the repo's actual labels/keywords
BUG_LABELS = ["bug", "Bug", "fix", "bugfix"]
FEATURE_LABELS = ["enhancement", "feature request", "feature", "enhancement request"]

# How many PRs to collect in each category
MAX_BUG_PRS = 3
MAX_FEATURE_PRS = 3

# Optional GitHub token strongly recommended
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

BASE_URL = "https://api.github.com"

HEADERS = {
    "Accept": "application/vnd.github+json"
}
if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"


# -----------------------------
# HELPERS
# -----------------------------
def github_get(url: str, params: Optional[dict] = None):
    """Wrapper around GitHub GET with basic rate-limit handling."""
    while True:
        r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        if r.status_code == 403 and "rate limit" in r.text.lower():
            reset = r.headers.get("X-RateLimit-Reset")
            wait_seconds = 60
            if reset:
                wait_seconds = max(int(reset) - int(time.time()) + 5, 5)
            print(f"Rate limited. Sleeping for {wait_seconds} seconds...")
            time.sleep(wait_seconds)
            continue
        r.raise_for_status()
        return r


def search_merged_prs(query: str, max_items: int = 10) -> List[dict]:
    """Search merged PRs using GitHub search API."""
    url = f"{BASE_URL}/search/issues"
    items = []
    page = 1
    per_page = 30

    while len(items) < max_items:
        params = {
            "q": query,
            "sort": "updated",
            "order": "desc",
            "per_page": per_page,
            "page": page,
        }
        data = github_get(url, params=params).json()
        batch = data.get("items", [])
        if not batch:
            break
        items.extend(batch)
        page += 1

    return items[:max_items]


def get_pr(owner: str, repo: str, pr_number: int) -> dict:
    url = f"{BASE_URL}/repos/{owner}/{repo}/pulls/{pr_number}"
    return github_get(url).json()


def get_pr_files(owner: str, repo: str, pr_number: int) -> List[dict]:
    files = []
    page = 1
    per_page = 100
    while True:
        url = f"{BASE_URL}/repos/{owner}/{repo}/pulls/{pr_number}/files"
        params = {"per_page": per_page, "page": page}
        batch = github_get(url, params=params).json()
        if not batch:
            break
        files.extend(batch)
        page += 1
    return files


def get_file_content(owner: str, repo: str, path: str, ref: str) -> Optional[str]:
    """
    Fetch file content from GitHub Contents API at a specific ref.
    Works best for normal text files.
    """
    url = f"{BASE_URL}/repos/{owner}/{repo}/contents/{path}"
    params = {"ref": ref}
    r = requests.get(url, headers=HEADERS, params=params, timeout=30)

    if r.status_code == 404:
        return None
    r.raise_for_status()
    data = r.json()

    if isinstance(data, dict) and data.get("encoding") == "base64" and "content" in data:
        import base64
        try:
            return base64.b64decode(data["content"]).decode("utf-8", errors="ignore")
        except Exception:
            return None
    return None


def compute_avg_cc(code: Optional[str]) -> Optional[float]:
    """
    Compute average cyclomatic complexity for Python code.
    Returns None if parsing fails or no functions/classes detected.
    """
    if not code:
        return None
    try:
        blocks = cc_visit(code)
        if not blocks:
            return 0.0
        return sum(block.complexity for block in blocks) / len(blocks)
    except Exception:
        return None


def is_test_file(path: str) -> bool:
    path_lower = path.lower()
    return (
        "/test" in path_lower
        or path_lower.startswith("test")
        or "/tests/" in path_lower
        or path_lower.endswith("_test.py")
        or path_lower.startswith("tests/")
    )


def summarize_complexity_delta(
    owner: str,
    repo: str,
    pr: dict,
    files: List[dict],
    max_python_files: int = 10,
) -> Tuple[Optional[float], int]:
    """
    Estimate average cyclomatic complexity change over changed Python files.
    To stay practical, limit to first N changed Python files.
    """
    base_ref = pr["base"]["sha"]
    head_ref = pr["head"]["sha"]

    deltas = []
    checked = 0

    for f in files:
        filename = f.get("filename", "")
        status = f.get("status", "")
        if not filename.endswith(".py"):
            continue
        if checked >= max_python_files:
            break

        # Only try for modified or added files; removed files complicate the signal
        if status not in {"modified", "added"}:
            continue

        before_code = get_file_content(owner, repo, filename, base_ref)
        after_code = get_file_content(owner, repo, filename, head_ref)

        before_cc = compute_avg_cc(before_code)
        after_cc = compute_avg_cc(after_code)

        if after_cc is not None:
            if before_cc is None:
                # Added file or unavailable base version
                delta = after_cc
            else:
                delta = after_cc - before_cc
            deltas.append(delta)
            checked += 1

    if not deltas:
        return None, 0

    return sum(deltas) / len(deltas), checked


def classify_change_type(files: List[dict]) -> Dict[str, int]:
    counts = {"modified": 0, "added": 0, "removed": 0, "renamed": 0}
    for f in files:
        status = f.get("status")
        if status in counts:
            counts[status] += 1
    return counts


def extract_pr_metrics(owner: str, repo: str, issue_item: dict, category: str) -> dict:
    pr_number = issue_item["number"]
    pr = get_pr(owner, repo, pr_number)
    files = get_pr_files(owner, repo, pr_number)

    change_counts = classify_change_type(files)
    test_files_changed = sum(1 for f in files if is_test_file(f.get("filename", "")))
    python_files_changed = sum(1 for f in files if f.get("filename", "").endswith(".py"))

    avg_cc_delta, cc_files_checked = summarize_complexity_delta(owner, repo, pr, files)

    return {
        "category": category,
        "pr_number": pr_number,
        "title": pr.get("title"),
        "merged_at": pr.get("merged_at"),
        "state": pr.get("state"),
        "html_url": pr.get("html_url"),
        "author": pr.get("user", {}).get("login"),
        "comments": pr.get("comments", 0),
        "review_comments": pr.get("review_comments", 0),
        "commits": pr.get("commits", 0),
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
        "avg_cc_delta": avg_cc_delta,
        "cc_files_checked": cc_files_checked,
    }


# -----------------------------
# QUERY BUILDERS
# -----------------------------
def build_label_queries(owner: str, repo: str, labels: List[str], limit: int) -> List[dict]:
    results = []
    seen = set()

    for label in labels:
        q = f'repo:{owner}/{repo} is:pr is:merged label:"{label}"'
        items = search_merged_prs(q, max_items=limit)
        for item in items:
            if item["number"] not in seen:
                seen.add(item["number"])
                results.append(item)
            if len(results) >= limit:
                return results

    return results[:limit]


def build_keyword_queries(owner: str, repo: str, keywords: List[str], limit: int) -> List[dict]:
    results = []
    seen = set()

    for kw in keywords:
        q = f'repo:{owner}/{repo} is:pr is:merged "{kw}"'
        items = search_merged_prs(q, max_items=limit)
        for item in items:
            if item["number"] not in seen:
                seen.add(item["number"])
                results.append(item)
            if len(results) >= limit:
                return results

    return results[:limit]


# -----------------------------
# MAIN
# -----------------------------
def main():
    print(f"Collecting PRs from {OWNER}/{REPO}...")

    # First try labels; if repo labels are inconsistent, fall back to keywords
    bug_pr_candidates = build_label_queries(OWNER, REPO, BUG_LABELS, MAX_BUG_PRS)
    if len(bug_pr_candidates) < MAX_BUG_PRS:
        more_bug = build_keyword_queries(
            OWNER,
            REPO,
            ["fix", "bug", "error", "regression"],
            MAX_BUG_PRS
        )
        existing = {x["number"] for x in bug_pr_candidates}
        for item in more_bug:
            if item["number"] not in existing and len(bug_pr_candidates) < MAX_BUG_PRS:
                bug_pr_candidates.append(item)

    feature_pr_candidates = build_label_queries(OWNER, REPO, FEATURE_LABELS, MAX_FEATURE_PRS)
    if len(feature_pr_candidates) < MAX_FEATURE_PRS:
        more_feat = build_keyword_queries(
            OWNER,
            REPO,
            ["add support", "implement", "feature", "enable", "introduce"],
            MAX_FEATURE_PRS
        )
        existing = {x["number"] for x in feature_pr_candidates}
        for item in more_feat:
            if item["number"] not in existing and len(feature_pr_candidates) < MAX_FEATURE_PRS:
                feature_pr_candidates.append(item)

    rows = []

    print(f"Found {len(bug_pr_candidates)} bug-fix PR candidates")
    for i, item in enumerate(bug_pr_candidates, 1):
        print(f"[Bug {i}/{len(bug_pr_candidates)}] PR #{item['number']}")
        try:
            rows.append(extract_pr_metrics(OWNER, REPO, item, "bug_fix"))
        except Exception as e:
            print(f"  Skipping PR #{item['number']} due to error: {e}")

    print(f"Found {len(feature_pr_candidates)} feature PR candidates")
    for i, item in enumerate(feature_pr_candidates, 1):
        print(f"[Feature {i}/{len(feature_pr_candidates)}] PR #{item['number']}")
        try:
            rows.append(extract_pr_metrics(OWNER, REPO, item, "feature"))
        except Exception as e:
            print(f"  Skipping PR #{item['number']} due to error: {e}")

    df = pd.DataFrame(rows)

    if df.empty:
        print("No data collected.")
        return

    out_csv = f"{OWNER}_{REPO}_pr_analysis.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved detailed PR data to: {out_csv}")

    summary = (
        df.groupby("category")[
            ["changed_files", "additions", "deletions", "total_churn",
             "modified_files", "added_files", "test_files_changed", "avg_cc_delta"]
        ]
        .mean(numeric_only=True)
        .round(2)
    )

    print("\n=== Summary by category ===")
    print(summary)

    summary_csv = f"{OWNER}_{REPO}_summary.csv"
    summary.to_csv(summary_csv)
    print(f"\nSaved summary to: {summary_csv}")


if __name__ == "__main__":
    main()