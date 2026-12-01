import json
import os
import random
import re
import subprocess
import sys
import requests
import lizard
from pathlib import Path
from typing import List, Dict, Any, Tuple
from pydriller import Repository


# ------------------------------------------------------------------ Paths & registry
# Base Paths relative to the repository root
BASE_DIR = Path(__file__).resolve().parents[4]
DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
METADATA_DIR = DATA_DIR / "metadata"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Benchmark Target Repositories
BENCHMARK_REPOS = {
    "BabelStream": {
        "url": "https://github.com/UoB-HPC/BabelStream.git",
        "branch": "main", # Current Branch developed on in BabelStream
    },
    "CloverLeaf": {
        "url": "https://github.com/UK-MAC/CloverLeaf_CUDA.git",
        "branch": "master", # Current Branch developed on in CloverLeaf
    },
}


# ------------------------------------------------------------------ Static analysis
# NOTE: Non-cleaned comments would make OLLAMA learn false features or leak the problem description.
class CodeAnalyzer:
    """Extracts SLOC, Cyclomatic Complexity, and Halstead Metrics from source files."""

    @staticmethod
    def analyze_file(file_path: str) -> Dict[str, Any]:
        """Analyzes a source code file and returns aggregated complexity metrics.

        Parses the file's functions and summarizes source lines of code, function count, cyclomatic complexity, and token counts.

        Args:
            file_path (str): Path to the source file to inspect.

        Returns:
            Dict[str, Any]: Dictionary containing 'sloc', 'function_count', 'tot_cyclomatic', and 'tokens'.
        """
        analysis = lizard.analyze_file(file_path)
        
        # Aggregate function-level metrics
        total_nloc = analysis.nloc
        function_count = len(analysis.function_list)
        tot_cyclomatic = sum(f.cyclomatic_complexity for f in analysis.function_list)
        total_tokens = sum(f.token_count for f in analysis.function_list)

        # NOTE: Only fundamental metrics are to be predicted. Derived metrics may be directly computed from these.
        return {
            "sloc": total_nloc,
            "function_count": function_count,
            "tot_cyclomatic": tot_cyclomatic,
            "tokens" : total_tokens,
        }


class LocMiner:
    def __init__(self, repo_path: str):
        self.repo_path = repo_path
        # Regex to catch standard Jira IDs like MESOS-1234, SPARK-999
        # TODO: Account for REGEX EDGE-CASES
        self.jira_regex = re.compile(r'([A-Z]+-\d+)')

    def mine_loc_for_issues(self, target_jira_ids: List[str]) -> Dict[str, int]:
        """Scans commit history and maps total changed lines of code to target issue IDs.

        Traverses the repository's commits, matches issue identifiers in commit messages, and accumulates insertions plus deletions per issue.

        Args:
            target_jira_ids (List[str]): Issue identifiers to track across commit history.

        Returns:
            Dict[str, int]: Mapping from each target issue ID to its total changed LOC.
        """
        print(f"[*] Starting Git repository mining at: {self.repo_path}")
        
        # Initialize dictionary with 0 LOC for all our target issues
        loc_map = {issue_id: 0 for issue_id in target_jira_ids}
        
        # Traverse every commit in the repository
        for commit in Repository(self.repo_path).traverse_commits():
            
            # Find any Jira IDs mentioned in the commit message
            mentioned_ids = self.jira_regex.findall(commit.msg)
            
            # If the commit mentions an ID we care about, calculate the LOC
            for issue_id in mentioned_ids:
                if issue_id in loc_map:
                    # PyDriller automatically counts these across all files in the commit
                    loc_added = commit.insertions
                    loc_removed = commit.deletions
                    
                    # Your requirement: Positive Additive Manner
                    total_loc_changed = loc_added + loc_removed
                    
                    loc_map[issue_id] += total_loc_changed
                    
        print("[+] Repository mining complete.")
        return loc_map


# ------------------------------------------------------------------ Repository fetching
def clone_or_update_repo(name: str, url: str, branch: str = "main") -> Path:
    """Clones a benchmark repository or pulls updates if it already exists locally.

    Args:
        name (str): Local directory name for the repository.
        url (str): Remote Git repository URL.
        branch (str, optional): Branch to check out when cloning. Defaults to "main".

    Returns:
        Path: Local filesystem path to the synchronized repository.
    """
    target_dir = RAW_DATA_DIR / name
    if target_dir.exists():
        print(f"[*] Updating existing repo: {name}")
        subprocess.run(["git", "-C", str(target_dir), "pull"], check=True)
    else:
        print(f"[*] Cloning repository: {name}")
        subprocess.run(["git", "clone", "--branch", branch, url, str(target_dir)], check=True)
    return target_dir


def sync_all_benchmarks():
    """Synchronizes all configured benchmark repositories into the raw data directory.

    Iterates through the benchmark registry and clones or pulls each repository, reporting failures to stderr without aborting the remaining entries.
    """
    print("=== Stage 1: Ingesting Benchmark Repositories ===")
    for name, repo_info in BENCHMARK_REPOS.items():
        try:
            clone_or_update_repo(name, repo_info["url"], repo_info.get("branch", "main"))
        except subprocess.CalledProcessError as e:
            print(f"[!] Failed to sync {name}: {e}", file=sys.stderr)


# ------------------------------------------------------------------ Benchmark dataset building
# Default Task Descriptions for Known Mini-Apps
DEFAULT_DESCRIPTIONS = {
    "BabelStream": "Measure maximum achievable memory bandwidth using vector operation kernels (Copy, Mul, Add, Triad, Dot).",
    "CloverLeaf": "Solve 2D compressible Euler equations using a staggered-grid hydrodynamics scheme.",
}


def detect_paradigm(file_path: Path) -> str:
    """Infers the parallel programming paradigm from a source file's path and extension.

    Args:
        file_path (Path): Path to the source file.

    Returns:
        str: Detected paradigm label (e.g., 'CUDA', 'SYCL', 'OpenMP-Offload', 'Kokkos', 'HIP', or 'C++ Sequential').
    """
    path_str = str(file_path).lower()
    if "cuda" in path_str or file_path.suffix == ".cu":
        return "CUDA"
    elif "sycl" in path_str:
        return "SYCL"
    elif "openmp" in path_str or "omp" in path_str:
        return "OpenMP-Offload"
    elif "kokkos" in path_str:
        return "Kokkos"
    elif "hip" in path_str:
        return "HIP"
    return "C++ Sequential"


def build_dataset() -> Path:
    """Builds the processed benchmark complexity dataset from cloned repositories.

    Synchronizes raw repositories, inspects supported source files for static complexity metrics, and writes the combined entries to JSON.

    Returns:
        Path: Path to the generated processed dataset JSON file.
    """
    # 1. Ensure raw repos are present
    sync_all_benchmarks()
    
    dataset: List[Dict[str, Any]] = []
    supported_extensions = {".cu", ".cpp", ".c", ".hpp", ".h"}

    print("\n=== Stage 2 & 3: Analyzing Code & Building Dataset ===")
    for repo_dir in RAW_DATA_DIR.iterdir():
        if not repo_dir.is_dir():
            continue

        app_name = repo_dir.name
        problem_desc = DEFAULT_DESCRIPTIONS.get(app_name, "GPU parallel execution kernel.")

        for file_path in repo_dir.rglob("*"):
            if file_path.suffix in supported_extensions and not file_path.name.startswith("."):
                try:
                    metrics = CodeAnalyzer.analyze_file(str(file_path))
                    if metrics["sloc"] == 0:
                        continue  # Skip empty or non-executable headers

                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        source_code = f.read()

                    entry = {
                        "id": f"{app_name}_{file_path.stem}_{detect_paradigm(file_path)}",
                        "app_name": app_name,
                        "file_name": file_path.name,
                        "paradigm": detect_paradigm(file_path),
                        "problem_description": problem_desc,
                        "source_code": source_code,
                        "metrics": metrics,
                    }
                    dataset.append(entry)
                except Exception as e:
                    print(f"[!] Warning: Could not process {file_path}: {e}")

    # Output processed dataset
    output_path = PROCESSED_DATA_DIR / "complexity_dataset.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print(f"\n[✓] Dataset built successfully with {len(dataset)} entries.")
    print(f"[✓] Saved to: {output_path}")
    return output_path


def run_mining_pipeline(args):
    """Enriches an existing JSON dataset with commit-level changed lines of code.

    Validates dataset and repository inputs, computes changed LOC per issue key from repository history, and writes the updated JSON dataset to disk.

    Args:
        args: Parsed CLI arguments providing 'data', 'repo', and optional 'out' paths.
    """
    if not os.path.exists(args.data):
        print(f"[!] Error: Dataset not found at {args.data}")
        return
        
    is_url = args.repo.startswith("http://") or args.repo.startswith("https://")
    if not is_url and not os.path.exists(args.repo):
        print(f"[!] Error: Local repository not found at {args.repo}")
        return

    # 1. Load your existing dataset
    with open(args.data, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # Assuming your Jira extractor saves the issue ID under 'key' (e.g., "MESOS-1234")
    # Adjust 'key' if your JSON uses 'id' or 'issue_key' instead.
    target_ids = [issue.get("key") for issue in dataset if issue.get("key")]
    
    if not target_ids:
        print("[!] Error: Could not find any Jira IDs (under the 'key' field) in the dataset.")
        return

    # 2. Run the Miner
    miner = LocMiner(repo_path=args.repo)
    loc_map = miner.mine_loc_for_issues(target_ids)

    # 3. Append the LOC data to the dataset
    updated_count = 0
    for issue in dataset:
        issue_id = issue.get("key")
        if issue_id in loc_map:
            issue["loc"] = loc_map[issue_id]
            if loc_map[issue_id] > 0:
                updated_count += 1
        else:
            issue["loc"] = 0

    print(f"[*] Found code changes for {updated_count} out of {len(dataset)} issues.")

    # 4. Save the updated dataset
    out_path = args.out if args.out else args.data
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=4)
        
    print(f"[+] Successfully saved enriched dataset to {out_path}")


# ------------------------------------------------------------------ External issue extraction
class DataExtractor:
    def __init__(self, output_path: str):
        self.output_path = output_path

    def _get_story_points_field_id(self, base_url: str, auth: tuple = None) -> str:
        """Queries Jira's field schema to resolve the custom field ID for Story Points.

        Args:
            base_url (str): Base URL of the Jira instance.
            auth (tuple, optional): Optional (email, api_token) credentials tuple. Defaults to None.

        Returns:
            str: Resolved custom field identifier, or None if not found.
        """
        url = f"{base_url}/rest/api/2/field"
        headers = {"Accept": "application/json"}
        
        response = requests.get(url, headers=headers, auth=auth)
        if response.status_code == 200:
            fields = response.json()
            for field in fields:
                if field.get("name", "").lower() == "story points":
                    field_id = field.get("id")
                    print(f"[*] Dynamic mapping resolved: 'Story Points' -> '{field_id}'")
                    return field_id
                    
        print("[!] Warning: Could not dynamically resolve 'Story Points' field. Falling back to heuristic.")
        return None        

    def _save(self, dataset: List[Dict[str, Any]], filepath: str = None):
        """Writes extracted issue records to disk as formatted JSON.

        Args:
            dataset (List[Dict[str, Any]]): List of extracted story records to serialize.
            filepath (str, optional): Target output path; falls back to the configured default path.
        """
        save_path = filepath or self.output_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=4)
            
        print(f"[+] Saved {len(dataset)} records to {save_path}")    

    def extract_jira(
        self, 
        project_key: str, 
        domain: str, 
        email: str = None, 
        api_token: str = None
    ) -> List[Dict[str, Any]]:
        """Extracts user stories and story points from a Jira project via paginated REST queries.

        Args:
            project_key (str): Jira project key to query.
            domain (str): Hostname or URL of the Jira server.
            email (str, optional): Account email for authentication. Defaults to None.
            api_token (str, optional): API token for authentication. Defaults to None.

        Returns:
            List[Dict[str, Any]]: Extracted records containing 'key', 'story', and 'points'.
        """
        print(f"[*] Extracting data from Jira project: {project_key} at {domain}")
        
        # Clean domain formatting
        domain = domain.rstrip("/")
        if not domain.startswith("http://") and not domain.startswith("https://"):
            base_url = f"https://{domain}"
        else:
            base_url = domain

        auth = (email, api_token) if email and api_token else None

        # 1. Dynamically resolve the Story Points custom field ID
        sp_field_id = self._get_story_points_field_id(base_url, auth)

        # 2. Query the issues using pagination
        page_size = 1000
        jql = f"project = {project_key} AND 'Story Points' is not EMPTY"

        headers = {"Accept": "application/json"}
        dataset = []
        start_at = 0

        while True:
            params = {
                "jql": jql,
                "startAt": start_at,
                "maxResults": page_size,
            }

            response = requests.get(
                f"{base_url}/rest/api/2/search",
                params=params,
                headers=headers,
                auth=auth
            )

            if response.status_code != 200:
                print(f"[!] Jira API Error ({response.status_code}): {response.text}")
                return dataset

            data = response.json()
            issues = data.get("issues", [])
            total = data.get("total")

            print(f"[*] Retrieved {len(issues)} issues starting at {start_at}"
                f"{f' / {total} total' if total is not None else ''}")

            for issue in issues:
                fields = issue.get("fields", {})
                title = fields.get("summary", "")
                description = fields.get("description", "") or ""

                story = f"{title}\n\n{description}".strip()

                points = None

                # 3. Extract points using the dynamically mapped ID
                if sp_field_id and fields.get(sp_field_id) is not None:
                    points = float(fields.get(sp_field_id))
                else:
                    for key, value in fields.items():
                        if "customfield" in key and isinstance(value, (int, float)):
                            points = float(value)
                            break

                if points is not None and story:
                    dataset.append({
                        "key": issue.get("key"),
                        "story": story,
                        "points": points
                    })

            # Stop when Jira gives us an empty page
            if not issues:
                break

            # Prefer total when available
            if total is not None and start_at + len(issues) >= total:
                break

            # Advance by the number actually returned
            start_at += len(issues)

        print(f"[+] Successfully extracted {len(dataset)} stories.")
        return dataset

    def extract_github(self, repo: str, token: str = None) -> List[Dict[str, Any]]:
        """Extracts issues with story point labels from a GitHub repository.

        Filters out pull requests and parses numeric point values from issue labels.

        Args:
            repo (str): Repository identifier in 'owner/repo' format.
            token (str, optional): Personal access token for authenticated requests. Defaults to None.

        Returns:
            List[Dict[str, Any]]: Extracted records containing 'key', 'story', and 'points'.
        """
        print(f"[*] Extracting data from GitHub repository: {repo}")
        headers = {"Accept": "application/vnd.github.v3+json"}
        if token:
            headers["Authorization"] = f"token {token}"
        
        url = f"https://api.github.com/repos/{repo}/issues?state=all&per_page=100"
        dataset = []

        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            print(f"[!] GitHub API Error: {response.text}")
            return dataset

        issues = response.json()
        for issue in issues:
            # Skip pull requests
            if "pull_request" in issue:
                continue
                
            story = f"{issue.get('title', '')}\n\n{issue.get('body', '')}".strip()
            
            # Simple heuristic: Look for a label that parses to a float (e.g., "3", "5.0", "size: 3")
            points = None
            for label in issue.get("labels", []):
                name = label.get("name", "").lower()
                # Example: parses labels like "size: 5" or just "5"
                try:
                    points = float(name.split(":")[-1].strip())
                    break
                except ValueError:
                    continue

            if points is not None and story:
                dataset.append({"key": issue.get("key"),"story": story, "points": points})

        print(f"[+] Successfully extracted {len(dataset)} stories.")
        return dataset


def run_extraction_pipeline(args):
    """Routes CLI extraction options to the configured source and optionally splits the output.

    Fetches issues from GitHub or Jira, aborts if empty, and either partitions the dataset into train/val/test JSON files or writes a single output file.

    Args:
        args: Parsed CLI arguments specifying source, target, output path, credentials, and optional split ratios.
    """
    extractor = DataExtractor(output_path=args.out)
    dataset = []
    
    # ==========================================
    # EXTRACTION LOGIC
    # ==========================================
    if args.source == "github":
        token = os.getenv("GITHUB_TOKEN", getattr(args, "token", None))
        dataset = extractor.extract_github(repo=args.target, token=token)
        
    elif args.source == "jira":
        token = os.getenv("JIRA_API_TOKEN", getattr(args, "token", None))
        email = os.getenv("JIRA_EMAIL", getattr(args, "email", None))
        
        # ONLY require domain now. Email and token are strictly optional for public Jiras.
        if not args.domain:
            print("[!] Error: Jira extraction requires --domain.")
            return
            
        dataset = extractor.extract_jira(
            project_key=args.target, 
            domain=args.domain, 
            email=email, 
            api_token=token
        )
        
    if not dataset:
        print(f"[!] No issues found for target '{args.target}' with the current filters.")
        print("[!] Aborting save/split operations.")
        return  # Stops the function completely
        
    # ==========================================
    # SPLITTING LOGIC
    # ==========================================
    # If the user passed --split (e.g., --split 60 20 20) AND we got data back
    if getattr(args, "split", None):
        train_pct, val_pct, test_pct = args.split
        
        if sum(args.split) != 100:
            print(f"[!] Error: Split percentages {args.split} do not equal 100.")
            sys.exit(1)

        print(f"[*] Shuffling and partitioning dataset into {train_pct}% Train, {val_pct}% Val, {test_pct}% Test...")
        
        random.seed(42)
        random.shuffle(dataset)
        
        total = len(dataset)
        train_end = int(total * (train_pct / 100.0))
        val_end = train_end + int(total * (val_pct / 100.0))
        
        splits = {
            "train": dataset[:train_end],
            "val": dataset[train_end:val_end],
            "test": dataset[val_end:]
        }
        
        # Build the dynamic path: data/repositories/Mesos/
        #target_dir = args.target.replace("/", "_")
        base_dir = os.path.join("data", args.out)
        os.makedirs(base_dir, exist_ok=True)

        target_prefix = args.target.lower()    
        for split_name, split_data in splits.items():
            filepath = os.path.join(
                base_dir,
                f"{target_prefix}_dataset_{split_name}.json"
            )
            extractor._save(split_data, filepath=filepath)


# ------------------------------------------------------------------ File loading
def load_dataset_file(filepath: str) -> Tuple[List[str], List[float]]:
    """Loads user stories and target story points from a JSON, JSONL, or CSV file.

    Validates file existence and format, extracting aligned lists of story texts and floating-point targets.

    Args:
        filepath (str): Path to the dataset file (.json, .jsonl, or .csv).

    Returns:
        Tuple[List[str], List[float]]: Parallel lists of user story strings and story point values.
    """
    if not os.path.exists(filepath):
        print(f"[!] Error: File not found at {filepath}")
        sys.exit(1)

    stories, points = [], []

    if filepath.endswith(".json") or filepath.endswith(".jsonl"):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                stories.append(item["story"])
                points.append(float(item["points"]))

    elif filepath.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(filepath)
        stories = df["story"].astype(str).tolist()
        points = df["points"].astype(float).tolist()

    else:
        print(f"[!] Error: Unsupported file format '{filepath}'. Use .json or .csv.")
        sys.exit(1)

    return stories, points
