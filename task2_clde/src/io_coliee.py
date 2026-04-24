"""
io_coliee.py
============
Data loading utilities for COLIEE Task 2 legal case entailment.

Handles the COLIEE directory structure where each case is a folder containing:
  base_case.txt         -- the query (base case fragment)
  paragraphs/001.txt    -- candidate paragraph 001
  paragraphs/002.txt    -- candidate paragraph 002
  ...
  entailed_fragment.txt -- gold query signal (training split only)

Also handles the JSON labels file which maps case IDs to gold paragraph IDs,
supporting multiple label file formats observed across COLIEE editions.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Union

# Regex for extracting alphanumeric tokens from legal text
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def tokenize(text: str, min_len: int = 2) -> List[str]:
    """
    Tokenize text into lowercase alphanumeric tokens.

    Args:
        text:    Input string to tokenize.
        min_len: Minimum token length to keep (default: 2 filters single chars).

    Returns:
        List of lowercase token strings.
    """
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    return [t for t in tokens if len(t) >= min_len]


def read_text(path: Path) -> str:
    """Read a text file and return stripped contents, ignoring encoding errors."""
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def norm_paragraph_token(token: Union[str, int]) -> str:
    """
    Normalise paragraph identifiers to zero-padded 3-digit strings.

    COLIEE paragraph IDs appear in several formats across dataset editions.
    This function converts all variants to a consistent 3-digit string.

    Examples:
        '027.txt' -> '027'
        '27'      -> '027'
        27        -> '027'
        '027'     -> '027'

    Args:
        token: Raw paragraph identifier in any supported format.

    Returns:
        Normalised 3-digit string identifier.
    """
    s = str(token).strip()

    # Extract 3-digit sequence if present
    match = re.search(r"(\d{3})", s)
    if match:
        return match.group(1)

    # Strip .txt extension
    if s.endswith(".txt"):
        s = s[:-4]

    return s.zfill(3) if s.isdigit() else s


@dataclass
class Paragraph:
    """A single candidate paragraph with its normalised ID and text content."""
    pid:  str
    text: str


@dataclass
class CaseExample:
    """
    One COLIEE Task 2 case consisting of a base case query and candidate paragraphs.

    Attributes:
        cid:               Case folder name used as the unique case identifier.
        query_text:        Full text of the base case fragment (the query).
        paragraphs:        All candidate paragraphs loaded from the paragraphs/ folder.
        gold_pids:         Set of correct paragraph IDs (None if labels unavailable).
        entailed_fragment: Text of entailed_fragment.txt if present (training only).
                           Provides a higher-quality query signal than the full base case.
    """
    cid:               str
    query_text:        str
    paragraphs:        List[Paragraph]
    gold_pids:         Optional[Set[str]] = None
    entailed_fragment: Optional[str]      = None


def load_labels_json(labels_path: Path) -> Dict[str, Set[str]]:
    """
    Load Task 2 gold labels from a JSON file.

    Supports multiple label file formats observed across COLIEE 2016 to 2026:
      - Dict mapping case ID to a single paragraph ID string
      - Dict mapping case ID to a list of paragraph IDs
      - Dict mapping case ID to a nested dict with a 'paragraph' key
      - List of row dicts each containing a case ID and paragraph ID field

    Args:
        labels_path: Path to the JSON labels file.

    Returns:
        Dict mapping case ID string to set of gold paragraph ID strings.
    """
    obj = json.loads(labels_path.read_text(encoding="utf-8", errors="ignore"))
    labels: Dict[str, Set[str]] = {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            cid = str(k).zfill(3) if str(k).isdigit() else str(k)
            gold_set: Set[str] = set()

            if isinstance(v, list):
                for item in v:
                    pid = norm_paragraph_token(item)
                    if pid:
                        gold_set.add(pid)
                if gold_set:
                    labels[cid] = gold_set
                continue

            if isinstance(v, (str, int)):
                pid = norm_paragraph_token(v)
                if pid:
                    labels[cid] = {pid}
                continue

            if isinstance(v, dict):
                for key in ["paragraph", "pid", "para", "answer", "label"]:
                    if key in v:
                        vv = v[key]
                        if isinstance(vv, list):
                            for item in vv:
                                pid = norm_paragraph_token(item)
                                if pid:
                                    gold_set.add(pid)
                        else:
                            pid = norm_paragraph_token(vv)
                            if pid:
                                gold_set.add(pid)
                        break
                if gold_set:
                    labels[cid] = gold_set

    elif isinstance(obj, list):
        for row in obj:
            if not isinstance(row, dict):
                continue

            cid = None
            for key in ["id", "case_id", "cid", "query_id"]:
                if key in row:
                    raw = row[key]
                    cid = str(raw).zfill(3) if str(raw).isdigit() else str(raw)
                    break

            if cid is None:
                continue

            gold_set: Set[str] = set()
            for key in ["paragraph", "pid", "para", "answer", "label"]:
                if key in row:
                    vv = row[key]
                    if isinstance(vv, list):
                        for item in vv:
                            pid = norm_paragraph_token(item)
                            if pid:
                                gold_set.add(pid)
                    else:
                        pid = norm_paragraph_token(vv)
                        if pid:
                            gold_set.add(pid)
                    break

            if gold_set:
                labels[cid] = gold_set

    return labels


def load_case_folder(
    case_dir: Path,
    gold_pids: Optional[Set[str]] = None,
) -> CaseExample:
    """
    Load one COLIEE case from its directory on disk.

    Reads base_case.txt as the query, all .txt files in paragraphs/ as
    candidates, and entailed_fragment.txt as the gold query signal if present.

    If gold_pids is not provided and entailed_fragment.txt contains 3-digit
    paragraph references, those are used to derive the gold set.

    Args:
        case_dir:  Path to the case folder (e.g. task2_train_files_2026/cases/001).
        gold_pids: Gold paragraph IDs from the labels JSON, or None.

    Returns:
        CaseExample with all fields populated.
    """
    cid            = case_dir.name
    base_case_path = case_dir / "base_case.txt"
    para_dir       = case_dir / "paragraphs"

    query_text = read_text(base_case_path) if base_case_path.exists() else ""

    paragraphs: List[Paragraph] = []
    if para_dir.exists():
        for para_file in sorted(para_dir.glob("*.txt")):
            pid = norm_paragraph_token(para_file.stem)
            paragraphs.append(Paragraph(pid=pid, text=read_text(para_file)))

    # Load entailed_fragment.txt (training split only)
    # This provides a more focused query signal than the full base case
    entailed_fragment: Optional[str] = None
    ef_path = case_dir / "entailed_fragment.txt"
    if ef_path.exists():
        ef_text = read_text(ef_path)
        if ef_text:
            entailed_fragment = ef_text

        # Derive gold_pids from 3-digit references in the fragment if not provided
        if gold_pids is None:
            found = set(re.findall(r"\b(\d{3})\b", ef_text))
            if found:
                gold_pids = found

    return CaseExample(
        cid=cid,
        query_text=query_text,
        paragraphs=paragraphs,
        gold_pids=gold_pids,
        entailed_fragment=entailed_fragment,
    )


def load_split(
    data_dir: Path,
    labels_path: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[CaseExample]:
    """
    Load all cases from a data split directory.

    Iterates over case subdirectories in sorted order, loading gold labels
    from the JSON labels file if provided.

    Args:
        data_dir:    Path to the split directory containing case subfolders.
        labels_path: Optional path to the gold labels JSON file.
        limit:       Optional cap on the number of cases to load (for debugging).

    Returns:
        List of CaseExample instances, one per case folder.
    """
    labels: Dict[str, Set[str]] = (
        load_labels_json(labels_path)
        if labels_path and labels_path.exists()
        else {}
    )

    case_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    if limit is not None:
        case_dirs = case_dirs[:limit]

    examples: List[CaseExample] = []
    for case_dir in case_dirs:
        gold_pids = labels.get(case_dir.name)
        examples.append(load_case_folder(case_dir, gold_pids=gold_pids))

    return examples