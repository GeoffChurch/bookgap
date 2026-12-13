from __future__ import annotations

import fnmatch
import logging
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from omegaconf import OmegaConf

LOGGER = logging.getLogger(__name__)

PROPOSAL_BOOK_RANK_FRACTION_COLUMN = "proposal_book_rank_fraction"
PROPOSAL_ARTICLE_RANK_FRACTION_COLUMN = "proposal_article_rank_fraction"
GAP_COVERAGE_FRACTION_COLUMN = "gap_coverage_fraction"
GAP_ZSCORE_COLUMN = "gap_zscore"

EMBEDDER_DISPLAY_NAME_MAP = {
    "GIST_SMALL": "GIST",
    "GEMMA_300M": "Gemma",
}

# Reverse mapping from embedder model path to enum name
EMBEDDER_PATH_TO_NAME_MAP = {
    "avsolatorio/GIST-small-Embedding-v0": "GIST_SMALL",
    "google/embeddinggemma-300m": "GEMMA_300M",
}


PROVENANCE_EXCLUDE = ".provenance-exclude"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10)


def _status_paths(root: Path) -> list[str]:
    """Every path `git status` reports: tracked and changed, or untracked and not ignored."""
    out = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all").stdout
    entries, paths = out.split("\0"), []
    i = 0
    while i < len(entries):
        entry = entries[i]
        if entry:
            paths.append(entry[3:])
            if entry[0] in "RC":  # a rename or copy is followed by its source path
                i += 1
        i += 1
    return paths


def _excluded(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) or path == p.rstrip("/") or path.startswith(p.rstrip("/") + "/")
               for p in patterns)


def bookgap_revision(root: Path) -> str:
    """The commit a generated file came from, as `git describe` names it, and whether
    the checkout at ``root`` differed from it.

    Every difference counts: a modified tracked file, and an untracked file git does
    not ignore (a new module a generator imports changes its output as surely as an
    edit does). A checkout with any is "<commit>-dirty (<paths>)", which the paper's
    pre-commit hook refuses, since no commit can regenerate what it made.

    The one override is PROVENANCE_EXCLUDE at the repository root: paths, globs or
    directories, one per line ('#' comments), whose differences do not count. It
    must be untracked and not ignored, so `git status` always shows it and it cannot
    become a standing exemption; it is itself a difference unless it lists itself.
    What it excludes is still named in the stamp, after the commit.
    """
    try:
        described = _git(root, "describe", "--always", "--tags")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if described.returncode != 0:
        return "unknown"
    patterns: list[str] = []
    exclude = root / PROVENANCE_EXCLUDE
    if exclude.exists():
        if _git(root, "ls-files", "--error-unmatch", PROVENANCE_EXCLUDE).returncode == 0:
            raise RuntimeError(f"{exclude} is committed; it must stay untracked, an override `git status` shows")
        if _git(root, "check-ignore", "-q", PROVENANCE_EXCLUDE).returncode == 0:
            raise RuntimeError(f"{exclude} is gitignored; it must stay visible in `git status`")
        patterns = [line.split("#", 1)[0].strip() for line in exclude.read_text().splitlines()]
        patterns = [p for p in patterns if p]
    changed = _status_paths(root)
    dirty = [p for p in changed if not _excluded(p, patterns)]
    excused = [p for p in changed if _excluded(p, patterns)]
    stamp = described.stdout.strip() + (f"-dirty ({', '.join(dirty)})" if dirty else "")
    if excused:
        stamp += f"; uncommitted but excluded by {PROVENANCE_EXCLUDE}: {', '.join(excused)}"
    return stamp


def _bookgap_revision() -> str:
    """bookgap_revision of this checkout. Worth the subprocesses: these tables are
    written into the *paper* repo, a separate git repo with a separate history, and
    without the producing commit recorded in the file nothing on the paper side says
    which version of the pipeline a number came from."""
    return bookgap_revision(Path(__file__).resolve().parent.parent)


def regenerate_command(module: str) -> str:
    """The command that reran this generator, as one to type from the bookgap root:
    through uv, as everything in the repo is run, so it works without an activated
    environment."""
    return (f"uv run python -m {module} " + " ".join(shlex.quote(a) for a in sys.argv[1:])).rstrip()


def latex_provenance(module: str) -> str:
    """A LaTeX comment footer recording how a generated .tex was produced.

    Generated tables are ``\\input`` into the paper from a different repo, so a
    reader who finds a suspicious number has no path back to its producer
    unless the file says so itself. Append the result to any generated .tex::

        path.write_text(tex + latex_provenance(__spec__.name))

    ``module`` is the dotted module path, normally ``__spec__.name`` (correct
    under ``python -m``). Comments are inert wherever an ``\\input`` is legal,
    including inside a ``tabular``.
    """
    cmd = regenerate_command(module)
    return (
        "\n"
        "% ---------------------------------------------------------------\n"
        f"% GENERATED FILE -- do not hand-edit; regenerate with:\n"
        f"%   {cmd}\n"
        f"% bookgap revision: {_bookgap_revision()}\n"
        "% (run from the bookgap root; paper/'s `make artifacts` reruns the generators\n"
        "% it lists, and any other needs the command above.)\n"
        "% ---------------------------------------------------------------\n"
    )


def markdown_provenance(module: str) -> str:
    """The Markdown counterpart of :func:`latex_provenance`: one line naming the
    command and bookgap revision that produced a generated report."""
    cmd = regenerate_command(module)
    return (f"generated by: {cmd}  (bookgap revision {_bookgap_revision()}; "
            "regenerate with the command above, do not hand-edit)\n")


def friendly_embedder_name(embedder_model: Optional[str]) -> str:
    if embedder_model is None:
        return ""
    # First check if it's a path that needs to be converted to enum name
    enum_name = EMBEDDER_PATH_TO_NAME_MAP.get(embedder_model, embedder_model)
    return EMBEDDER_DISPLAY_NAME_MAP.get(enum_name, enum_name)

# Mapping from raw denoiser identifiers to friendly display names.
# Each entry maps to a tuple of (latex_display, plain_display).
_DENOISER_DISPLAY_NAME_MAP: dict[str, tuple[str, str]] = {
    # CCLIP family (trace-normalized canonical variants; the un-normalized
    # versions live under *_DEPRECATED enum entries and are not surfaced here).
    "CCP":     (r"$\mathrm{CCLIP}(\alpha=0)$",    "CCLIP(α=0)"),
    "CCLIP_01": (r"$\mathrm{CCLIP}(\alpha=0.01)$", "CCLIP(α=0.01)"),
    "CCLIP_1": (r"$\mathrm{CCLIP}(\alpha=0.1)$",  "CCLIP(α=0.1)"),
    "CCLIP":   (r"$\mathrm{CCLIP}(\alpha=0.5)$",  "CCLIP(α=0.5)"),
    "LIP":     (r"$\mathrm{CCLIP}(\alpha=1)$",    "CCLIP(α=1)"),
    "CITATION_ERROR_LDA": ("GRAPH_ERROR", "GRAPH_ERROR"),
    # Other denoisers that appear in the bake-off table by enum name only;
    # render them with hyphens where the math name conventionally uses one.
    "ANTI_LDA":     ("Anti-LDA",   "Anti-LDA"),
    "ANTI_CSP":     ("Anti-CSP",   "Anti-CSP"),
    "AUG_LPP":      ("Aug-LPP",    "Aug-LPP"),
    "SYM_NORM_LPP": ("Norm-LPP",   "Norm-LPP"),
    "JAD_EQUAL":    ("JAD",        "JAD"),
    "JAD_EQUAL_DEPRECATED": ("JAD (pre-fix)", "JAD (pre-fix)"),
}


def friendly_denoiser_name(denoiser: Optional[str], *, latex: bool = True) -> str:
    """Return a friendly display name for a denoiser.

    Args:
        denoiser: Raw denoiser identifier (e.g. "CCLIP", "NONE", etc.).
        latex: If True, return a LaTeX/mathtext enhanced version when available.

    Returns:
        A user-friendly name. Falls back to the raw identifier (or empty string
        if None) when no mapping exists.
    """
    if denoiser is None:
        return ""
    # Preserve special NONE marker verbatim.
    if denoiser == "NONE":
        return "NONE"
    mapped = _DENOISER_DISPLAY_NAME_MAP.get(str(denoiser))
    if not mapped:
        return str(denoiser)
    latex_display, plain_display = mapped
    return latex_display if latex else plain_display


COLUMN_DISPLAY_NAME_MAP = {
    "denoiser": "Denoiser",
    "drop_k": r"\makecell{$k$}",
    "proposal_book_rank_fraction_mean": r"\makecell{Book\\rank \%}",
    "proposal_article_rank_fraction_mean": r"\makecell{Article\\rank \%}",
    "proposal_article_rank_fraction_median": r"\makecell{Article rank \%\\(median)}",
    "proposal_book_rank_fraction_std": r"\makecell{Book rank \%\\(std)}",
    "gap_coverage_fraction_mean": r"\makecell{Target gap\\coverage \%age}",
    "gap_coverage_fraction_median": r"\makecell{Target gap\\coverage \%age\\(median)}",
    "proposal_gap_size_percentile_mean": r"\makecell{Proposal\\gap \%ile}",
    "target_gap_size_percentile_mean": r"\makecell{Target\\gap \%ile}",
    "proposal_gap_size_percentile": r"\makecell{Proposal\\gap \%ile}",
    "row_count": "Rows",
    "proposal_book_rank": r"\makecell{Book\\rank}",
    "proposal_book_rank_fraction": r"\makecell{Book\\rank \%}",
    "proposal_article_rank": r"\makecell{Article\\rank}",
    "proposal_article_rank_fraction": r"\makecell{Article\\rank \%}",
    "gap_coverage_fraction": r"\makecell{Target gap\\coverage \%age}",
    "gap_idx": "Gap",
    "gap_size": r"\makecell{Gap\\size}",
    "gap_size_percentile": r"\makecell{Gap size\\percentile}",
    "topic_display_name": "Topic",
    "num_articles": r"articles",
    "num_books": r"books",
}

# Plain text versions for plot titles (without LaTeX markup)
COLUMN_DISPLAY_NAME_MAP_PLAIN = {
    "gap_coverage_fraction_mean": r"\makecell{Target gap\\coverage \%age}",
    "proposal_gap_size_percentile_mean": r"\makecell{Proposal\\gap \%ile}",
}


_MAKECELL_PATTERN = re.compile(r"\\makecell\{(.*)\}")
_DOUBLE_BACKSLASH_PATTERN = re.compile(r"\s*\\\\\s*")
_SINGLE_BACKSLASH_PATTERN = re.compile(r"\\")


def friendly_column_name(column: str, latex: bool = True) -> str:
    value = COLUMN_DISPLAY_NAME_MAP.get(column, column)
    if latex:
        return value

    match = _MAKECELL_PATTERN.fullmatch(value)
    if match:
        value = match.group(1)

    value = _DOUBLE_BACKSLASH_PATTERN.sub(" ", value)
    value = _SINGLE_BACKSLASH_PATTERN.sub("", value)
    return value

@dataclass
class RunMetadata:
    denoiser: Optional[str]
    drop_k: Optional[int]
    embedder_model: Optional[str]
    num_articles: Optional[int]
    num_books: Optional[int]


def find_run_directories(outputs_dir: Path) -> Iterable[Path]:
    """Yield candidate run directories containing a Hydra config."""
    if not outputs_dir.exists():
        raise FileNotFoundError(f"Outputs directory {outputs_dir} does not exist")

    config_paths = sorted(outputs_dir.rglob("config.yaml"))
    for config_path in config_paths:
        if config_path.parent.name != ".hydra":
            continue
        run_dir = config_path.parent.parent
        if run_dir.is_dir():
            yield run_dir


def load_run_metadata(run_dir: Path) -> Optional[RunMetadata]:
    config_path = run_dir / ".hydra" / "config.yaml"
    if not config_path.exists():
        LOGGER.warning("Missing config.yaml in %s", run_dir)
        return None

    config = OmegaConf.load(config_path)

    denoiser = OmegaConf.select(config, "cloud.denoiser", default=None)
    drop_k = OmegaConf.select(config, "cloud.drop_k", default=None)
    # Try the current schema (cloud.embedder.model_name, a nested config
    # object) first, then fall back to the legacy flat cloud.embedder_model
    # path for backward compatibility with pre-2026-05 runs.
    embedder_model = OmegaConf.select(config, "cloud.embedder.model_name", default=None)
    if embedder_model is None:
        embedder_model = OmegaConf.select(config, "cloud.embedder_model", default=None)
    num_articles = OmegaConf.select(config, "llm.num_articles", default=None)
    num_books = OmegaConf.select(config, "llm.num_books", default=None)

    return RunMetadata(
        denoiser=str(denoiser) if denoiser is not None else None,
        drop_k=int(drop_k) if drop_k is not None else None,
        embedder_model=str(embedder_model) if embedder_model is not None else None,
        num_articles=int(num_articles) if num_articles is not None else None,
        num_books=int(num_books) if num_books is not None else None,
    )


def load_results_dataframe(run_dir: Path) -> Optional[pd.DataFrame]:
    csv_path = run_dir / "gaps_analysis_results.csv"
    if not csv_path.exists():
        LOGGER.warning("Missing gaps_analysis_results.csv in %s", run_dir)
        return None

    try:
        return pd.read_csv(csv_path)
    except Exception as exc:  # pragma: no cover - unexpected IO errors
        LOGGER.warning("Failed to read %s: %s", csv_path, exc)
        return None


def topics_with_books(results: pd.DataFrame) -> pd.DataFrame:
    """The rows of a run's gaps_analysis_results.csv whose topic has books.

    A gap's radius is the distance to the nearest book, and both of the paper's
    metrics measure a proposal against existing books, so a topic with none has
    no gap to measure: its coverage is a vacuous 100% and its percentile is
    undefined. The paper evaluates on the topics with books, and every per-topic
    statistic goes through here so that they all count the same topics.
    """
    return results[results["num_books"] > 0]


def valid_rank_fraction_mask(df: pd.DataFrame) -> pd.Series:
    if PROPOSAL_BOOK_RANK_FRACTION_COLUMN not in df.columns:
        raise KeyError(
            f"Column '{PROPOSAL_BOOK_RANK_FRACTION_COLUMN}' missing from dataframe"
        )
    column = df[PROPOSAL_BOOK_RANK_FRACTION_COLUMN]
    return column.notna() & (column != -1)


def relative_run_path(run_dir: Path, outputs_dir: Path) -> Path:
    try:
        return run_dir.relative_to(outputs_dir)
    except ValueError:
        return run_dir


def add_per_topic_gap_idx(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'per_topic_gap_idx' column to the dataframe.
    
    This column represents the gap index within each topic, computed as the
    cumulative count of rows within each topic_id group. Gaps are assumed to
    be ordered by decreasing gap_size within each topic.
    
    If a 'gap_size' column is present, validates that gap sizes are non-increasing
    within each topic.
    
    Args:
        df: DataFrame containing at least a 'topic_id' column
        
    Returns:
        A copy of the input DataFrame with the 'per_topic_gap_idx' column added
        
    Raises:
        ValueError: If 'topic_id' column is missing from the dataframe or if
                   gap_size increases within any topic
    """
    if "topic_id" not in df.columns:
        raise ValueError("Column 'topic_id' missing from dataframe")
    
    # Validate gap_size is non-increasing within each topic
    if "gap_size" in df.columns:
        for topic_id, topic_df in df.groupby("topic_id", sort=False):
            gap_sizes = topic_df["gap_size"].tolist()
            previous_size = None
            for size in gap_sizes:
                if previous_size is not None and pd.notna(previous_size) and pd.notna(size):
                    if float(size) > float(previous_size):
                        raise ValueError(
                            f"Gap size increased within topic {topic_id}: "
                            f"{previous_size} -> {size}"
                        )
                previous_size = size
    
    result = df.copy()
    result["per_topic_gap_idx"] = result.groupby("topic_id", sort=False).cumcount()
    return result


def filter_to_gap_idx(df: pd.DataFrame, gap_idx: int) -> pd.DataFrame:
    """
    Filter dataframe to only include rows matching the specified gap index.
    
    Args:
        df: DataFrame containing a 'per_topic_gap_idx' column
        gap_idx: The gap index to filter to (0 = first/largest gap per topic)
        
    Returns:
        A filtered copy of the DataFrame containing only rows where
        per_topic_gap_idx equals gap_idx
        
    Raises:
        ValueError: If 'per_topic_gap_idx' column is missing from the dataframe
    """
    if "per_topic_gap_idx" not in df.columns:
        raise ValueError(
            "Column 'per_topic_gap_idx' missing from dataframe. "
            "Did you forget to call add_per_topic_gap_idx()?"
        )
    
    return df[df["per_topic_gap_idx"] == gap_idx].copy()
