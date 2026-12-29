#!/usr/bin/env python3
"""
eulachon - Generate changelogs from git diffs using LLM APIs (Claude or OpenAI).

Usage:
    python eulachon.py --base main --head feature/my-feature --provider claude
    python eulachon.py --base v1.0.0 --head v1.1.0 --provider openai --output CHANGELOG.md
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
from typing import Optional

import git
import toml

CLAUDE_MODEL = "claude-sonnet-4-6"
OPENAI_MODEL = "gpt-5-mini"
MAX_DIFF_LINES = 3000

ANTHROPIC_S = "anthropic"
OPENAI_S = "openai"


def check_refs(repo: git.Repo, base: str, head: str) -> None:
    """Check that base and head can be compared.

    Args:
        repo: An open GitPython Repo object.
        base: The base branch or ref.
        head: The head branch or ref.

    Raises:
        ValueError: If either ref is not a commit, or if they share no common ancestor.
    """
    for ref in (base, head):
        message = f"'{ref}' is not a known branch, tag, or commit."
        # Git would read a leading dash as an option rather than a ref.
        if ref.startswith("-"):
            raise ValueError(message)
        try:
            repo.git.rev_parse("--verify", "--quiet", f"{ref}^{{commit}}")
        except git.GitCommandError as exc:
            # Any other status is a problem with the repository, not the ref.
            if exc.status != 1:
                raise
            raise ValueError(message) from exc

    if not repo.merge_base(base, head):
        raise ValueError(
            f"'{base}' and '{head}' have no common ancestor. Their histories are "
            "unrelated, or the repository is a shallow clone."
        )


def get_commits_between(repo: git.Repo, base: str, head: str) -> list[git.Commit]:
    """Return commits reachable from head but not from base.

    Args:
        repo: An open GitPython Repo object.
        base: The base branch or ref (e.g. 'main').
        head: The head branch or ref to compare against base.

    Returns:
        Ordered list of Commit objects (newest first).
    """
    return list(repo.iter_commits(f"{base}..{head}"))


def get_diff_stat(repo: git.Repo, base: str, head: str) -> str:
    """Return a --stat summary of files changed on head since it diverged from base.

    Args:
        repo: An open GitPython Repo object.
        base: The base branch or ref.
        head: The head branch or ref.

    Returns:
        A multi-line string with file-change statistics.
    """
    return repo.git.diff(f"{base}...{head}", stat=True)


def get_diff(
    repo: git.Repo,
    base: str,
    head: str,
    max_lines: int = MAX_DIFF_LINES,
) -> tuple[str, bool]:
    """Return the unified diff of head since it diverged from base.

    Changes made only on base after the two diverged are not included. The diff is
    truncated to max_lines.

    Args:
        repo: An open GitPython Repo object.
        base: The base branch or ref.
        head: The head branch or ref.
        max_lines: Maximum number of lines to return from the diff.

    Returns:
        A tuple of (diff_text, was_truncated).
    """
    full_diff: str = repo.git.diff(f"{base}...{head}")
    lines = full_diff.split("\n")
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]), True
    return full_diff, False


def get_subject(commit: git.Commit) -> str:
    """Return the first line of a commit message.

    Args:
        commit: The commit to describe.

    Returns:
        The subject line, or '(no message)' if the commit message is empty.
    """
    message = commit.message
    # GitPython leaves the message as bytes when it cannot decode it.
    if isinstance(message, bytes):
        message = message.decode("utf-8", "replace")
    lines = message.strip().splitlines()
    return lines[0] if lines else "(no message)"


def replace_surrogates(text: str) -> str:
    """Replace lone surrogates, which cannot be encoded as UTF-8, with U+FFFD.

    GitPython decodes bytes that are not valid UTF-8 to surrogates.

    Args:
        text: Text that may contain surrogates.

    Returns:
        The text with every surrogate replaced.
    """
    return "".join("\ufffd" if "\ud800" <= c <= "\udfff" else c for c in text)


def build_prompt(
    commits: list[git.Commit],
    stat: str,
    diff: str,
    diff_truncated: bool,
    base: str,
    head: str,
) -> str:
    """Construct the LLM prompt from git data.

    Args:
        commits: List of commits unique to head.
        stat: The --stat summary of changed files.
        diff: The unified diff text (may be truncated).
        diff_truncated: Whether the diff was truncated due to size.
        base: The base branch or ref name.
        head: The head branch or ref name.

    Returns:
        A formatted prompt string ready to send to an LLM.
    """
    commit_lines: list[str] = []
    for c in commits:
        short_hash = c.hexsha[:8]
        commit_lines.append(f"  {short_hash}  {get_subject(c)}")

    commit_section = "\n".join(commit_lines) if commit_lines else "  (no commits found)"

    truncation_note = (
        "\n[NOTE: The diff was truncated due to its size. Only the first portion is shown.]\n"
        if diff_truncated
        else ""
    )

    stat_section = textwrap.dedent(stat).strip() or "(no file changes)"

    # Use a fence that is longer than any run of backticks in the diff.
    fence = "```"
    while fence in diff:
        fence += "`"

    # Dedent before formatting, as the inserted text has its own indentation.
    prompt = textwrap.dedent("""\
        You are a technical writer generating a changelog for a software project.

        Analyze the git changes introduced in '{head}' compared to '{base}'.

        ## Commits ({commit_count} total)

        {commit_section}

        ## Changed Files

        {stat_section}

        ## Code Diff
        {truncation_note}
        {fence}diff
        {diff}
        {fence}

        Generate a clear, user-focused changelog in Markdown format. \
Include only sections that have relevant content:

        - **New Features** – new user-visible functionality
        - **Bug Fixes** – issues that were resolved
        - **Breaking Changes** – changes that break backwards compatibility
        - **Improvements** – performance, refactoring, documentation, dependency updates
        - **Other** – anything that doesn't fit the above categories

        Guidelines:
        - Group related changes into a single bullet point when appropriate.
        - Write from the perspective of someone consuming or using this software.
        - Be specific but concise; avoid raw commit hashes or internal implementation jargon.
        - Omit any section that has no relevant changes.
    """).format(
        head=head,
        base=base,
        commit_count=len(commits),
        commit_section=commit_section,
        stat_section=stat_section,
        truncation_note=truncation_note,
        fence=fence,
        diff=diff,
    )
    return replace_surrogates(prompt)


def generate_with_claude(prompt: str, model: str, api_key: str) -> str:
    """Generate changelog text using the Anthropic Claude API.

    Args:
        prompt: The prompt to send to the model.
        model: The Claude model identifier to use.
        api_key: Anthropic API key.

    Returns:
        The generated changelog text.

    Raises:
        ImportError: If the 'anthropic' package is not installed.
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError(
            "The 'anthropic' package is required to use Claude. "
            "Install it with: pip install anthropic"
        )

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def generate_with_openai(prompt: str, model: str, api_key: str) -> str:
    """Generate changelog text using the OpenAI API.

    Args:
        prompt: The prompt to send to the model.
        model: The OpenAI model identifier to use.
        api_key: OpenAI API key.

    Returns:
        The generated changelog text.

    Raises:
        ImportError: If the 'openai' package is not installed.
    """
    try:
        import openai
    except ImportError:
        raise ImportError(
            "The 'openai' package is required to use OpenAI. "
            "Install it with: pip install openai"
        )

    client = openai.OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2048,
    )
    content = response.choices[0].message.content
    return content or ""


def generate_changelog(
    repo_path: str,
    base: str,
    head: str,
    provider: str,
    model: str,
    api_key: str,
    max_diff_lines: int,
) -> str:
    """Generate a changelog for changes made on head since it diverged from base.

    Args:
        repo_path: Path to the git repository root (or any subdirectory).
        base: Base branch or ref (e.g. 'main', 'v1.0.0').
        head: Head branch or ref to compare against base (e.g. 'feature/x', 'HEAD').
        provider: LLM provider to use: 'anthropic' or 'openai'.
        model: The model identifier to use.
        api_key: API key for the provider.
        max_diff_lines: Maximum number of unified diff lines to include in the prompt.

    Returns:
        The generated changelog as a Markdown-formatted string.

    Raises:
        ValueError: If provider is not 'anthropic' or 'openai', if repo_path is not
            a valid git repository, or if base and head cannot be compared.
        ImportError: If the required provider package is not installed.
    """

    provider = provider.lower()
    if provider not in (ANTHROPIC_S, OPENAI_S):
        raise ValueError(
            f"Invalid provider '{provider}'. Must be '{ANTHROPIC_S}' or '{OPENAI_S}'."
        )
    try:
        repo = git.Repo(repo_path, search_parent_directories=True)
    except git.NoSuchPathError as exc:
        raise ValueError(f"Repository path '{repo_path}' does not exist.") from exc
    except git.InvalidGitRepositoryError as exc:
        raise ValueError(f"'{repo_path}' is not a valid git repository.") from exc

    try:
        check_refs(repo, base, head)
        commits = get_commits_between(repo, base, head)
        stat = get_diff_stat(repo, base, head)
        diff, diff_truncated = get_diff(repo, base, head, max_lines=max_diff_lines)
    except git.GitError as exc:
        raise ValueError(f"Cannot compare '{base}' and '{head}': {exc}") from exc

    prompt = build_prompt(commits, stat, diff, diff_truncated, base, head)

    if provider == ANTHROPIC_S:
        return generate_with_claude(prompt, model, api_key)
    return generate_with_openai(prompt, model, api_key)


### CONFIG STUFF ###


def load_config(config_file: str) -> dict:
    """Load configuration from a TOML file.

    Args:
        config_file: Path to the TOML configuration file.
    """
    if not os.path.exists(config_file):
        return write_default_config(config_file)

    with open(config_file, "r", encoding="utf-8") as f:
        config = toml.load(f)
    return config


def write_default_config(config_file: str) -> dict:
    """Write the default configuration to a TOML file and return
    the default configuration as a dict.

    Args:
        config_file: Path to the TOML configuration file.
    """
    default_config = {
        "max_diff_lines": MAX_DIFF_LINES,
        "anthropic_model": CLAUDE_MODEL,
        "anthropic_api_key": "PUT_ANTHROPIC_API_KEY_HERE",
        "anthropic_api_key_env": "PUT_ANTHROPIC_API_KEY_ENV_VAR_HERE",
        "openai_model": OPENAI_MODEL,
        "openai_api_key": "PUT_OPENAI_API_KEY_HERE",
        "openai_api_key_env": "PUT_OPENAI_API_KEY_ENV_VAR_HERE",
    }
    try:
        os.makedirs(os.path.dirname(config_file), exist_ok=True)
        with open(config_file, "w", encoding="utf-8") as f:
            toml.dump(default_config, f)
    except Exception as e:
        print(
            f"Warning: Could not write default config to {config_file}: {e}",
            file=sys.stderr,
        )
    else:
        print(
            f"Default config written to {config_file}. Please edit it with your API keys."
        )
        exit(0)


def main() -> None:
    """Entry point for the CLI."""
    config_file = os.path.expanduser("~/.config/eulachon/config.toml")
    config = load_config(config_file)
    api_key = None
    provider: str = ""

    for key in [
        "anthropic_api_key",
        "anthropic_api_key_env",
        "openai_api_key",
        "openai_api_key_env",
    ]:
        if config.get(key) and config[key].lower() == "none":
            config[key] = None

    # Default to whichever provider has an API key set, or exit with an error if neither is set.
    if config["anthropic_api_key"] is None and config["anthropic_api_key_env"] is None:
        if config["openai_api_key"] is None and config["openai_api_key_env"] is None:
            print(
                f"Error: No API keys found in {config_file}. Please add your API keys.",
                file=sys.stderr,
            )
            sys.exit(1)
        else:
            provider = "openai"
            if config["openai_api_key_env_var"] is not None:
                api_key = os.environ.get(config["openai_api_key_env"])
            elif config["openai_api_key"] is not None:
                api_key = config["openai_api_key"]
            else:
                print(
                    f"Error: No OpenAI API key found in {config_file} or environment variable.",
                    file=sys.stderr,
                )
                sys.exit(1)
            model = config["openai_model"]
    else:
        provider = "anthropic"
        if config["anthropic_api_key_env"] is not None:
            api_key = os.environ.get(config["anthropic_api_key_env"])
        elif config["anthropic_api_key"] is not None:
            api_key = config["anthropic_api_key"]
        else:
            print(
                f"Error: No Anthropic API key found in {config_file} or environment variable.",
                file=sys.stderr,
            )
            sys.exit(1)
        model = config["anthropic_model"]

    # Parse args
    parser = argparse.ArgumentParser(
        prog="eulachon",
        description="Generate a changelog from git diffs using an LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            examples:
              %(prog)s --base main --head feature/my-feature --provider claude
              %(prog)s --base v1.0.0 --head v1.1.0 --provider openai --model gpt-4o
              %(prog)s --base main --head HEAD --provider claude --output CHANGELOG.md

            environment variables:
              ANTHROPIC_API_KEY   required when --provider claude
              OPENAI_API_KEY      required when --provider openai
        """),
    )

    parser.add_argument(
        "--repo",
        default=".",
        metavar="PATH",
        help="path to the git repository (default: current directory)",
    )
    parser.add_argument(
        "--base",
        required=True,
        metavar="REF",
        help="base branch or ref (e.g. 'main', 'v1.0.0')",
    )
    parser.add_argument(
        "--head",
        required=True,
        metavar="REF",
        help="head branch or ref to compare against base",
    )
    parser.add_argument(
        "--provider",
        default=provider,
        type=str,
        required=False,
        choices=[ANTHROPIC_S, OPENAI_S],
        help="LLM provider to use for generation",
    )
    parser.add_argument(
        "--model",
        default=model,
        required=False,
        metavar="NAME",
        help=(
            f"model to use (default: {CLAUDE_MODEL!r} for claude, "
            f"{OPENAI_MODEL!r} for openai)"
        ),
    )
    parser.add_argument(
        "--api-key",
        default=api_key,
        metavar="KEY",
        help="API key",
    )
    parser.add_argument(
        "--max-diff-lines",
        type=int,
        default=config["max_diff_lines"],
        metavar="N",
        help="max diff lines to send to the LLM",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="write the changelog to a file instead of stdout",
    )

    args = parser.parse_args()

    if args.api_key is None:
        print("Error: No API key provided")
        sys.exit(1)
    elif args.provider is None:
        print("Error: No provider specified. Check your config and CLI arguments.")
        sys.exit(1)
    elif args.api_key is None or args.api_key.lower() == "none":
        print(
            "Error: No API key found. Check your config, CLI args, and environment variables."
        )
        sys.exit(1)
    elif args.model is None:
        print("Error: No model specified. Check your config and CLI arguments.")
        sys.exit(1)

    try:
        changelog = generate_changelog(
            repo_path=args.repo,
            base=args.base,
            head=args.head,
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            max_diff_lines=args.max_diff_lines,
        )
    except (ValueError, EnvironmentError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(changelog)
        print(f"Changelog written to {args.output}")
    else:
        print(changelog)


if __name__ == "__main__":
    main()
