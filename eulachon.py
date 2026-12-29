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
# Upper bound for one reply, including a reasoning model's hidden reasoning tokens.
# The Anthropic SDK refuses non-streaming requests above about 21,000 tokens, and
# gpt-4o accepts at most 16,384.
MAX_OUTPUT_TOKENS = 16000

ANTHROPIC_S = "anthropic"
OPENAI_S = "openai"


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
    """Return a --stat summary of files changed between base and head.

    Args:
        repo: An open GitPython Repo object.
        base: The base branch or ref.
        head: The head branch or ref.

    Returns:
        A multi-line string with file-change statistics.
    """
    return repo.git.diff(base, head, stat=True)


def get_diff(
    repo: git.Repo,
    base: str,
    head: str,
    max_lines: int = MAX_DIFF_LINES,
) -> tuple[str, bool]:
    """Return the unified diff between base and head, truncated to max_lines.

    Args:
        repo: An open GitPython Repo object.
        base: The base branch or ref.
        head: The head branch or ref.
        max_lines: Maximum number of lines to return from the diff.

    Returns:
        A tuple of (diff_text, was_truncated).
    """
    full_diff: str = repo.git.diff(base, head)
    lines = full_diff.splitlines()
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]), True
    return full_diff, False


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
        subject = c.message.strip().splitlines()[0]
        commit_lines.append(f"  {short_hash}  {subject}")

    commit_section = "\n".join(commit_lines) if commit_lines else "  (no commits found)"

    truncation_note = (
        "\n[NOTE: The diff was truncated due to its size. Only the first portion is shown.]\n"
        if diff_truncated
        else ""
    )

    stat_section = stat.strip() if stat.strip() else "(no file changes)"

    prompt = textwrap.dedent(f"""\
        You are a technical writer generating a changelog for a software project.

        Analyze the git changes introduced in '{head}' compared to '{base}'.

        ## Commits ({len(commits)} total)

        {commit_section}

        ## Changed Files

        {stat_section}

        ## Code Diff
        {truncation_note}
        ```diff
        {diff}
        ```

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
    """)
    return prompt


def describe_api_error(exc: Exception, api_key: str) -> str:
    """Describe an SDK exception in one short message that never contains the API key.

    Args:
        exc: The exception raised by the 'anthropic' or 'openai' package.
        api_key: The API key used for the request, removed from the description.

    Returns:
        The HTTP status and the API's own message, or the exception text if the
        request never got a response.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        description = str(exc)
    else:
        description = f"HTTP {status}"
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            # Anthropic nests the details under "error"; the OpenAI SDK unwraps them.
            error = body.get("error", body)
            if isinstance(error, dict) and error.get("message"):
                description += f": {error['message']}"
    return description.replace(api_key, "[API key]") if api_key else description


def check_reply(text: str, truncated: bool) -> str:
    """Reject an empty model reply and warn on stderr about a truncated one.

    Args:
        text: The text of the model's reply.
        truncated: Whether the model stopped because it ran out of tokens.

    Returns:
        The reply text, unchanged.

    Raises:
        RuntimeError: If the reply contains no text.
    """
    if not text.strip():
        if truncated:
            raise RuntimeError(
                "The model ran out of tokens before writing any of the changelog."
            )
        raise RuntimeError("The model returned an empty reply.")
    if truncated:
        print(
            "Warning: The model ran out of tokens, so the changelog is incomplete.",
            file=sys.stderr,
        )
    return text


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
        RuntimeError: If the request fails, or the model declines or returns no text.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required to use Claude. "
            "Install it with: pip install anthropic"
        ) from exc

    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.AnthropicError as exc:
        raise RuntimeError(
            f"Claude API request failed: {describe_api_error(exc, api_key)}"
        ) from exc

    if message.stop_reason == "refusal":
        raise RuntimeError("Claude declined to generate the changelog.")
    # Thinking blocks can come before the text, so do not rely on the first block.
    text = "".join(block.text for block in message.content if block.type == "text")
    truncated = message.stop_reason in ("max_tokens", "model_context_window_exceeded")
    return check_reply(text, truncated)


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
        RuntimeError: If the request fails, or the model declines or returns no text.
    """
    try:
        import openai
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required to use OpenAI. "
            "Install it with: pip install openai"
        ) from exc

    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=MAX_OUTPUT_TOKENS,
        )
    except openai.OpenAIError as exc:
        raise RuntimeError(
            f"OpenAI API request failed: {describe_api_error(exc, api_key)}"
        ) from exc

    choice = response.choices[0]
    if choice.finish_reason == "content_filter" or choice.message.refusal:
        raise RuntimeError("OpenAI declined to generate the changelog.")
    return check_reply(choice.message.content or "", choice.finish_reason == "length")


def generate_changelog(
    repo_path: str,
    base: str,
    head: str,
    provider: str,
    model: str,
    api_key: str,
    max_diff_lines: int,
) -> str:
    """Generate a changelog for changes between base and head in a git repository.

    Args:
        repo_path: Path to the git repository root (or any subdirectory).
        base: Base branch or ref (e.g. 'main', 'v1.0.0').
        head: Head branch or ref to compare against base (e.g. 'feature/x', 'HEAD').
        provider: LLM provider to use: 'claude' or 'openai'.
        model: Model name override. Uses the provider's default model if None.
        api_key: API key for the provider.
        max_diff_lines: Maximum number of unified diff lines to include in the prompt.

    Returns:
        The generated changelog as a Markdown-formatted string.

    Raises:
        ValueError: If provider is not 'claude' or 'openai', or if repo_path is not
            a valid git repository.
        EnvironmentError: If no API key is provided and the environment variable is unset.
        ImportError: If the required provider package is not installed.
    """

    provider = provider.lower()
    if provider not in (ANTHROPIC_S, OPENAI_S):
        raise ValueError(
            f"Invalid provider '{provider}'. Must be '{ANTHROPIC_S}' or '{OPENAI_S}'."
        )
    try:
        repo = git.Repo(repo_path, search_parent_directories=True)
    except git.InvalidGitRepositoryError:
        raise ValueError(f"'{repo_path}' is not a valid git repository.")

    commits = get_commits_between(repo, base, head)
    stat = get_diff_stat(repo, base, head)
    diff, diff_truncated = get_diff(repo, base, head, max_lines=max_diff_lines)

    prompt = build_prompt(commits, stat, diff, diff_truncated, base, head)

    if provider == ANTHROPIC_S:
        return generate_with_claude(prompt, model, api_key)
    else:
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
