#!/usr/bin/env python3
"""
eulachon - Generate changelogs from git diffs using LLM APIs (Claude or OpenAI).

Usage:
    python eulachon.py --base main --head feature/my-feature --provider anthropic
    python eulachon.py --base v1.0.0 --head v1.1.0 --provider openai --output CHANGELOG.md
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import sys
import textwrap

import git
import toml

CLAUDE_MODEL = "claude-sonnet-4-6"
OPENAI_MODEL = "gpt-6-luna"
MAX_DIFF_LINES = 3000
# Longer lines of a diff, such as minified code, are shortened to this length, so
# that they do not crowd out the files after them.
MAX_DIFF_LINE_CHARS = 1000
# Limits the size of the whole diff to this number of characters times the maximum
# number of lines.
DIFF_CHARS_PER_LINE = 100
# Keep the user's git settings from changing the format of the diff.
DIFF_OPTIONS = (
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)
# Upper bound for one reply, including a reasoning model's hidden reasoning tokens.
# The Anthropic SDK refuses non-streaming requests above about 21,000 tokens, and
# gpt-4o accepts at most 16,384.
MAX_OUTPUT_TOKENS = 16000

ANTHROPIC_S = "anthropic"
OPENAI_S = "openai"
PROVIDERS = (ANTHROPIC_S, OPENAI_S)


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
    return repo.git.diff(*DIFF_OPTIONS, f"{base}...{head}", stat=True)


def shorten_line(line: str) -> str:
    """Shorten a line of a diff to MAX_DIFF_LINE_CHARS characters.

    Args:
        line: The line to shorten.

    Returns:
        The line, unchanged if it is short enough, otherwise its start and a note of
        how many characters were left out.
    """
    omitted = len(line) - MAX_DIFF_LINE_CHARS
    if omitted <= 0:
        return line
    return f"{line[:MAX_DIFF_LINE_CHARS]} [... {omitted} more characters]"


def get_diff(
    repo: git.Repo,
    base: str,
    head: str,
    max_lines: int = MAX_DIFF_LINES,
) -> tuple[str, bool]:
    """Return the unified diff of head since it diverged from base.

    Changes made only on base after the two diverged are not included. The diff is
    truncated to max_lines, and to DIFF_CHARS_PER_LINE characters per line allowed.
    Very long lines are shortened first, which does not count as truncating the diff.

    Args:
        repo: An open GitPython Repo object.
        base: The base branch or ref.
        head: The head branch or ref.
        max_lines: Maximum number of lines to return from the diff.

    Returns:
        A tuple of (diff_text, was_truncated).
    """
    raw_diff: str = repo.git.diff(*DIFF_OPTIONS, f"{base}...{head}")
    lines = [shorten_line(line) for line in raw_diff.split("\n")]
    full_diff = "\n".join(lines)
    diff = "\n".join(lines[:max_lines])
    max_chars = max_lines * DIFF_CHARS_PER_LINE
    if len(diff) > max_chars:
        # Keep the complete lines that fit, or part of the first line if none does.
        end = diff.rfind("\n", 0, max_chars + 1)
        diff = diff[: end if end > 0 else max_chars]
    return diff, len(diff) < len(full_diff)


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
    """Generate a changelog for changes made on head since it diverged from base.

    Args:
        repo_path: Path to the git repository root (or any subdirectory).
        base: Base branch or ref (e.g. 'main', 'v1.0.0').
        head: Head branch or ref to compare against base (e.g. 'feature/x', 'HEAD').
        provider: LLM provider to use: 'anthropic' or 'openai'.
        model: The model identifier to use.
        api_key: API key for the provider.
        max_diff_lines: Maximum number of unified diff lines to include in the prompt.
            The diff is also limited to DIFF_CHARS_PER_LINE times as many characters.

    Returns:
        The generated changelog as a Markdown-formatted string.

    Raises:
        ValueError: If provider is not 'anthropic' or 'openai', if repo_path is not
            a valid git repository, if base and head cannot be compared, or if
            there are no changes between them.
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

    if not commits and not diff:
        raise ValueError(
            f"No changes found. '{head}' has no commits that are not in '{base}'."
        )

    prompt = build_prompt(commits, stat, diff, diff_truncated, base, head)

    if provider == ANTHROPIC_S:
        return generate_with_claude(prompt, model, api_key)
    return generate_with_openai(prompt, model, api_key)


### CONFIG STUFF ###

DEFAULT_CONFIG = {
    "max_diff_lines": MAX_DIFF_LINES,
    "anthropic_model": CLAUDE_MODEL,
    "anthropic_api_key": "",
    "anthropic_api_key_env": "ANTHROPIC_API_KEY",
    "openai_model": OPENAI_MODEL,
    "openai_api_key": "",
    "openai_api_key_env": "OPENAI_API_KEY",
}

# Written to the config file by earlier versions, these count as unset.
PLACEHOLDERS = (
    "PUT_ANTHROPIC_API_KEY_HERE",
    "PUT_ANTHROPIC_API_KEY_ENV_VAR_HERE",
    "PUT_OPENAI_API_KEY_HERE",
    "PUT_OPENAI_API_KEY_ENV_VAR_HERE",
)


def get_config_path() -> str:
    """Return the path of the configuration file.

    Returns:
        The path below $XDG_CONFIG_HOME if that is an absolute path, otherwise
        the path below ~/.config.
    """
    config_home = os.environ.get("XDG_CONFIG_HOME", "")
    if not os.path.isabs(config_home):
        config_home = os.path.expanduser("~/.config")
    return os.path.join(config_home, "eulachon", "config.toml")


def merge_config(user_config: dict) -> dict:
    """Merge the user's settings over the default configuration.

    Args:
        user_config: Settings read from the configuration file.

    Returns:
        A dict with every known setting. Empty strings and placeholders are
        replaced by the default. API key settings of "none" become None.

    Raises:
        ValueError: If a setting has the wrong type.
    """
    config = {}
    for name, default in DEFAULT_CONFIG.items():
        value = user_config.get(name, default)
        # bool is a subclass of int, but true is not a number of lines
        if not isinstance(value, type(default)) or isinstance(value, bool):
            expected = "an integer" if isinstance(default, int) else "a string"
            raise ValueError(f"'{name}' must be {expected}")
        if isinstance(value, str):
            value = value.strip()
            if not value or value in PLACEHOLDERS:
                value = default
            elif "_api_key" in name and value.lower() == "none":
                value = None
        config[name] = value
    return config


def load_config(config_file: str) -> dict:
    """Load configuration from a TOML file, creating the file if it is missing.

    Args:
        config_file: Path to the TOML configuration file.

    Returns:
        The user's settings merged over the default configuration.

    Raises:
        ValueError: If the file is not valid TOML or a setting has the wrong type.
        EnvironmentError: If the file exists but cannot be read.
    """
    try:
        with open(config_file, "r", encoding="utf-8-sig") as f:
            return merge_config(toml.load(f))
    except (FileNotFoundError, NotADirectoryError):
        return write_default_config(config_file)
    except OSError as exc:
        raise EnvironmentError(f"Could not read the config file: {exc}") from exc
    except (ValueError, IndexError) as exc:  # toml raises both for invalid files
        raise ValueError(f"Invalid config file {config_file}: {exc}") from exc


def write_default_config(config_file: str) -> dict:
    """Write the default configuration to a TOML file and return
    the default configuration as a dict.

    An existing file is never overwritten. If the file cannot be written, a
    warning is printed.

    Args:
        config_file: Path to the TOML configuration file.

    Returns:
        The default configuration.
    """
    try:
        os.makedirs(os.path.dirname(config_file), exist_ok=True)
        # The file is meant to hold API keys, so only the owner may read it
        fd = os.open(config_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with open(fd, "w", encoding="utf-8") as f:
            toml.dump(DEFAULT_CONFIG, f)
    except OSError as exc:
        print(
            f"Warning: Could not write default config to {config_file}: {exc}",
            file=sys.stderr,
        )
    else:
        print(
            f"Default config written to {config_file}. "
            "Edit it to set your API keys and default models.",
            file=sys.stderr,
        )
    return dict(DEFAULT_CONFIG)


def resolve_api_key(config: dict, provider: str) -> str | None:
    """Look up the API key of a provider in the environment and the config.

    Args:
        config: The merged configuration.
        provider: LLM provider whose key to look up.

    Returns:
        The environment variable's value if set, otherwise the key from the
        config, or None if there is neither.
    """
    env_name = config[f"{provider}_api_key_env"]
    env_key = os.environ.get(env_name, "").strip() if env_name else ""
    return env_key or config[f"{provider}_api_key"] or None


def resolve_provider(config: dict, provider: str | None) -> tuple[str, str]:
    """Choose the provider and look up its API key.

    Args:
        config: The merged configuration.
        provider: Provider given on the command line, if any.

    Returns:
        A tuple of (provider, api_key).

    Raises:
        ValueError: If there is no API key for the provider, or for any provider
            if none was given.
    """
    candidates = [provider] if provider else PROVIDERS
    for name in candidates:
        key = resolve_api_key(config, name)
        if key:
            return name, key

    # Skip anything that is no variable name: it may be a key set by mistake
    env_names = [config[f"{name}_api_key_env"] or "" for name in candidates]
    env_hint = " or ".join(name for name in env_names if name.isidentifier())
    raise ValueError(
        f"No API key found for {' or '.join(candidates)}. "
        + (f"Set the environment variable {env_hint}, or add" if env_hint else "Add")
        + f" a key to {get_config_path()}, or pass "
        + ("--api-key." if provider else "--provider and --api-key.")
    )


### COMMAND LINE ###


def get_version() -> str:
    """Return the version of the installed package.

    Returns:
        The version, or a note if eulachon runs from a checkout without being
        installed.
    """
    try:
        return importlib.metadata.version("eulachon")
    except importlib.metadata.PackageNotFoundError:
        return "unknown (not installed)"


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser.

    Returns:
        The parser. Options that can also be set elsewhere default to None.
    """
    parser = argparse.ArgumentParser(
        prog="eulachon",
        description="Generate a changelog from git diffs using an LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            examples:
              %(prog)s --base main --head feature/my-feature
              %(prog)s --base v1.0.0 --head v1.1.0 --provider openai --model gpt-6.1-terra
              %(prog)s --base main --head HEAD --provider anthropic --output CHANGELOG.md

            API key, first match wins:
              1. --api-key (requires --provider)
              2. the environment variable ANTHROPIC_API_KEY or OPENAI_API_KEY
                 (the config file can name a different one)
              3. anthropic_api_key or openai_api_key in the config file

            config file:
              $XDG_CONFIG_HOME/eulachon/config.toml if XDG_CONFIG_HOME is an absolute
              path, otherwise ~/.config/eulachon/config.toml. Created on the first run.
              Its settings override the built-in defaults; options override both.
        """),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
        help="show the version and exit",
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
        choices=PROVIDERS,
        help=(
            "LLM provider to use for generation (default: the first of "
            f"{', '.join(PROVIDERS)} that has an API key)"
        ),
    )
    parser.add_argument(
        "--model",
        metavar="NAME",
        help=(
            "model to use (default: the provider's model in the config file, or "
            f"{CLAUDE_MODEL!r} for anthropic, {OPENAI_MODEL!r} for openai)"
        ),
    )
    parser.add_argument(
        "--api-key",
        metavar="KEY",
        help="API key for the provider; requires --provider",
    )
    parser.add_argument(
        "--max-diff-lines",
        type=int,
        metavar="N",
        help=(
            "max diff lines to send to the LLM (default: max_diff_lines in the "
            f"config file, or {MAX_DIFF_LINES})"
        ),
    )
    parser.add_argument(
        "--output",
        metavar="FILE",
        help="write the changelog to a file instead of stdout",
    )
    return parser


def print_changelog(changelog: str) -> None:
    """Print the changelog to stdout.

    Characters that stdout's encoding lacks are replaced by '?', with a warning,
    so that the changelog is not lost.

    Args:
        changelog: The generated changelog.
    """
    try:
        print(changelog)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(changelog.encode(encoding, errors="replace").decode(encoding))
        print(
            f"Warning: Replaced characters that cannot be printed as {encoding}",
            file=sys.stderr,
        )


def write_changelog(changelog: str, output: str | None) -> None:
    """Write the changelog to a file, or to stdout if no file is given.

    If the file cannot be written, the changelog is printed to stdout instead
    and the program exits with status 1.

    Args:
        changelog: The generated changelog.
        output: Path of the file to write, if any.
    """
    if not output:
        print_changelog(changelog)
        return

    try:
        # Only lone surrogates cannot be encoded as UTF-8
        with open(output, "w", encoding="utf-8", errors="replace") as f:
            f.write(changelog)
    except OSError as exc:
        print(f"Error: Could not write the changelog: {exc}", file=sys.stderr)
        print_changelog(changelog)
        sys.exit(1)
    print(f"Changelog written to {output}", file=sys.stderr)


def main() -> None:
    """Entry point for the CLI."""
    parser = build_parser()
    args = parser.parse_args()
    provider = args.provider
    api_key = (args.api_key or "").strip()
    if api_key and not provider:
        # Guessing could send the key to the wrong company
        parser.error("--api-key requires --provider")

    try:
        config = load_config(get_config_path())
        if not api_key:
            provider, api_key = resolve_provider(config, provider)
        max_diff_lines = args.max_diff_lines
        if max_diff_lines is None:
            max_diff_lines = config["max_diff_lines"]
        changelog = generate_changelog(
            repo_path=args.repo,
            base=args.base,
            head=args.head,
            provider=provider,
            model=args.model or config[f"{provider}_model"],
            api_key=api_key,
            max_diff_lines=max_diff_lines,
        )
    except (ValueError, EnvironmentError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    write_changelog(changelog, args.output)


if __name__ == "__main__":
    main()
