#!/usr/bin/env python3
"""Tests for eulachon.py"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import ANY, MagicMock, patch

# Make eulachon importable when running from this directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import git

from eulachon import (
    CLAUDE_MODEL,
    MAX_DIFF_LINES,
    OPENAI_MODEL,
    build_prompt,
    generate_changelog,
    generate_with_claude,
    generate_with_openai,
    get_commits_between,
    get_diff,
    get_diff_stat,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_commit(
    hexsha: str = "abcdef1234567890",
    message: str = "Fix a bug\n",
) -> MagicMock:
    """Create a mock git.Commit with the minimum attributes needed by eulachon."""
    commit = MagicMock(spec=git.Commit)
    commit.hexsha = hexsha
    commit.message = message
    return commit


class _MockAPIError(Exception):
    """Stand-in for the base exceptions of the anthropic and openai packages."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        body: object | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
            self.body = body


def _make_anthropic_mock(
    response_text: str = "changelog", stop_reason: str = "end_turn"
) -> MagicMock:
    """Return a mock `anthropic` module whose client produces response_text."""
    mock_content = MagicMock()
    mock_content.type = "text"
    mock_content.text = response_text
    mock_message = MagicMock()
    mock_message.content = [mock_content]
    mock_message.stop_reason = stop_reason
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    mock_module = MagicMock()
    mock_module.AnthropicError = _MockAPIError
    mock_module.Anthropic.return_value = mock_client
    return mock_module


def _make_openai_mock(
    response_text: str | None = "changelog",
    finish_reason: str = "stop",
    refusal: str | None = None,
) -> MagicMock:
    """Return a mock `openai` module whose client produces response_text."""
    mock_choice = MagicMock()
    mock_choice.finish_reason = finish_reason
    mock_choice.message.content = response_text
    mock_choice.message.refusal = refusal
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    mock_module = MagicMock()
    mock_module.OpenAIError = _MockAPIError
    mock_module.OpenAI.return_value = mock_client
    return mock_module


# ---------------------------------------------------------------------------
# get_commits_between
# ---------------------------------------------------------------------------


class TestGetCommitsBetween(unittest.TestCase):
    def test_returns_list_of_commits(self) -> None:
        mock_repo = MagicMock()
        commits = [
            _make_mock_commit(),
            _make_mock_commit("deadbeef12345678", "Add feature\n"),
        ]
        mock_repo.iter_commits.return_value = iter(commits)

        result = get_commits_between(mock_repo, "main", "feature")

        mock_repo.iter_commits.assert_called_once_with("main..feature")
        self.assertEqual(result, commits)

    def test_returns_empty_list_when_no_commits(self) -> None:
        mock_repo = MagicMock()
        mock_repo.iter_commits.return_value = iter([])

        result = get_commits_between(mock_repo, "main", "feature")

        self.assertEqual(result, [])

    def test_uses_correct_dotdot_range(self) -> None:
        mock_repo = MagicMock()
        mock_repo.iter_commits.return_value = iter([])

        get_commits_between(mock_repo, "v1.0.0", "v2.0.0")

        mock_repo.iter_commits.assert_called_once_with("v1.0.0..v2.0.0")


# ---------------------------------------------------------------------------
# get_diff_stat
# ---------------------------------------------------------------------------


class TestGetDiffStat(unittest.TestCase):
    def test_calls_git_diff_with_stat_flag(self) -> None:
        mock_repo = MagicMock()
        expected = " file.py | 10 +++++-----\n 1 file changed"
        mock_repo.git.diff.return_value = expected

        result = get_diff_stat(mock_repo, "main", "feature")

        mock_repo.git.diff.assert_called_once_with("main", "feature", stat=True)
        self.assertEqual(result, expected)

    def test_passes_refs_through(self) -> None:
        mock_repo = MagicMock()
        mock_repo.git.diff.return_value = ""

        get_diff_stat(mock_repo, "v1.0.0", "HEAD")

        mock_repo.git.diff.assert_called_once_with("v1.0.0", "HEAD", stat=True)


# ---------------------------------------------------------------------------
# get_diff
# ---------------------------------------------------------------------------


class TestGetDiff(unittest.TestCase):
    def test_returns_full_diff_when_under_limit(self) -> None:
        mock_repo = MagicMock()
        diff_text = "line1\nline2\nline3"
        mock_repo.git.diff.return_value = diff_text

        result, truncated = get_diff(mock_repo, "main", "feature", max_lines=100)

        self.assertEqual(result, diff_text)
        self.assertFalse(truncated)

    def test_truncates_diff_that_exceeds_max_lines(self) -> None:
        mock_repo = MagicMock()
        lines = [f"line {i}" for i in range(50)]
        mock_repo.git.diff.return_value = "\n".join(lines)

        result, truncated = get_diff(mock_repo, "main", "feature", max_lines=10)

        self.assertEqual(result, "\n".join(lines[:10]))
        self.assertTrue(truncated)

    def test_not_truncated_when_exactly_at_limit(self) -> None:
        mock_repo = MagicMock()
        lines = [f"line {i}" for i in range(10)]
        mock_repo.git.diff.return_value = "\n".join(lines)

        result, truncated = get_diff(mock_repo, "main", "feature", max_lines=10)

        self.assertFalse(truncated)
        self.assertEqual(len(result.splitlines()), 10)

    def test_calls_git_diff_without_extra_flags(self) -> None:
        mock_repo = MagicMock()
        mock_repo.git.diff.return_value = ""

        get_diff(mock_repo, "v1.0", "v2.0")

        mock_repo.git.diff.assert_called_once_with("v1.0", "v2.0")

    def test_handles_empty_diff(self) -> None:
        mock_repo = MagicMock()
        mock_repo.git.diff.return_value = ""

        result, truncated = get_diff(mock_repo, "main", "feature")

        self.assertEqual(result, "")
        self.assertFalse(truncated)


# ---------------------------------------------------------------------------
# build_prompt
# ---------------------------------------------------------------------------


class TestBuildPrompt(unittest.TestCase):
    def test_includes_base_branch_name(self) -> None:
        prompt = build_prompt([], "", "", False, "main", "feature")
        self.assertIn("main", prompt)

    def test_includes_head_branch_name(self) -> None:
        prompt = build_prompt([], "", "", False, "main", "feature/my-thing")
        self.assertIn("feature/my-thing", prompt)

    def test_includes_commit_short_hash(self) -> None:
        commits = [_make_mock_commit("abcdef1234567890", "Add login page\n")]
        prompt = build_prompt(commits, "", "", False, "main", "feature")
        self.assertIn("abcdef12", prompt)

    def test_includes_only_commit_subject_not_body(self) -> None:
        commits = [
            _make_mock_commit("abcdef1234567890", "Add login page\n\nDetailed body.")
        ]
        prompt = build_prompt(commits, "", "", False, "main", "feature")
        self.assertIn("Add login page", prompt)
        self.assertNotIn("Detailed body", prompt)

    def test_includes_diff_content(self) -> None:
        unique_diff = "some_unique_diff_content_xyz"
        prompt = build_prompt([], "", unique_diff, False, "main", "feature")
        self.assertIn(unique_diff, prompt)

    def test_includes_stat_content(self) -> None:
        prompt = build_prompt([], "file.py | 5 +++++", "", False, "main", "feature")
        self.assertIn("file.py | 5 +++++", prompt)

    def test_includes_truncation_note_when_diff_was_truncated(self) -> None:
        prompt = build_prompt([], "", "", True, "main", "feature")
        self.assertIn("truncated", prompt.lower())

    def test_no_truncation_note_when_diff_was_not_truncated(self) -> None:
        prompt = build_prompt([], "", "", False, "main", "feature")
        self.assertNotIn("truncated", prompt.lower())

    def test_handles_empty_commits_list(self) -> None:
        prompt = build_prompt([], "", "", False, "main", "feature")
        self.assertIn("no commits found", prompt)

    def test_includes_commit_count(self) -> None:
        commits = [_make_mock_commit() for _ in range(5)]
        prompt = build_prompt(commits, "", "", False, "main", "feature")
        self.assertIn("5", prompt)

    def test_empty_stat_shows_fallback(self) -> None:
        prompt = build_prompt([], "", "", False, "main", "feature")
        self.assertIn("no file changes", prompt)

    def test_multiple_commits_all_present(self) -> None:
        commits = [
            _make_mock_commit("aaaa000011112222", "First commit\n"),
            _make_mock_commit("bbbb000011112222", "Second commit\n"),
        ]
        prompt = build_prompt(commits, "", "", False, "main", "feature")
        self.assertIn("aaaa0000", prompt)
        self.assertIn("First commit", prompt)
        self.assertIn("bbbb0000", prompt)
        self.assertIn("Second commit", prompt)


# ---------------------------------------------------------------------------
# generate_with_claude
# ---------------------------------------------------------------------------


class TestGenerateWithClaude(unittest.TestCase):
    def test_returns_response_text(self) -> None:
        mock_anthropic = _make_anthropic_mock("Generated changelog text")
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            result = generate_with_claude("prompt", CLAUDE_MODEL, "test-key")
        self.assertEqual(result, "Generated changelog text")

    def test_initializes_client_with_api_key(self) -> None:
        mock_anthropic = _make_anthropic_mock()
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            generate_with_claude("prompt", CLAUDE_MODEL, "my-api-key")
        mock_anthropic.Anthropic.assert_called_once_with(api_key="my-api-key")

    def test_passes_model_to_messages_create(self) -> None:
        mock_anthropic = _make_anthropic_mock()
        mock_client = mock_anthropic.Anthropic.return_value
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            generate_with_claude("prompt", "claude-3-5-sonnet-latest", "key")
        call_kwargs = mock_client.messages.create.call_args[1]
        self.assertEqual(call_kwargs["model"], "claude-3-5-sonnet-latest")

    def test_passes_prompt_as_user_message(self) -> None:
        mock_anthropic = _make_anthropic_mock()
        mock_client = mock_anthropic.Anthropic.return_value
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            generate_with_claude("my specific prompt", CLAUDE_MODEL, "key")
        call_kwargs = mock_client.messages.create.call_args[1]
        self.assertEqual(call_kwargs["messages"][0]["content"], "my specific prompt")
        self.assertEqual(call_kwargs["messages"][0]["role"], "user")

    def test_raises_import_error_when_package_missing(self) -> None:
        with patch.dict(sys.modules, {"anthropic": None}):
            with self.assertRaises(ImportError) as ctx:
                generate_with_claude("prompt", "model", "key")
        self.assertIn("anthropic", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, ImportError)

    def test_passes_output_token_limit(self) -> None:
        mock_anthropic = _make_anthropic_mock()
        mock_client = mock_anthropic.Anthropic.return_value
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            with patch("eulachon.MAX_OUTPUT_TOKENS", 1234):
                generate_with_claude("prompt", CLAUDE_MODEL, "key")
        call_kwargs = mock_client.messages.create.call_args[1]
        self.assertEqual(call_kwargs["max_tokens"], 1234)

    def test_joins_text_blocks_and_skips_other_blocks(self) -> None:
        mock_anthropic = _make_anthropic_mock()
        message = mock_anthropic.Anthropic.return_value.messages.create.return_value
        message.content = [
            MagicMock(spec=["type", "thinking"], type="thinking"),
            MagicMock(type="text", text="## Bug Fixes\n"),
            MagicMock(type="text", text="- One fix"),
        ]
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            result = generate_with_claude("prompt", CLAUDE_MODEL, "key")
        self.assertEqual(result, "## Bug Fixes\n- One fix")

    def test_complete_reply_prints_no_warning(self) -> None:
        with patch.dict(sys.modules, {"anthropic": _make_anthropic_mock()}):
            with patch("builtins.print") as mock_print:
                generate_with_claude("prompt", CLAUDE_MODEL, "key")
        mock_print.assert_not_called()

    def test_warns_when_reply_is_truncated(self) -> None:
        for stop_reason in ("max_tokens", "model_context_window_exceeded"):
            mock_anthropic = _make_anthropic_mock("partial", stop_reason)
            with self.subTest(stop_reason=stop_reason):
                with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
                    with patch("builtins.print") as mock_print:
                        result = generate_with_claude("prompt", CLAUDE_MODEL, "key")
                self.assertEqual(result, "partial")
                self.assertIn("incomplete", mock_print.call_args[0][0])
                self.assertIs(mock_print.call_args[1]["file"], sys.stderr)

    def test_raises_runtime_error_when_reply_is_empty(self) -> None:
        mock_anthropic = _make_anthropic_mock()
        message = mock_anthropic.Anthropic.return_value.messages.create.return_value
        message.content = []
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            with self.assertRaises(RuntimeError) as ctx:
                generate_with_claude("prompt", CLAUDE_MODEL, "key")
        self.assertIn("empty", str(ctx.exception))

    def test_raises_runtime_error_when_model_refuses(self) -> None:
        mock_anthropic = _make_anthropic_mock("partial", "refusal")
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            with self.assertRaises(RuntimeError) as ctx:
                generate_with_claude("prompt", CLAUDE_MODEL, "key")
        self.assertIn("declined", str(ctx.exception))

    def test_wraps_api_error_without_leaking_key(self) -> None:
        error = _MockAPIError(
            "raw text",
            401,
            {"type": "error", "error": {"message": "invalid key my-secret"}},
        )
        mock_anthropic = _make_anthropic_mock()
        mock_client = mock_anthropic.Anthropic.return_value
        mock_client.messages.create.side_effect = error
        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            with self.assertRaises(RuntimeError) as ctx:
                generate_with_claude("prompt", CLAUDE_MODEL, "my-secret")
        self.assertEqual(
            str(ctx.exception),
            "Claude API request failed: HTTP 401: invalid key [API key]",
        )
        self.assertIs(ctx.exception.__cause__, error)


# ---------------------------------------------------------------------------
# generate_with_openai
# ---------------------------------------------------------------------------


class TestGenerateWithOpenAI(unittest.TestCase):
    def test_returns_response_text(self) -> None:
        mock_openai = _make_openai_mock("OpenAI changelog")
        with patch.dict(sys.modules, {"openai": mock_openai}):
            result = generate_with_openai("prompt", OPENAI_MODEL, "test-key")
        self.assertEqual(result, "OpenAI changelog")

    def test_initializes_client_with_api_key(self) -> None:
        mock_openai = _make_openai_mock()
        with patch.dict(sys.modules, {"openai": mock_openai}):
            generate_with_openai("prompt", OPENAI_MODEL, "my-openai-key")
        mock_openai.OpenAI.assert_called_once_with(api_key="my-openai-key")

    def test_passes_model_to_completions_create(self) -> None:
        mock_openai = _make_openai_mock()
        mock_client = mock_openai.OpenAI.return_value
        with patch.dict(sys.modules, {"openai": mock_openai}):
            generate_with_openai("prompt", "gpt-4o-mini", "key")
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        self.assertEqual(call_kwargs["model"], "gpt-4o-mini")

    def test_passes_prompt_as_user_message(self) -> None:
        mock_openai = _make_openai_mock()
        mock_client = mock_openai.OpenAI.return_value
        with patch.dict(sys.modules, {"openai": mock_openai}):
            generate_with_openai("my specific prompt", OPENAI_MODEL, "key")
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        self.assertEqual(call_kwargs["messages"][0]["content"], "my specific prompt")
        self.assertEqual(call_kwargs["messages"][0]["role"], "user")

    def test_raises_import_error_when_package_missing(self) -> None:
        with patch.dict(sys.modules, {"openai": None}):
            with self.assertRaises(ImportError) as ctx:
                generate_with_openai("prompt", "model", "key")
        self.assertIn("openai", str(ctx.exception))

    def test_passes_output_token_limit(self) -> None:
        mock_openai = _make_openai_mock()
        mock_client = mock_openai.OpenAI.return_value
        with patch.dict(sys.modules, {"openai": mock_openai}):
            with patch("eulachon.MAX_OUTPUT_TOKENS", 1234):
                generate_with_openai("prompt", OPENAI_MODEL, "key")
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        self.assertEqual(call_kwargs["max_completion_tokens"], 1234)
        self.assertNotIn("max_tokens", call_kwargs)

    def test_complete_reply_prints_no_warning(self) -> None:
        with patch.dict(sys.modules, {"openai": _make_openai_mock()}):
            with patch("builtins.print") as mock_print:
                generate_with_openai("prompt", OPENAI_MODEL, "key")
        mock_print.assert_not_called()

    def test_warns_when_reply_is_truncated(self) -> None:
        mock_openai = _make_openai_mock("partial", "length")
        with patch.dict(sys.modules, {"openai": mock_openai}):
            with patch("builtins.print") as mock_print:
                result = generate_with_openai("prompt", OPENAI_MODEL, "key")
        self.assertEqual(result, "partial")
        self.assertIn("incomplete", mock_print.call_args[0][0])
        self.assertIs(mock_print.call_args[1]["file"], sys.stderr)

    def test_raises_runtime_error_when_reply_is_empty(self) -> None:
        for content, finish_reason, expected in (
            (None, "stop", "empty"),
            ("\n", "stop", "empty"),
            ("", "length", "ran out of tokens"),
        ):
            mock_openai = _make_openai_mock(content, finish_reason)
            with self.subTest(content=content, finish_reason=finish_reason):
                with patch.dict(sys.modules, {"openai": mock_openai}):
                    with self.assertRaises(RuntimeError) as ctx:
                        generate_with_openai("prompt", OPENAI_MODEL, "key")
                self.assertIn(expected, str(ctx.exception))

    def test_raises_runtime_error_when_model_refuses(self) -> None:
        for mock_openai in (
            _make_openai_mock("partial", "content_filter"),
            _make_openai_mock(None, refusal="I can't help with that."),
        ):
            with self.subTest():
                with patch.dict(sys.modules, {"openai": mock_openai}):
                    with self.assertRaises(RuntimeError) as ctx:
                        generate_with_openai("prompt", OPENAI_MODEL, "key")
                self.assertIn("declined", str(ctx.exception))

    def test_wraps_api_errors_without_leaking_key(self) -> None:
        for error, expected in (
            (_MockAPIError("Connection error."), "Connection error."),
            (
                _MockAPIError("raw", 401, {"message": "bad key my-secret"}),
                "HTTP 401: bad key [API key]",
            ),
            (_MockAPIError("raw", 502, "<html>Bad Gateway</html>"), "HTTP 502"),
        ):
            mock_openai = _make_openai_mock()
            mock_client = mock_openai.OpenAI.return_value
            mock_client.chat.completions.create.side_effect = error
            with self.subTest(expected=expected):
                with patch.dict(sys.modules, {"openai": mock_openai}):
                    with self.assertRaises(RuntimeError) as ctx:
                        generate_with_openai("prompt", OPENAI_MODEL, "my-secret")
                self.assertEqual(
                    str(ctx.exception), f"OpenAI API request failed: {expected}"
                )
                self.assertIs(ctx.exception.__cause__, error)


# ---------------------------------------------------------------------------
# generate_changelog (integration of all the above)
# ---------------------------------------------------------------------------


class TestGenerateChangelog(unittest.TestCase):
    """Tests for generate_changelog — git and API helpers are mocked."""

    def _patch_helpers(
        self,
        commits: list | None = None,
        stat: str = "file.py | 1 +",
        diff: str = "some diff",
        diff_truncated: bool = False,
    ):
        """Context manager stack that patches all git helpers."""
        if commits is None:
            commits = [_make_mock_commit()]
        return [
            patch("eulachon.get_commits_between", return_value=commits),
            patch("eulachon.get_diff_stat", return_value=stat),
            patch("eulachon.get_diff", return_value=(diff, diff_truncated)),
        ]

    # --- provider routing ---

    @patch("eulachon.generate_with_claude", return_value="claude changelog")
    @patch("eulachon.git.Repo")
    def test_routes_to_claude_provider(
        self, mock_repo_cls: MagicMock, mock_gen: MagicMock
    ) -> None:
        mock_repo_cls.return_value = MagicMock()
        patches = self._patch_helpers()
        with patches[0], patches[1], patches[2]:
            result = generate_changelog(
                ".",
                "main",
                "feat",
                "anthropic",
                model="haiku",
                api_key="key",
                max_diff_lines=3000,
            )
        mock_gen.assert_called_once()
        self.assertEqual(result, "claude changelog")

    @patch("eulachon.generate_with_openai", return_value="openai changelog")
    @patch("eulachon.git.Repo")
    def test_routes_to_openai_provider(
        self, mock_repo_cls: MagicMock, mock_gen: MagicMock
    ) -> None:
        mock_repo_cls.return_value = MagicMock()
        patches = self._patch_helpers()
        with patches[0], patches[1], patches[2]:
            result = generate_changelog(
                ".",
                "main",
                "feat",
                "openai",
                model="gpt-mini",
                api_key="key",
                max_diff_lines=3000,
            )
        mock_gen.assert_called_once()
        self.assertEqual(result, "openai changelog")

    @patch("eulachon.generate_with_claude", return_value="ok")
    @patch("eulachon.git.Repo")
    def test_provider_matching_is_case_insensitive(
        self, mock_repo_cls: MagicMock, mock_gen: MagicMock
    ) -> None:
        mock_repo_cls.return_value = MagicMock()
        patches = self._patch_helpers()
        with patches[0], patches[1], patches[2]:
            generate_changelog(
                ".",
                "main",
                "feat",
                "anthropic",
                model="haiku",
                api_key="key",
                max_diff_lines=3000,
            )
        mock_gen.assert_called_once()

    # --- error conditions ---

    def test_raises_value_error_for_unknown_provider(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            generate_changelog(
                ".",
                "main",
                "feat",
                "gemini",
                model="fast",
                api_key="key",
                max_diff_lines=3000,
            )
        self.assertIn("gemini", str(ctx.exception))

    @patch("eulachon.git.Repo")
    def test_raises_value_error_for_invalid_repo(
        self, mock_repo_cls: MagicMock
    ) -> None:
        mock_repo_cls.side_effect = git.InvalidGitRepositoryError("not a repo")
        with self.assertRaises(ValueError) as ctx:
            generate_changelog(
                "/not/a/repo",
                "main",
                "feat",
                "anthropic",
                model="haiku",
                api_key="key",
                max_diff_lines=3000,
            )
        self.assertIn("/not/a/repo", str(ctx.exception))

    # --- model selection ---

    @patch("eulachon.generate_with_claude", return_value="ok")
    @patch("eulachon.git.Repo")
    def test_uses_custom_model_when_provided(
        self, mock_repo_cls: MagicMock, mock_gen: MagicMock
    ) -> None:
        mock_repo_cls.return_value = MagicMock()
        patches = self._patch_helpers()
        with patches[0], patches[1], patches[2]:
            generate_changelog(
                ".",
                "main",
                "feat",
                "anthropic",
                model="claude-3-haiku",
                api_key="key",
                max_diff_lines=3000,
            )
        _, used_model, _ = mock_gen.call_args[0]
        self.assertEqual(used_model, "claude-3-haiku")

    # --- API key resolution ---

    @patch("eulachon.generate_with_claude", return_value="ok")
    @patch("eulachon.git.Repo")
    def test_passes_max_diff_lines_to_get_diff(
        self, mock_repo_cls: MagicMock, mock_gen: MagicMock
    ) -> None:
        mock_repo = MagicMock()
        mock_repo_cls.return_value = mock_repo

        with (
            patch("eulachon.get_commits_between", return_value=[]),
            patch("eulachon.get_diff_stat", return_value=""),
            patch("eulachon.get_diff", return_value=("diff", False)) as mock_get_diff,
        ):
            generate_changelog(
                ".",
                "main",
                "feat",
                "anthropic",
                model="haiku",
                api_key="key",
                max_diff_lines=42,
            )

        mock_get_diff.assert_called_once_with(ANY, "main", "feat", max_lines=42)


if __name__ == "__main__":
    unittest.main()
