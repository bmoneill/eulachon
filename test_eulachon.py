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
    DEFAULT_CONFIG,
    get_config_path,
    load_config,
    main,
    write_default_config,
)

import importlib.metadata
import io
import tempfile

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


def _make_anthropic_mock(response_text: str = "changelog") -> MagicMock:
    """Return a mock `anthropic` module whose client produces response_text."""
    mock_content = MagicMock()
    mock_content.text = response_text
    mock_message = MagicMock()
    mock_message.content = [mock_content]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    mock_module = MagicMock()
    mock_module.Anthropic.return_value = mock_client
    return mock_module


def _make_openai_mock(response_text: str = "changelog") -> MagicMock:
    """Return a mock `openai` module whose client produces response_text."""
    mock_choice = MagicMock()
    mock_choice.message.content = response_text
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    mock_module = MagicMock()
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

    def test_returns_empty_string_when_content_is_none(self) -> None:
        mock_openai = _make_openai_mock()
        mock_openai.OpenAI.return_value.chat.completions.create.return_value.choices[
            0
        ].message.content = None
        with patch.dict(sys.modules, {"openai": mock_openai}):
            result = generate_with_openai("prompt", "model", "key")
        self.assertEqual(result, "")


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


# ---------------------------------------------------------------------------
# Command line and configuration
# ---------------------------------------------------------------------------


class MainTestCase(unittest.TestCase):
    """Runs main() with a temporary HOME, a clean environment and no real API."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.home = temp_dir.name
        self.config_file = os.path.join(self.home, ".config", "eulachon", "config.toml")

        patches = [
            patch.dict(os.environ, {"HOME": self.home}, clear=True),
            patch("eulachon.git.Repo"),
            patch("eulachon.get_commits_between", return_value=[]),
            patch("eulachon.get_diff_stat", return_value=""),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

        self.mock_get_diff = self._start_patch("get_diff", ("diff", False))
        self.mock_claude = self._start_patch("generate_with_claude", "from claude")
        self.mock_openai = self._start_patch("generate_with_openai", "from openai")

    def _start_patch(self, name: str, return_value: object) -> MagicMock:
        """Patch a function of eulachon until the end of the test."""
        patcher = patch(f"eulachon.{name}", return_value=return_value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def write_config(self, text: str) -> None:
        """Create the config file with the given text."""
        os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
        with open(self.config_file, "w", encoding="utf-8") as f:
            f.write(text)

    def run_main(self, *args: str, refs: bool = True) -> tuple[int, str, str]:
        """Run main() and return (exit status, stdout, stderr)."""
        argv = ["eulachon", *(["--base", "main", "--head", "feat"] if refs else [])]
        status = 0
        with (
            patch("sys.argv", [*argv, *args]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            try:
                main()
            except SystemExit as exc:
                status = exc.code or 0
        return status, stdout.getvalue(), stderr.getvalue()

    def assert_claude_called(self, model: str, api_key: str) -> None:
        """Assert that only Claude was called, with this model and key."""
        self.mock_claude.assert_called_once_with(ANY, model, api_key)
        self.mock_openai.assert_not_called()

    def assert_openai_called(self, model: str, api_key: str) -> None:
        """Assert that only OpenAI was called, with this model and key."""
        self.mock_openai.assert_called_once_with(ANY, model, api_key)
        self.mock_claude.assert_not_called()

    def assert_fails(self, *args: str) -> str:
        """Assert that main() reports an error without output or API call."""
        status, stdout, stderr = self.run_main(*args)
        self.assertEqual(status, 1)
        self.assertEqual(stdout, "")
        self.assertIn("Error: ", stderr)
        self.mock_claude.assert_not_called()
        self.mock_openai.assert_not_called()
        return stderr


class TestMainProviderSelection(MainTestCase):
    # --- automatic selection ---

    def test_anthropic_only(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = "ant-key"
        self.run_main()
        self.assert_claude_called(CLAUDE_MODEL, "ant-key")

    def test_openai_only(self) -> None:
        os.environ["OPENAI_API_KEY"] = "oai-key"
        self.run_main()
        self.assert_openai_called(OPENAI_MODEL, "oai-key")

    def test_anthropic_is_preferred_when_both_have_keys(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = "ant-key"
        os.environ["OPENAI_API_KEY"] = "oai-key"
        self.run_main()
        self.assert_claude_called(CLAUDE_MODEL, "ant-key")

    def test_disabled_provider_is_skipped(self) -> None:
        self.write_config(
            'anthropic_api_key = "none"\n'
            'anthropic_api_key_env = "None"\n'
            'openai_api_key = "oai-key"\n'
        )
        os.environ["ANTHROPIC_API_KEY"] = "ant-key"
        self.run_main()
        self.assert_openai_called(OPENAI_MODEL, "oai-key")

    def test_all_providers_disabled(self) -> None:
        self.write_config(
            'anthropic_api_key = "none"\nanthropic_api_key_env = "none"\n'
            'openai_api_key = "none"\nopenai_api_key_env = "none"\n'
        )
        self.assertIn("disabled", self.assert_fails("--api-key", "cli-key"))

    # --- explicit selection ---

    def test_each_provider_gets_only_its_own_key_and_model(self) -> None:
        self.write_config(
            'anthropic_model = "ant-model"\nanthropic_api_key = "ant-key"\n'
            'openai_model = "oai-model"\nopenai_api_key = "oai-key"\n'
        )
        self.run_main("--provider", "openai")
        self.assert_openai_called("oai-model", "oai-key")

        self.mock_openai.reset_mock()
        self.run_main("--provider", "anthropic")
        self.assert_claude_called("ant-model", "ant-key")

    def test_key_of_other_provider_is_never_used(self) -> None:
        for provider, other in (("openai", "anthropic"), ("anthropic", "openai")):
            for source in ("environment", "config"):
                with self.subTest(provider=provider, source=source):
                    self.write_config("")
                    env = {}
                    if source == "config":
                        self.write_config(f'{other}_api_key = "other-key"\n')
                    else:
                        env = {f"{other.upper()}_API_KEY": "other-key"}
                    with patch.dict(os.environ, env):
                        stderr = self.assert_fails("--provider", provider)
                    self.assertIn(f"{provider.upper()}_API_KEY", stderr)
                    self.assertNotIn("other-key", stderr)

    def test_rejects_unknown_provider(self) -> None:
        status, _, stderr = self.run_main("--provider", "claude")
        self.assertEqual(status, 2)
        self.assertIn("invalid choice", stderr)


class TestMainPrecedence(MainTestCase):
    # --- API key resolution ---

    def test_cli_key_overrides_environment_and_config(self) -> None:
        self.write_config('openai_api_key = "config-key"\n')
        os.environ["OPENAI_API_KEY"] = "env-key"
        self.run_main("--provider", "openai", "--api-key", "cli-key")
        self.assert_openai_called(OPENAI_MODEL, "cli-key")

    def test_environment_overrides_config(self) -> None:
        self.write_config('anthropic_api_key = "config-key"\n')
        os.environ["ANTHROPIC_API_KEY"] = "env-key"
        self.run_main()
        self.assert_claude_called(CLAUDE_MODEL, "env-key")

    def test_empty_strings_count_as_unset(self) -> None:
        self.write_config(
            'anthropic_model = ""\n'
            'anthropic_api_key = "config-key"\n'
            'anthropic_api_key_env = ""\n'
        )
        os.environ["ANTHROPIC_API_KEY"] = ""
        self.run_main("--api-key", "", "--model", "")
        self.assert_claude_called(CLAUDE_MODEL, "config-key")

    def test_custom_environment_variable(self) -> None:
        self.write_config('anthropic_api_key_env = "MY_KEY"\n')
        os.environ["ANTHROPIC_API_KEY"] = "default-key"
        os.environ["MY_KEY"] = "my-key"
        self.run_main()
        self.assert_claude_called(CLAUDE_MODEL, "my-key")

    def test_none_disables_only_that_source(self) -> None:
        self.write_config(
            'anthropic_api_key = "config-key"\nanthropic_api_key_env = "NONE"\n'
        )
        os.environ["ANTHROPIC_API_KEY"] = "env-key"
        self.run_main()
        self.assert_claude_called(CLAUDE_MODEL, "config-key")

    def test_cli_key_without_provider_uses_first_enabled_provider(self) -> None:
        self.run_main("--api-key", "cli-key")
        self.assert_claude_called(CLAUDE_MODEL, "cli-key")

        self.mock_claude.reset_mock()
        self.write_config(
            'anthropic_api_key = "none"\nanthropic_api_key_env = "none"\n'
        )
        self.run_main("--api-key", "cli-key")
        self.assert_openai_called(OPENAI_MODEL, "cli-key")

    def test_no_key_explains_how_to_supply_one(self) -> None:
        self.write_config("")
        stderr = self.assert_fails()
        for hint in (
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            self.config_file,
            "--api-key",
        ):
            self.assertIn(hint, stderr)

    def test_key_set_as_variable_name_by_mistake_is_not_printed(self) -> None:
        self.write_config('anthropic_api_key_env = "sk-ant-secret"\n')
        self.assertNotIn("sk-ant-secret", self.assert_fails())

    # --- other settings ---

    def test_cli_model_overrides_config(self) -> None:
        self.write_config('openai_model = "config-model"\nopenai_api_key = "key"\n')
        self.run_main("--model", "cli-model")
        self.assert_openai_called("cli-model", "key")

    def test_max_diff_lines(self) -> None:
        for config, args, expected in (
            ("", [], MAX_DIFF_LINES),
            ("max_diff_lines = 7\n", [], 7),
            ("max_diff_lines = 7\n", ["--max-diff-lines", "0"], 0),
        ):
            with self.subTest(config=config, args=args):
                self.write_config(config)
                self.run_main("--api-key", "key", *args)
                self.assertEqual(
                    self.mock_get_diff.call_args[1]["max_lines"], expected
                )


class TestMainConfigFile(MainTestCase):
    # --- location ---

    def test_config_path(self) -> None:
        self.assertEqual(get_config_path(), self.config_file)
        os.environ["XDG_CONFIG_HOME"] = "relative/path"
        self.assertEqual(get_config_path(), self.config_file)
        os.environ["XDG_CONFIG_HOME"] = os.path.join(self.home, "xdg")
        self.assertEqual(
            get_config_path(),
            os.path.join(self.home, "xdg", "eulachon", "config.toml"),
        )

    # --- first run ---

    def test_first_run_writes_config_and_continues(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = "ant-key"
        status, stdout, stderr = self.run_main()
        self.assertEqual((status, stdout), (0, "from claude\n"))
        self.assertIn(f"Default config written to {self.config_file}", stderr)
        self.assertEqual(load_config(self.config_file), DEFAULT_CONFIG)

        self.assertEqual(self.run_main(), (0, "from claude\n", ""))

    def test_first_run_without_key_writes_config_and_fails(self) -> None:
        stderr = self.assert_fails()
        self.assertIn("No API key found", stderr)
        self.assertTrue(os.path.exists(self.config_file))

    def test_config_is_created_private(self) -> None:
        old_umask = os.umask(0)
        self.addCleanup(os.umask, old_umask)
        with patch("eulachon.os.open", wraps=os.open) as mock_open:
            self.run_main()
        self.assertEqual(mock_open.call_args[0][2], 0o600)
        self.assertEqual(os.stat(self.config_file).st_mode & 0o777, 0o600)

    def test_existing_config_is_never_overwritten(self) -> None:
        self.write_config("max_diff_lines = 7\n")
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            write_default_config(self.config_file)
        self.assertIn("Warning", stderr.getvalue())
        with open(self.config_file, encoding="utf-8") as f:
            self.assertEqual(f.read(), "max_diff_lines = 7\n")

    def test_unwritable_config_dir_is_only_a_warning(self) -> None:
        with open(os.path.join(self.home, ".config"), "w", encoding="utf-8"):
            pass  # a file where the directory should be
        os.environ["OPENAI_API_KEY"] = "oai-key"
        status, stdout, stderr = self.run_main()
        self.assertEqual((status, stdout), (0, "from openai\n"))
        self.assertIn("Warning: Could not write default config", stderr)

    # --- existing files ---

    def test_config_generated_by_earlier_versions(self) -> None:
        old_config = (
            'anthropic_api_key = "PUT_ANTHROPIC_API_KEY_HERE"\n'
            'anthropic_api_key_env = "PUT_ANTHROPIC_API_KEY_ENV_VAR_HERE"\n'
            'openai_api_key = "PUT_OPENAI_API_KEY_HERE"\n'
            'openai_api_key_env = "PUT_OPENAI_API_KEY_ENV_VAR_HERE"\n'
        )
        self.write_config(old_config)
        self.assertEqual(load_config(self.config_file), DEFAULT_CONFIG)

        self.write_config(old_config.replace("PUT_OPENAI_API_KEY_HERE", "oai-key"))
        self.run_main()
        self.assert_openai_called(OPENAI_MODEL, "oai-key")

    def test_invalid_config(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = "ant-key"
        for text, message in (
            ("anthropic_api_key=ANTHROPIC_API_KEY\n", "line 1"),
            ('a = [ "m"\nb = "k"=\n', self.config_file),  # IndexError in toml
            ('max_diff_lines = "3000"\n', "'max_diff_lines' must be an integer"),
            ("max_diff_lines = true\n", "'max_diff_lines' must be an integer"),
            ("openai_api_key = 5\n", "'openai_api_key' must be a string"),
        ):
            with self.subTest(text=text):
                self.write_config(text)
                stderr = self.assert_fails()
                self.assertIn(f"Invalid config file {self.config_file}", stderr)
                self.assertIn(message, stderr)

    def test_config_with_byte_order_mark(self) -> None:
        self.write_config('\ufeffopenai_api_key = "oai-key"\n')
        self.run_main()
        self.assert_openai_called(OPENAI_MODEL, "oai-key")

    def test_unreadable_config(self) -> None:
        os.makedirs(self.config_file)  # a directory cannot be read as a file
        self.assertIn("Could not read the config file", self.assert_fails())


class TestMainOutput(MainTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write_config('anthropic_api_key = "ant-key"\n')

    def test_writes_only_changelog_to_stdout(self) -> None:
        self.assertEqual(self.run_main(), (0, "from claude\n", ""))

    def test_output_file(self) -> None:
        path = os.path.join(self.home, "CHANGELOG.md")
        status, stdout, stderr = self.run_main("--output", path)
        self.assertEqual((status, stdout), (0, ""))
        self.assertIn(path, stderr)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "from claude")

    def test_changelog_is_not_lost_when_output_fails(self) -> None:
        path = os.path.join(self.home, "missing", "CHANGELOG.md")
        status, stdout, stderr = self.run_main("--output", path)
        self.assertEqual((status, stdout), (1, "from claude\n"))
        self.assertIn("Error: ", stderr)
        self.assertIn(path, stderr)

    def test_generation_errors_are_reported_without_traceback(self) -> None:
        for error in (ValueError, EnvironmentError, ImportError, RuntimeError):
            with self.subTest(error=error):
                self.mock_claude.side_effect = error("it broke")
                self.assertEqual(self.run_main(), (1, "", "Error: it broke\n"))


class TestMainHelpAndVersion(MainTestCase):
    def test_help_has_no_side_effects(self) -> None:
        status, stdout, stderr = self.run_main("--help", refs=False)
        self.assertEqual((status, stderr), (0, ""))
        self.assertIn("usage: eulachon", stdout)
        self.assertNotIn("--provider claude", stdout)
        self.assertEqual(os.listdir(self.home), [])

    def test_version_of_installed_package(self) -> None:
        with patch("eulachon.importlib.metadata.version", return_value="1.2.3"):
            result = self.run_main("--version", refs=False)
        self.assertEqual(result, (0, "eulachon 1.2.3\n", ""))
        self.assertEqual(os.listdir(self.home), [])

    def test_version_when_not_installed(self) -> None:
        error = importlib.metadata.PackageNotFoundError("eulachon")
        with patch("eulachon.importlib.metadata.version", side_effect=error):
            result = self.run_main("--version", refs=False)
        self.assertEqual(result, (0, "eulachon unknown (not installed)\n", ""))


if __name__ == "__main__":
    unittest.main()
