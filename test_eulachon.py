#!/usr/bin/env python3
"""Tests for eulachon.py"""

from __future__ import annotations

import os
import sys
import tempfile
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

        mock_repo.git.diff.assert_called_once_with("main...feature", stat=True)
        self.assertEqual(result, expected)

    def test_passes_refs_through(self) -> None:
        mock_repo = MagicMock()
        mock_repo.git.diff.return_value = ""

        get_diff_stat(mock_repo, "v1.0.0", "HEAD")

        mock_repo.git.diff.assert_called_once_with("v1.0.0...HEAD", stat=True)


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

        mock_repo.git.diff.assert_called_once_with("v1.0...v2.0")

    def test_handles_empty_diff(self) -> None:
        mock_repo = MagicMock()
        mock_repo.git.diff.return_value = ""

        result, truncated = get_diff(mock_repo, "main", "feature")

        self.assertEqual(result, "")
        self.assertFalse(truncated)

    def test_splits_lines_on_newlines_only(self) -> None:
        mock_repo = MagicMock()
        mock_repo.git.diff.return_value = "a\r\nb\x0cc\u2028d\ne"

        result, truncated = get_diff(mock_repo, "main", "feature", max_lines=2)

        self.assertEqual(result, "a\r\nb\x0cc\u2028d")
        self.assertTrue(truncated)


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

    def test_empty_commit_message_gets_placeholder(self) -> None:
        for message in ("", "\n \n"):
            with self.subTest(message=message):
                commits = [_make_mock_commit("abcdef1234567890", message)]
                prompt = build_prompt(commits, "", "", False, "main", "feature")
                self.assertIn("  abcdef12  (no message)\n", prompt)

    def test_decodes_bytes_commit_message(self) -> None:
        commit = _make_mock_commit()
        commit.message = b"Add caf\xe9\n\nBody"
        prompt = build_prompt([commit], "", "", False, "main", "feature")
        self.assertIn("  abcdef12  Add caf\ufffd\n", prompt)

    def test_replaces_surrogates_everywhere(self) -> None:
        commits = [_make_mock_commit(message="subject\udce9")]
        prompt = build_prompt(
            commits,
            "stat\udce9",
            "diff\udce9 \u00e9 \U0001f41f",
            False,
            "b\udce9",
            "h\udce9",
        )
        prompt.encode("utf-8")
        for text in ("subject", "stat", "diff", "b", "h"):
            self.assertIn(f"{text}\ufffd", prompt)
        self.assertIn("\u00e9 \U0001f41f", prompt)

    def test_template_is_not_indented(self) -> None:
        stat = " a.py | 1 +\n b.py | 1 +\n 2 files changed"
        for diff in ("+no indent", "        +deep\n    +less", ""):
            with self.subTest(diff=diff):
                prompt = build_prompt([], stat, diff, True, "main", "feature")
                rest = prompt.replace(f"```diff\n{diff}\n```", "")
                indented = [line for line in rest.split("\n") if line.startswith(" ")]
                self.assertEqual(indented, ["  (no commits found)"])

    def test_diff_is_not_modified(self) -> None:
        diff = "+    {x} {{y}} {base} %s %(z)s \\n\n \n\t+tab  \n-        old"
        prompt = build_prompt([], "", diff, False, "main", "feature")
        self.assertIn(f"\n```diff\n{diff}\n```\n", prompt)

    def test_fence_is_longer_than_backticks_in_diff(self) -> None:
        diff = " ```\n+````python\n ```"
        prompt = build_prompt([], "", diff, False, "main", "feature")
        self.assertIn(f"\n`````diff\n{diff}\n`````\n", prompt)


# ---------------------------------------------------------------------------
# git helpers on a real repository
# ---------------------------------------------------------------------------


class TestWithRealRepository(unittest.TestCase):
    """Tests that run git on a temporary repository. Only the LLM call is mocked."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.repo = git.Repo.init(temp_dir.name, initial_branch="main")
        self.addCleanup(self.repo.close)
        # Do not depend on the git configuration of whoever runs the tests.
        with self.repo.config_writer() as config:
            config.set_value("user", "name", "Test")
            config.set_value("user", "email", "test@example.com")
            config.set_value("tag", "gpgSign", "false")

        self._commit("shared.txt", b"shared\n", "Initial commit")
        self.repo.git.checkout("-b", "feature")
        self._commit("feature.txt", b"feature\n", "Add feature")
        self.repo.git.checkout("main")
        self._commit("main_only.txt", b"main\n", "Advance main")
        self.repo.git.checkout("feature")

    def _commit(self, name: str, content: bytes, message: str) -> None:
        """Write a file and commit it to the current branch."""
        with open(os.path.join(self.repo.working_dir, name), "wb") as f:
            f.write(content)
        self.repo.index.add([name])
        self.repo.index.commit(message)

    def _generate(self, base: str, head: str) -> str:
        """Run generate_changelog and return the prompt that the LLM would get."""
        with patch("eulachon.generate_with_claude", return_value="ok") as mock_gen:
            generate_changelog(
                str(self.repo.working_dir),
                base,
                head,
                "anthropic",
                model="haiku",
                api_key="key",
                max_diff_lines=3000,
            )
        return mock_gen.call_args[0][0]

    def test_ignores_changes_made_only_on_base(self) -> None:
        stat = get_diff_stat(self.repo, "main", "feature")
        diff, _ = get_diff(self.repo, "main", "feature")
        for text in (stat, diff):
            self.assertIn("feature.txt", text)
            self.assertNotIn("main_only.txt", text)

    def test_prompt_is_encodable_with_non_utf8_diff_and_empty_message(self) -> None:
        self._commit("latin1.txt", b"caf\xe9\n", "")
        prompt = self._generate("main", "feature")
        self.assertIn("+caf\ufffd", prompt.encode("utf-8").decode("utf-8"))
        self.assertIn("(no message)", prompt)

    def test_accepts_tags_and_hashes(self) -> None:
        self.repo.create_tag("v1.0.0", ref="main", message="Annotated")
        prompt = self._generate("v1.0.0", self.repo.head.commit.hexsha)
        self.assertIn("Add feature", prompt)

    def test_raises_value_error_for_bad_ref(self) -> None:
        for base, head, bad in (
            ("nope", "feature", "nope"),
            ("main", "nope", "nope"),
            ("", "feature", ""),
            ("--all", "feature", "--all"),
        ):
            with self.subTest(base=base, head=head):
                with self.assertRaises(ValueError) as ctx:
                    self._generate(base, head)
                self.assertIn(f"'{bad}' is not a known", str(ctx.exception))

    def test_raises_value_error_for_other_git_errors(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self._generate("^main", "feature")
        self.assertIn("Cannot compare '^main' and 'feature'", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, git.GitError)

    def test_raises_value_error_for_unrelated_histories(self) -> None:
        self.repo.git.checkout("--orphan", "unrelated")
        self._commit("other.txt", b"other\n", "Unrelated")
        # An orphan branch's first commit must have no parents.
        self.assertEqual(self.repo.head.commit.parents, ())
        with self.assertRaises(ValueError) as ctx:
            self._generate("main", "unrelated")
        self.assertIn("no common ancestor", str(ctx.exception))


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

    def test_raises_value_error_for_missing_repo_path(self) -> None:
        missing = os.path.join(os.path.dirname(os.path.abspath(__file__)), "missing")
        with self.assertRaises(ValueError) as ctx:
            generate_changelog(
                missing,
                "main",
                "feat",
                "anthropic",
                model="haiku",
                api_key="key",
                max_diff_lines=3000,
            )
        self.assertEqual(
            str(ctx.exception), f"Repository path '{missing}' does not exist."
        )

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
