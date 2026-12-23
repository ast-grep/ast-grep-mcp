"""Unit tests for ast-grep MCP server"""

import json
import os
import subprocess
import sys
from unittest.mock import Mock, patch

import pytest

# Add the parent directory to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The search tools need a folder that exists, even when ast-grep is mocked
PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))


# Mock MCPServer to disable decoration
class MockMCPServer:
    """Mock MCPServer that returns functions unchanged"""

    def __init__(self, name):
        self.name = name
        self.tools = {}  # Store registered tools

    def tool(self, **kwargs):
        """Decorator that returns the function unchanged"""

        def decorator(func):
            # Store the function for later retrieval
            self.tools[func.__name__] = func
            return func  # Return original function without modification

        return decorator

    def run(self, **kwargs):
        """Mock run method"""
        pass


# Mock the Field function to return the default value
def mock_field(**kwargs):
    return kwargs.get("default")


# Patch the imports before loading main
with patch("mcp.server.MCPServer", MockMCPServer):
    with patch("pydantic.Field", mock_field):
        import main
        from main import (
            format_matches_as_text,
            parse_matches,
            run_ast_grep,
            run_command,
        )

        # Call register_mcp_tools to define the tool functions
        main.register_mcp_tools()

        # Extract the tool functions from the mocked mcp instance
        dump_syntax_tree = main.mcp.tools.get("dump_syntax_tree")
        find_code = main.mcp.tools.get("find_code")
        find_code_by_rule = main.mcp.tools.get("find_code_by_rule")
        match_code_rule = main.mcp.tools.get("test_match_code_rule")


class TestDumpSyntaxTree:
    """Test the dump_syntax_tree function"""

    @patch("main.run_ast_grep")
    def test_dump_syntax_tree_cst(self, mock_run):
        """Test dumping CST format"""
        mock_result = Mock()
        mock_result.stderr = "ROOT@0..10"
        mock_run.return_value = mock_result

        result = dump_syntax_tree("const x = 1", "javascript", "cst")

        assert result == "ROOT@0..10"
        mock_run.assert_called_once_with(
            "run",
            ["--pattern", "const x = 1", "--lang", "javascript", "--debug-query=cst"],
        )

    @patch("main.run_ast_grep")
    def test_dump_syntax_tree_pattern(self, mock_run):
        """Test dumping pattern format"""
        mock_result = Mock()
        mock_result.stderr = "pattern_node"
        mock_run.return_value = mock_result

        result = dump_syntax_tree("$VAR", "python", "pattern")

        assert result == "pattern_node"
        mock_run.assert_called_once_with("run", ["--pattern", "$VAR", "--lang", "python", "--debug-query=pattern"])


class TestTestMatchCodeRule:
    """Test the test_match_code_rule function"""

    @patch("main.run_ast_grep")
    def test_match_found(self, mock_run):
        """Test when matches are found"""
        mock_result = Mock()
        mock_result.stdout = '[{"text": "def foo(): pass"}]'
        mock_run.return_value = mock_result

        yaml_rule = """id: test
language: python
rule:
  pattern: 'def $NAME(): $$$'
"""
        code = "def foo(): pass"

        result = match_code_rule(code, yaml_rule)

        assert result == [{"text": "def foo(): pass"}]
        mock_run.assert_called_once_with("scan", ["--inline-rules", yaml_rule, "--json", "--stdin"], input_text=code)

    @patch("main.run_ast_grep")
    def test_no_match(self, mock_run):
        """Test when no matches are found"""
        mock_result = Mock()
        mock_result.stdout = "[]"
        mock_run.return_value = mock_result

        yaml_rule = """id: test
language: python
rule:
  pattern: 'class $NAME'
"""
        code = "def foo(): pass"

        with pytest.raises(ValueError, match="No matches found"):
            match_code_rule(code, yaml_rule)


class TestFindCode:
    """Test the find_code function"""

    @patch("main.run_ast_grep")
    def test_text_format_with_results(self, mock_run):
        """Test text format output with results"""
        mock_result = Mock()
        mock_matches = [
            {"text": "def foo():\n    pass", "file": "file.py", "range": {"start": {"line": 0}, "end": {"line": 1}}},
            {"text": "def bar():\n    return", "file": "file.py", "range": {"start": {"line": 4}, "end": {"line": 5}}},
        ]
        mock_result.stdout = "\n".join(json.dumps(m) for m in mock_matches)
        mock_run.return_value = mock_result

        result = find_code(
            project_folder=PROJECT_FOLDER,
            pattern="def $NAME():",
            language="python",
            output_format="text",
        )

        assert "Found 2 matches:" in result
        assert "def foo():" in result
        assert "def bar():" in result
        assert "file.py:1-2" in result
        assert "file.py:5-6" in result
        mock_run.assert_called_once_with("run", ["--pattern", "def $NAME():", "--lang", "python", "--json=stream", PROJECT_FOLDER])

    @patch("main.run_ast_grep")
    def test_text_format_no_results(self, mock_run):
        """Test text format output with no results"""
        mock_result = Mock()
        mock_result.stdout = ""
        mock_run.return_value = mock_result

        result = find_code(project_folder=PROJECT_FOLDER, pattern="nonexistent", output_format="text")

        assert result == "No matches found"
        mock_run.assert_called_once_with("run", ["--pattern", "nonexistent", "--json=stream", PROJECT_FOLDER])

    @patch("main.run_ast_grep")
    def test_text_format_with_max_results(self, mock_run):
        """Test text format with max_results limit"""
        mock_result = Mock()
        mock_matches = [
            {"text": "match1", "file": "f.py", "range": {"start": {"line": 0}, "end": {"line": 0}}},
            {"text": "match2", "file": "f.py", "range": {"start": {"line": 1}, "end": {"line": 1}}},
            {"text": "match3", "file": "f.py", "range": {"start": {"line": 2}, "end": {"line": 2}}},
            {"text": "match4", "file": "f.py", "range": {"start": {"line": 3}, "end": {"line": 3}}},
        ]
        mock_result.stdout = "\n".join(json.dumps(m) for m in mock_matches)
        mock_run.return_value = mock_result

        result = find_code(
            project_folder=PROJECT_FOLDER,
            pattern="pattern",
            max_results=2,
            output_format="text",
        )

        assert "Found 2 matches (showing first 2 of 4):" in result
        assert "match1" in result
        assert "match2" in result
        assert "match3" not in result

    @patch("main.run_ast_grep")
    def test_json_format(self, mock_run):
        """Test JSON format output"""
        mock_result = Mock()
        mock_matches = [
            {"text": "def foo():", "file": "test.py"},
            {"text": "def bar():", "file": "test.py"},
        ]
        mock_result.stdout = "\n".join(json.dumps(m) for m in mock_matches)
        mock_run.return_value = mock_result

        result = find_code(project_folder=PROJECT_FOLDER, pattern="def $NAME():", output_format="json")

        assert result == mock_matches
        mock_run.assert_called_once_with("run", ["--pattern", "def $NAME():", "--json=stream", PROJECT_FOLDER])

    @patch("main.run_ast_grep")
    def test_json_format_with_max_results(self, mock_run):
        """Test JSON format with max_results limit"""
        mock_result = Mock()
        mock_matches = [{"text": "match1"}, {"text": "match2"}, {"text": "match3"}]
        mock_result.stdout = "\n".join(json.dumps(m) for m in mock_matches)
        mock_run.return_value = mock_result

        result = find_code(
            project_folder=PROJECT_FOLDER,
            pattern="pattern",
            max_results=2,
            output_format="json",
        )

        assert len(result) == 2
        assert result[0]["text"] == "match1"
        assert result[1]["text"] == "match2"

    def test_invalid_output_format(self):
        """Test with invalid output format"""
        with pytest.raises(ValueError, match="Invalid output_format"):
            find_code(project_folder=PROJECT_FOLDER, pattern="pattern", output_format="invalid")


class TestFindCodeByRule:
    """Test the find_code_by_rule function"""

    @patch("main.run_ast_grep")
    def test_text_format_with_results(self, mock_run):
        """Test text format output with results"""
        mock_result = Mock()
        mock_matches = [
            {"text": "class Foo:\n    pass", "file": "file.py", "range": {"start": {"line": 0}, "end": {"line": 1}}},
            {"text": "class Bar:\n    pass", "file": "file.py", "range": {"start": {"line": 9}, "end": {"line": 10}}},
        ]
        mock_result.stdout = "\n".join(json.dumps(m) for m in mock_matches)
        mock_run.return_value = mock_result

        yaml_rule = """id: test
language: python
rule:
  pattern: 'class $NAME'
"""

        result = find_code_by_rule(project_folder=PROJECT_FOLDER, yaml=yaml_rule, output_format="text")

        assert "Found 2 matches:" in result
        assert "class Foo:" in result
        assert "class Bar:" in result
        assert "file.py:1-2" in result
        assert "file.py:10-11" in result
        mock_run.assert_called_once_with("scan", ["--inline-rules", yaml_rule, "--json=stream", PROJECT_FOLDER])

    @patch("main.run_ast_grep")
    def test_json_format(self, mock_run):
        """Test JSON format output"""
        mock_result = Mock()
        mock_matches = [{"text": "class Foo:", "file": "test.py"}]
        mock_result.stdout = "\n".join(json.dumps(m) for m in mock_matches)
        mock_run.return_value = mock_result

        yaml_rule = """id: test
language: python
rule:
  pattern: 'class $NAME'
"""

        result = find_code_by_rule(project_folder=PROJECT_FOLDER, yaml=yaml_rule, output_format="json")

        assert result == mock_matches
        mock_run.assert_called_once_with("scan", ["--inline-rules", yaml_rule, "--json=stream", PROJECT_FOLDER])


class TestMissingProjectFolder:
    """A folder that does not exist must not look like a search without matches"""

    @pytest.mark.parametrize("tool, query", [(find_code, "pattern"), (find_code_by_rule, "yaml")])
    @patch("main.run_ast_grep")
    def test_missing_folder(self, mock_run, tmp_path, tool, query):
        missing = str(tmp_path / "missing")

        with pytest.raises(main.ToolError, match="does not exist") as error:
            tool(project_folder=missing, output_format="text", **{query: "query"})

        assert missing in str(error.value)
        mock_run.assert_not_called()


class TestRunCommand:
    """Test the run_command function"""

    @patch("subprocess.run")
    def test_successful_command(self, mock_run):
        """Test successful command execution"""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "output"
        mock_run.return_value = mock_result

        result = run_command(["echo", "test"])

        assert result.stdout == "output"
        mock_run.assert_called_once_with(
            ["echo", "test"],
            capture_output=True,
            input=None,
            text=True,
            encoding="utf-8",
            check=True,
            shell=False,
        )

    def test_decodes_utf8_output_independent_of_locale(self):
        """ast-grep output is UTF-8 even when the process locale is not."""
        python_command = f'"{sys.executable}"' if sys.platform == "win32" else sys.executable
        script = "import sys; sys.stdout.buffer.write('match ┐'.encode('utf-8'))"

        with patch("locale.getencoding", return_value="cp936"):
            result = run_command([python_command, "-c", script])

        assert result.stdout == "match ┐"

    def test_scan_with_error_severity_rule_exit_code_1(self, tmp_path):
        """`ast-grep scan` exits 1 when a `severity: error` rule matches; the JSON matches are still valid output."""
        fake = tmp_path / "fake_ast_grep.py"
        fake.write_text("import sys\nprint('{\"ruleId\": \"x\", \"severity\": \"error\"}')\nsys.exit(1)\n")
        python_command = f'"{sys.executable}"' if sys.platform == "win32" else sys.executable
        # AST_GREP_PATH may be a command prefix; run_command appends the subcommand
        command = f'{python_command} "{fake}"' if sys.platform == "win32" else f"{python_command} {fake}"

        result = run_command([command, "scan", "--inline-rules", "rule", "--json=stream"])

        assert result.returncode == 1
        assert '"severity": "error"' in result.stdout

    @patch("subprocess.run")
    def test_command_failure(self, mock_run):
        """Test command execution failure"""
        mock_run.side_effect = subprocess.CalledProcessError(1, ["false"], stderr="error message")

        with pytest.raises(Exception, match="failed with exit code 1"):
            run_command(["false"])

    @patch("subprocess.run")
    def test_command_not_found(self, mock_run):
        """Test when command is not found"""
        mock_run.side_effect = FileNotFoundError()

        with pytest.raises(RuntimeError, match="not found"):
            run_command(["nonexistent"])

    @patch("subprocess.run")
    def test_command_prefix_is_expanded(self, mock_run):
        """Test wrapper commands are expanded into separate arguments."""
        mock_result = Mock(returncode=0, stdout="output")
        mock_run.return_value = mock_result

        run_command(["uv run ast-grep", "run", "--pattern", "test"])

        mock_run.assert_called_once_with(
            ["uv", "run", "ast-grep", "run", "--pattern", "test"],
            capture_output=True,
            input=None,
            text=True,
            encoding="utf-8",
            check=False,
            shell=False,
        )

    @patch("subprocess.run")
    def test_quoted_executable_path_is_preserved(self, mock_run):
        """Test executable paths containing spaces can be quoted."""
        mock_result = Mock(returncode=0, stdout="output")
        mock_run.return_value = mock_result

        run_command(['"/path with spaces/ast-grep"', "scan", "--json"])

        assert mock_run.call_args.args[0] == ["/path with spaces/ast-grep", "scan", "--json"]

    def test_invalid_command_prefix(self):
        """Test malformed quoting produces a configuration error."""
        with pytest.raises(RuntimeError, match="Invalid command in AST_GREP_PATH"):
            run_command(['"unterminated', "scan"])


class TestFormatMatchesAsText:
    """Test the format_matches_as_text helper function"""

    def test_empty_matches(self):
        """Test with empty matches list"""
        result = format_matches_as_text([])
        assert result == ""

    def test_single_line_match(self):
        """Test formatting a single-line match"""
        matches = [{"text": "const x = 1", "file": "test.js", "range": {"start": {"line": 4}, "end": {"line": 4}}}]
        result = format_matches_as_text(matches)
        assert result == "test.js:5\nconst x = 1"

    def test_multi_line_match(self):
        """Test formatting a multi-line match"""
        matches = [{"text": "def foo():\n    return 42", "file": "test.py", "range": {"start": {"line": 9}, "end": {"line": 10}}}]
        result = format_matches_as_text(matches)
        assert result == "test.py:10-11\ndef foo():\n    return 42"

    def test_multiple_matches(self):
        """Test formatting multiple matches"""
        matches = [
            {"text": "match1", "file": "file1.py", "range": {"start": {"line": 0}, "end": {"line": 0}}},
            {"text": "match2\nline2", "file": "file2.py", "range": {"start": {"line": 5}, "end": {"line": 6}}},
        ]
        result = format_matches_as_text(matches)
        expected = "file1.py:1\nmatch1\n\nfile2.py:6-7\nmatch2\nline2"
        assert result == expected


class TestParseMatches:
    """Test the parse_matches helper function"""

    def test_empty_input(self):
        """Test with empty string"""
        matches, total = parse_matches("")
        assert matches == []
        assert total == 0

    def test_normal_parsing(self):
        """Test parsing JSONL output"""
        lines = [
            json.dumps({"text": "match1", "file": "a.py"}),
            json.dumps({"text": "match2", "file": "b.py"}),
        ]
        matches, total = parse_matches("\n".join(lines))
        assert len(matches) == 2
        assert total == 2
        assert matches[0]["text"] == "match1"
        assert matches[1]["text"] == "match2"

    def test_early_exit_with_max_results(self):
        """Test that max_results limits parsed matches but counts all lines"""
        lines = [
            json.dumps({"text": f"match{i}"}) for i in range(5)
        ]
        matches, total = parse_matches("\n".join(lines), max_results=2)
        assert len(matches) == 2
        assert total == 5
        assert matches[0]["text"] == "match0"
        assert matches[1]["text"] == "match1"

    def test_blank_lines_ignored(self):
        """Test that blank lines are skipped"""
        lines = [
            json.dumps({"text": "match1"}),
            "",
            "  ",
            json.dumps({"text": "match2"}),
        ]
        matches, total = parse_matches("\n".join(lines))
        assert len(matches) == 2
        assert total == 2

    def test_non_json_lines_skipped(self):
        """Test that non-JSON lines (e.g. warnings) are skipped without crashing"""
        lines = [
            "WARNING: some ast-grep warning",
            json.dumps({"text": "match1"}),
            "another warning line",
            json.dumps({"text": "match2"}),
        ]
        matches, total = parse_matches("\n".join(lines))
        assert len(matches) == 2
        assert total == 2
        assert matches[0]["text"] == "match1"

    def test_non_json_lines_not_counted_with_max_results(self):
        """Test that warning lines after max_results don't inflate total count"""
        lines = [
            json.dumps({"text": "match1"}),
            json.dumps({"text": "match2"}),
            "WARNING: something",
            json.dumps({"text": "match3"}),
        ]
        matches, total = parse_matches("\n".join(lines), max_results=1)
        assert len(matches) == 1
        assert total == 3  # only JSON lines counted


class TestRunAstGrep:
    """Test the run_ast_grep function"""

    @patch("main.run_command")
    @patch("main.CONFIG_PATH", None)
    @patch("main.AST_GREP_COMMAND", None)
    def test_without_config(self, mock_run):
        """Test running ast-grep without config"""
        mock_result = Mock()
        mock_run.return_value = mock_result

        result = run_ast_grep("run", ["--pattern", "test"])

        assert result == mock_result
        mock_run.assert_called_once_with(["ast-grep", "run", "--pattern", "test"], None)

    @patch("main.run_command")
    @patch("main.CONFIG_PATH", "/path/to/config.yaml")
    @patch("main.AST_GREP_COMMAND", None)
    def test_with_config(self, mock_run):
        """Test running ast-grep with config"""
        mock_result = Mock()
        mock_run.return_value = mock_result

        result = run_ast_grep("scan", ["--inline-rules", "rule"])

        assert result == mock_result
        mock_run.assert_called_once_with(
            [
                "ast-grep",
                "scan",
                "--config",
                "/path/to/config.yaml",
                "--inline-rules",
                "rule",
            ],
            None,
        )

    @patch("main.run_command")
    @patch("main.CONFIG_PATH", None)
    @patch("main.AST_GREP_COMMAND", "uv run ast-grep")
    def test_with_custom_command(self, mock_run):
        """Test running ast-grep through a configured wrapper command."""
        mock_result = Mock()
        mock_run.return_value = mock_result

        result = run_ast_grep("run", ["--pattern", "test"])

        assert result == mock_result
        mock_run.assert_called_once_with(["uv run ast-grep", "run", "--pattern", "test"], None)

    @patch("main.run_command")
    @patch("main.CONFIG_PATH", "/path/to/config.yaml")
    @patch("main.AST_GREP_COMMAND", "/custom/path/to/ast-grep")
    def test_with_config_and_custom_command(self, mock_run):
        """Test custom command and ast-grep configuration together."""
        mock_result = Mock()
        mock_run.return_value = mock_result

        result = run_ast_grep("scan", ["--inline-rules", "rule"])

        assert result == mock_result
        mock_run.assert_called_once_with(
            [
                "/custom/path/to/ast-grep",
                "scan",
                "--config",
                "/path/to/config.yaml",
                "--inline-rules",
                "rule",
            ],
            None,
        )


class TestParseArgsAndGetConfig:
    """Test command-line and environment configuration."""

    @patch.object(sys, "argv", ["ast-grep-server"])
    @patch.dict(os.environ, {"AST_GREP_PATH": "uv run ast-grep"})
    @patch("main.AST_GREP_COMMAND", None)
    def test_ast_grep_path_from_environment(self):
        main.parse_args_and_get_config()

        assert main.AST_GREP_COMMAND == "uv run ast-grep"


class TestRunMCPServer:
    """Test MCP server transport configuration."""

    @patch("main.mcp")
    @patch("main.register_mcp_tools")
    @patch("main.parse_args_and_get_config")
    @patch("main.TRANSPORT_TYPE", "stdio")
    def test_stdio_transport(self, mock_parse_args, mock_register_tools, mock_mcp):
        main.run_mcp_server()

        mock_parse_args.assert_called_once_with()
        mock_register_tools.assert_called_once_with()
        mock_mcp.run.assert_called_once_with(transport="stdio")

    @patch("main.mcp")
    @patch("main.register_mcp_tools")
    @patch("main.parse_args_and_get_config")
    @patch("main.SERVER_PORT", 4321)
    @patch("main.TRANSPORT_TYPE", "sse")
    def test_sse_transport(self, mock_parse_args, mock_register_tools, mock_mcp):
        main.run_mcp_server()

        mock_parse_args.assert_called_once_with()
        mock_register_tools.assert_called_once_with()
        mock_mcp.run.assert_called_once_with(transport="sse", port=4321)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
