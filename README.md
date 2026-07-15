<div align="center">
    <h1>eulachon: A universal git changelog generator (WIP)</b></h1>
    <a href="https://github.com/bmoneill/eulachon/actions/workflows/bandit.yml">
        <img alt="Bandit Status" src="https://github.com/bmoneill/eulachon/actions/workflows/bandit.yml/badge.svg?branch=main" />
    </a>
    <a href="https://github.com/bmoneill/eulachon/actions/workflows/pylint.yml">
    <img alt="Pylint status" src="https://github.com/bmoneill/eulachon/actions/workflows/pylint.yml/badge.svg?branch=main" />
    </a>
    <a href="https://github.com/bmoneill/eulachon/actions/workflows/pytest.yml">
    <img alt="Pytest Status" src="https://github.com/bmoneill/eulachon/actions/workflows/pytest.yml/badge.svg?branch=main" />
    </a>
</div>

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Usage](#usage)
- [Bugs](#bugs)
- [License](#license)

## Overview

Eulachon is a program that generates a developer-friendly changelog from a git
repository, utilizing raw diffs and commit messages. It is designed to be
simple, fast, and easy to use, with a focus on providing a clear and concise
summary of changes made to the codebase. The changelog is generated in Markdown,
making it easy to read and share with others. Why "eulachon"? Because it sounds
like "u-log-gen".

## Features

- Generates a changelog between two branches
- Supports both OpenAI and Anthropic LLMs (utilizing wallet-friendly models by default)
- Supports Markdown output
- TOML configuration file

## Usage

### Installation

```bash
# Install with your preferred provider
pip install "eulachon[claude]"   # Anthropic Claude
pip install "eulachon[openai]"   # OpenAI
pip install "eulachon[all]"      # both
```

After first running eulachon, a configuration file will be generated at
`~/.config/eulachon/config.toml`. You must edit this file to set your default
provider, model, and API key before running eulachon again. If you wish to only
use one provider, you can set the other provider's API key and API key
environment variable values to "none" to disable it. If both an environment
variable and an API key in the config file are set, the environment variable
will take precedence.

### Config File Example

````toml
# Maximum line count for a diff to be sent to the LLM. If the diff exceeds this
# number of lines, it will be truncated.
max_diff_lines = 3000

### Anthropic configuration ###

# Default model
anthropic_model = "claude-sonnet-4-6"

# API key environment variable name
# overrides anthropic_api_key if set
anthropic_api_key_env=ANTHROPIC_API_KEY_ENV_VAR
anthropic_api_key=ANTHROPIC_API_KEY

### OpenAI configuration ###

# Default model
openai_model = "gpt-5-mini"

# API key environment variable name
# overrides openai_api_key if set, set to "none" to disable OpenAI
openai_api_key_env="none"

# API key string (set to "none" to disable OpenAI)
openai_api_key="none"
```

### Basic examples

```bash
# Compare feature branch against main, print to stdout
eulachon --base main --head feature/my-feature --provider claude

# Compare two release tags and write to a file
eulachon --base v1.0.0 --head v1.1.0 --provider openai --output CHANGELOG.md

# Summarise everything not yet on main (useful before opening a PR)
eulachon --base main --head HEAD
````

### All options

```
usage: eulachon [--repo PATH] --base REF --head REF --provider {claude,openai}
               [--model NAME] [--api-key KEY] [--max-diff-lines N] [--output FILE]

options:
  --repo PATH           path to the git repository (default: current directory)
  --base REF            base branch or ref (e.g. 'main', 'v1.0.0')
  --head REF            head branch or ref to compare against base
  --provider            LLM provider: claude or openai
  --model NAME          model override (defaults: claude-opus-4-5 / gpt-4o)
  --api-key KEY         API key, if not set via environment variable
  --max-diff-lines N    max diff lines sent to the LLM (default: 3000)
  --output FILE         write changelog to a file instead of stdout
```

## Bugs

If you find a bug, submit an issue, PR, or email me with a description and/or patch.

## License

Copyright (c) 2026 Ben O'Neill <ben@oneill.sh>. This work is released under
the terms of the MIT License. See [LICENSE](LICENSE) for the license terms.
