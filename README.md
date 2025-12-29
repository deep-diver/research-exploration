# LLM Explorer

> A powerful CLI tool for exploring research ideas using multiple LLM providers with features for multi-perspective analysis, chat history, and idea synthesis.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

- **Multiple LLM Providers**: Google Gemini, OpenAI GPT, Anthropic Claude, Z.ai GLM, and Mistral AI
- **Multi-Perspective Exploration**: Generate multiple thoughts from different providers simultaneously
- **Interactive Chat**: Streaming chat with markdown rendering and persistent history
- **Idea Synthesis**: Chat about multiple explorations to fuse and compare insights
- **Supervisor Mode**: Use a powerful LLM to synthesize and compare results across providers
- **Rich CLI**: Beautiful terminal interface with progress tracking and colorful output
- **Persistent History**: All explorations and chats saved to SQLite database
- **Web Search**: Enable web search for models that support it

## Installation

```bash
# Clone the repository
git clone https://github.com/deep-diver/research-exploration.git
cd research-exploration

# Install in editable mode
pip install -e .
```

## Configuration

Set your API keys as environment variables:

```bash
# Required for each provider you want to use
export GEMINI_API_KEY="your-key"        # Get from https://aistudio.google.com/
export OPENAI_API_KEY="your-key"        # Get from https://platform.openai.com/
export ANTHROPIC_API_KEY="your-key"     # Get from https://console.anthropic.com/
export ZAI_API_KEY="your-key"           # Get from https://docs.z.ai/
export MISTRAL_API_KEY="your-key"       # Get from https://console.mistral.ai/
```

Or create a `.env` file:

```bash
cp .env.example .env
# Edit .env with your API keys
```

## Quick Start

```bash
# Explore with all available providers (3 thoughts each)
llm-explorer explore "What are the implications of quantum computing on cryptography?"

# Use specific providers and models
llm-explorer explore "Explain machine learning" -p gemini -p openai:gpt-5.2

# Generate more thoughts per provider
llm-explorer explore "Research topic" -n 5

# Use a supervisor to synthesize results
llm-explorer explore "Complex topic" -p gemini -p openai --supervisor anthropic:claude-opus-4-5

# Chat about exploration results
llm-explorer chat-new gemini -e 1 --title "About my research"

# Chat about multiple explorations to fuse ideas
llm-explorer chat-new gemini -e 1,2,3 --title "Comparing perspectives"
```

## Commands

### explore - Generate Multi-Perspective Insights

```bash
llm-explorer explore PROMPT [OPTIONS]
```

Generate multiple thoughts from different LLM providers about your research question.

**Options:**
| Option | Description |
|--------|-------------|
| `-p, --provider PROVIDER` | Provider to use (format: `provider`, `provider:model`, or `provider:model:thinking_level`). Can be repeated |
| `-a, --all` | Use all available providers |
| `-n, --num-thoughts INT` | Number of thoughts per provider (default: 3) |
| `-t, --temperature FLOAT` | Sampling temperature 0.0-2.0 (default: 1.0) |
| `-j, --parallel INT` | Number of parallel workers (default: 1) |
| `--max-tokens INT` | Maximum tokens to generate |
| `-o, --output-dir PATH` | Output directory (default: `outputs`) |
| `--format FORMAT` | Output format: `json`, `text`, or `both` (default: `both`) |
| `--prompt-file PATH` | Read prompt from file |
| `--supervisor MODEL` | Use a model to synthesize and compare all results |
| `--enable-search` | Enable web search (for models that support it) |

**Examples:**

```bash
# Use all providers
llm-explorer explore "AI safety research directions" --all

# Specific models with thinking levels
llm-explorer explore "Solve: P vs NP" \
  -p openai:gpt-5.2:xhigh \
  -p anthropic:claude-opus-4-5:high \
  -p gemini:gemini-3-pro-preview \
  -n 5

# With supervisor synthesis
llm-explorer explore "Climate change solutions" \
  -p gemini -p openai -p anthropic \
  --supervisor openai:gpt-5.2:high

# Read from file
llm-explorer explore "" --prompt-file research_prompt.txt
```

### chat-new - Start Interactive Chat

```bash
llm-explorer chat-new [PROVIDER_MODEL] [OPTIONS]
```

Start an interactive chat session with streaming markdown output.

**Options:**
| Option | Description |
|--------|-------------|
| `-s, --session-id INT` | Resume an existing chat session |
| `-e, --exploration-id IDS` | Chat about exploration(s) - comma-separated IDs (e.g., `1,2,3`) |
| `--title TEXT` | Title for the chat session |
| `--report FORMAT` | Report format: `supervisor`, `text`, or `auto` (default) |

**Examples:**

```bash
# New chat session
llm-explorer chat-new gemini

# Chat about a specific exploration
llm-explorer chat-new openai:gpt-5-mini -e 3 --title "About my meditation research"

# Chat about multiple explorations to fuse ideas
llm-explorer chat-new anthropic -e 1,2,3 --title "Comparing multiple perspectives"

# Resume existing session
llm-explorer chat-new --session-id 5
```

### chats - Manage Chat History

```bash
# List all chat sessions
llm-explorer chats list

# Show chat session details
llm-explorer chats show SESSION_ID

# Resume a chat interactively
llm-explorer chats resume SESSION_ID

# Delete a chat session
llm-explorer chats delete SESSION_ID
```

### history - Manage Exploration History

```bash
# List explorations
llm-explorer history list [-n LIMIT] [--offset N] [-p PROVIDER] [-m MODEL]

# Show exploration details with all results
llm-explorer history show EXPLORATION_ID

# Search by prompt content
llm-explorer history search "query"

# Get statistics
llm-explorer history stats

# Delete an exploration
llm-explorer history delete EXPLORATION_ID
```

### list-providers & list-models

```bash
# List all providers
llm-explorer list-providers

# List all models with max output tokens
llm-explorer list-models

# List models for specific provider
llm-explorer list-models -p openai
```

### chat - Quick One-Shot Query

```bash
llm-explorer chat PROMPT [OPTIONS]
```

Get a quick response from a single model without chat history.

## Model Selection & Thinking Levels

Use the format `provider:model:thinking_level`:

- `provider` - Use provider's default model
- `provider:model` - Use specific model
- `provider:model:thinking_level` - Use model with thinking level

**Thinking Levels:**
- **OpenAI GPT-5**: `none`, `low`, `medium`, `high`, `xhigh`
- **OpenAI o1**: `low`, `medium`, `high`
- **Anthropic Claude**: `low` (1K tokens), `medium` (20K tokens), `high` (50K tokens)

```bash
# Maximum reasoning on GPT-5.2
llm-explorer explore "Prove Fermat's Last Theorem" -p openai:gpt-5.2:xhigh

# Medium extended thinking on Claude
llm-explorer explore "Analyze this paper" -p anthropic:claude-opus-4-5:medium

# Mix different reasoning approaches
llm-explorer explore "Cure for cancer" \
  -p openai:gpt-5.2:high \
  -p anthropic:claude-opus-4-5:medium \
  -p gemini:gemini-2.5-pro
```

## Available Models

### Google Gemini (AI Studio)
- `gemini-2.5-flash` (default, fast with 65K output)
- `gemini-3-pro-preview` (most capable, 65K output)
- `gemini-3-flash-preview` (speed + intelligence)
- `gemini-2.5-pro` (thinking model)
- `gemini-1.5-flash`, `gemini-1.5-pro`

### OpenAI GPT
- `gpt-5-mini` (default, cost-optimized with 128K output)
- `gpt-5.2` (latest flagship, 128K output)
- `gpt-5.2-pro` (maximum compute for thinking)
- `gpt-5.1`, `gpt-5.1-codex-max`
- `o1-pro`, `o1`, `o4-mini` (reasoning models)
- `gpt-4o`, `gpt-4o-mini`

### Anthropic Claude
- `claude-sonnet-4-5` (default, 64K output)
- `claude-opus-4-5` (most capable, 64K output)
- `claude-haiku-4-5` (fastest, 64K output)
- All support extended thinking with thinking levels

### Z.ai GLM
- `glm-4.7` (default, latest flagship)
- `glm-4.6` (advanced reasoning)
- `glm-4.5`, `glm-4.5-air`
- `glm-4.6v` (vision model)

### Mistral AI
- `mistral-small-3-2` (default)
- `mistral-large-3` (frontier model)
- `devstral-2` (code agents)
- `codestral` (code model)
- `magistral-medium-1-2`, `magistral-small-1-2` (reasoning models)

## Output

### Exploration Results

Results are saved to the output directory (default: `outputs/`):

- `exploration_YYYY-MM-DD_HH-MM-SS.txt` - Human-readable report
- `supervisor_report_YYYY-MM-DD_HH-MM-SS.md` - Supervisor synthesis (if used)
- `exploration_YYYY-MM-DD_HH-MM-SS.json` - Full JSON with metadata

### Database

All explorations and chats are stored in `explorations.db` (SQLite) for:
- Quick history lookup
- Chat session management
- Exploration context for chats
- Statistics and analysis

## Examples

### Research Exploration

```bash
# Explore a topic from multiple AI perspectives
llm-explorer explore "What are the ethical implications of AGI?" \
  --all \
  -n 5 \
  --supervisor anthropic:claude-opus-4-5:high

# Compare different reasoning approaches
llm-explorer explore "Design a secure voting system" \
  -p openai:gpt-5.2:xhigh \
  -p anthropic:claude-opus-4-5:high \
  -p gemini:gemini-3-pro-preview \
  -n 3
```

### Idea Synthesis

```bash
# Run multiple explorations
llm-explorer explore "Quantum computing applications" -p gemini -n 2
llm-explorer explore "Classical computing limits" -p openai -n 2
llm-explorer explore "Hybrid approaches" -p anthropic -n 2

# Chat about all of them together to fuse insights
llm-explorer chat-new gemini -e 1,2,3 --title "Synthesizing quantum research"
```

### Interactive Research Chat

```bash
# Start a chat about your exploration
llm-explorer chat-new anthropic -e 5 --title "Deep dive into my research"

# Or resume a previous chat
llm-explorer chats resume 3

# List all your chats
llm-explorer chats list
```

## License

MIT License - see LICENSE file for details.
