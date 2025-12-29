"""CLI interface for LLM Explorer."""

import sys
from pathlib import Path
from typing import Optional

import click
import rich.box
from dotenv import load_dotenv
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .explorer import Explorer, ExplorationConfig, ExplorationRequest
from .providers import PROVIDERS
from .database import ExplorationDatabase


# Load environment variables from .env file
load_dotenv()

console = Console()


def validate_provider_model(ctx, param, value):
    """Validate provider:model:thinking_level format."""
    if value is None:
        return None

    parts = value.split(":")
    provider = parts[0].lower()

    if provider not in PROVIDERS:
        raise click.BadParameter(
            f"Unknown provider '{provider}'. Available: {', '.join(PROVIDERS.keys())}"
        )

    model = parts[1] if len(parts) > 1 else None
    thinking_level = parts[2] if len(parts) > 2 else None

    # Validate thinking_level if provided
    # Valid levels: low, medium, high, xhigh (GPT-5 models only)
    valid_levels = ("low", "medium", "high", "xhigh", "none")
    if thinking_level and thinking_level.lower() not in valid_levels:
        raise click.BadParameter(
            f"Invalid thinking_level '{thinking_level}'. Must be: none, low, medium, high, or xhigh"
        )

    return ExplorationRequest(
        provider_name=provider,
        model=model,
        thinking_level=thinking_level.lower() if thinking_level else None
    )


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """LLM Explorer - Explore research ideas with multiple LLM providers.

    Supports Google Gemini (AI Studio), OpenAI GPT, Anthropic Claude, Z.ai GLM, and Mistral AI.

    API keys should be set as environment variables:
    - GEMINI_API_KEY
    - OPENAI_API_KEY
    - ANTHROPIC_API_KEY
    - ZAI_API_KEY
    - MISTRAL_API_KEY
    """
    pass


@cli.command()
@click.argument("prompt", type=str)
@click.option(
    "-p", "--provider",
    "providers",
    multiple=True,
    callback=lambda ctx, param, values: [validate_provider_model(ctx, param, v) for v in values],
    help="Provider to use (format: provider, provider:model, or provider:model:thinking_level). Can be specified multiple times.",
)
@click.option(
    "-a", "--all",
    is_flag=True,
    help="Use all available providers.",
)
@click.option(
    "-n", "--num-thoughts",
    default=3,
    type=int,
    show_default=True,
    help="Number of thoughts to generate per provider.",
)
@click.option(
    "-t", "--temperature",
    default=1.0,
    type=float,
    show_default=True,
    help="Sampling temperature (0.0 to 2.0).",
)
@click.option(
    "--max-tokens",
    default=None,
    type=int,
    help="Maximum tokens to generate.",
)
@click.option(
    "-o", "--output-dir",
    default="outputs",
    type=Path,
    show_default=True,
    help="Output directory for results.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["both", "json", "text"]),
    default="both",
    show_default=True,
    help="Output format for saved results.",
)
@click.option(
    "--prompt-file",
    type=click.Path(exists=True),
    help="Read prompt from a file instead of argument.",
)
@click.option(
    "-j", "--parallel",
    "parallel_workers",
    default=1,
    type=int,
    show_default=True,
    help="Number of parallel workers for generation (1 = sequential).",
)
@click.option(
    "--search",
    "enable_search",
    is_flag=True,
    help="Enable web search tool for all providers (if supported).",
)
@click.option(
    "--supervisor",
    "supervisor_model",
    default=None,
    type=str,
    help="Supervisor model for aggregation (format: provider or provider:model, e.g., openai:gpt-5.2).",
)
def explore(
    prompt: str,
    providers: list[ExplorationRequest],
    all: bool,
    num_thoughts: int,
    temperature: float,
    max_tokens: Optional[int],
    output_dir: Path,
    output_format: str,
    prompt_file: Optional[str],
    parallel_workers: int,
    enable_search: bool,
    supervisor_model: Optional[str],
):
    """Explore a research idea with multiple LLMs.

    PROMPT: The research idea or prompt to explore.

    Example:
        llm-explorer explore "What are the implications of quantum computing on cryptography?"
            -p gemini -p openai:gpt-4o -n 5
    """
    # Read prompt from file if specified
    if prompt_file:
        with open(prompt_file, "r", encoding="utf-8") as f:
            prompt = f.read()

    # Build list of providers to use
    requests: list[ExplorationRequest] = []

    if all:
        # Use all available providers
        for provider_name in PROVIDERS.keys():
            requests.append(ExplorationRequest(provider_name=provider_name))
    elif providers:
        requests.extend(providers)
    else:
        # Default to all providers if none specified
        console.print("[yellow]No providers specified. Using all available providers.[/yellow]")
        for provider_name in PROVIDERS.keys():
            requests.append(ExplorationRequest(provider_name=provider_name))

    # Display exploration plan
    console.print("\n")
    parallel_info = f"Parallel: {parallel_workers} workers" if parallel_workers > 1 else "Sequential"
    search_info = "[green]Enabled[/green]" if enable_search else "Disabled"
    supervisor_info = f"[cyan]{supervisor_model}[/cyan]" if supervisor_model else "None"
    console.print(Panel.fit(
        f"[bold blue]LLM Exploration Session[/bold blue]\n"
        f"Prompt: [cyan]{prompt[:100]}{'...' if len(prompt) > 100 else ''}[/cyan]\n"
        f"Providers: {len(requests)}\n"
        f"Thoughts per provider: {num_thoughts}\n"
        f"Total generations: {len(requests) * num_thoughts}\n"
        f"Temperature: {temperature}\n"
        f"Web Search: {search_info}\n"
        f"Supervisor: {supervisor_info}\n"
        f"Mode: {parallel_info}",
        title="Exploration Plan",
    ))

    table = Table(title="Providers to use")
    table.add_column("Provider", style="cyan")
    table.add_column("Model", style="magenta")
    table.add_column("Thinking", style="yellow")

    for req in requests:
        provider_cls = PROVIDERS[req.provider_name]
        model = req.model or provider_cls(None).default_model
        thinking = req.thinking_level or "-"
        table.add_row(req.provider_name, model, thinking)

    console.print(table)
    console.print()

    # Create config and run exploration
    config = ExplorationConfig(
        num_thoughts=num_thoughts,
        temperature=temperature,
        max_tokens=max_tokens,
        output_dir=str(output_dir),
        parallel_workers=parallel_workers,
        enable_search=enable_search,
        supervisor_model=supervisor_model,
    )

    explorer = Explorer(config, console)

    def progress_callback(current: int, total: int, result):
        """Callback for progress updates."""
        status = "[green]✓[/green]" if not result.error else "[red]✗[/red]"
        console.print(f"{status} [{current}/{total}] {result.provider}/{result.model} - Thought {result.thought_index}")

    result = explorer.explore(prompt, requests, progress_callback)

    # Save results
    console.print("\n")
    if output_format in ("json", "both"):
        explorer.save_result(result)

    if output_format in ("text", "both"):
        explorer.save_text_report(result)

    # Generate and save supervisor report if configured
    supervisor_result = explorer.generate_supervisor_report(result)
    if supervisor_result and not supervisor_result.error:
        # Save supervisor report as Markdown
        supervisor_filename = f"supervisor_report_{result.timestamp.replace(':', '-').replace('.', '-')}.md"
        supervisor_path = Path(output_dir) / supervisor_filename

        # Build metadata section
        successful_results = [r for r in result.results if not r.error]
        models_used = set()
        for r in successful_results:
            models_used.add(f"{r.provider}/{r.model}")

        with open(supervisor_path, "w", encoding="utf-8") as f:
            # YAML frontmatter
            f.write("---\n")
            f.write("title: \"Supervisor Aggregation Report\"\n")
            f.write(f"supervisor_model: {supervisor_result.model}\n")
            f.write(f"timestamp: {result.timestamp}\n")
            f.write(f"original_prompt: {result.prompt[:100]}{'...' if len(result.prompt) > 100 else ''}\n")
            f.write(f"total_generations: {len(result.results)}\n")
            f.write(f"successful: {len(successful_results)}\n")
            f.write(f"models_used: {', '.join(sorted(models_used))}\n")
            f.write("---\n\n")

            # Markdown content
            f.write("# Supervisor Aggregation Report\n\n")
            f.write(f"**Generated by:** {supervisor_result.model} (Supervisor)\n")
            f.write(f"**Timestamp:** {result.timestamp}\n")
            f.write(f"**Original Prompt:** {result.prompt}\n\n")
            f.write("---\n\n")
            f.write(supervisor_result.content)

        console.print(f"[green]Supervisor report saved to:[/green] {supervisor_path}")

    # Save to database
    exploration_id = explorer.save_to_database(result)

    # Display summary
    console.print("\n")
    supervisor_status = f"\nSupervisor Report: [green]Generated[/green]" if supervisor_result and not supervisor_result.error else ""

    # Build failed details
    failed_results = [r for r in result.results if r.error]
    failed_details = ""
    if failed_results:
        failed_details = "\n\n[red]Failed Generations:[/red]"
        for r in failed_results:
            failed_details += f"\n  • {r.provider}/{r.model}: {r.error[:60]}{'...' if len(r.error) > 60 else ''}"

    console.print(Panel.fit(
        f"[bold green]Exploration Complete![/bold green]\n"
        f"Total generations: {result.to_dict()['total_generations']}\n"
        f"Successful: [green]{result.to_dict()['successful']}[/green]\n"
        f"Failed: [red]{result.to_dict()['failed']}[/red]"
        f"{supervisor_status}"
        f"{failed_details}",
        title="Summary",
    ))


@cli.command()
@click.option("-p", "--provider", "provider_filter", help="Show models for specific provider only")
def list_models(provider_filter: Optional[str]):
    """List all available models for each provider.

    Use this to see what models you can select with the -p provider:model option.
    """
    providers_to_show = [provider_filter.lower()] if provider_filter else list(PROVIDERS.keys())

    for provider_name in providers_to_show:
        if provider_name not in PROVIDERS:
            console.print(f"[red]Unknown provider: {provider_filter}[/red]")
            console.print(f"Available providers: {', '.join(PROVIDERS.keys())}")
            return

    for provider_name in providers_to_show:
        provider_cls = PROVIDERS[provider_name]
        try:
            provider = provider_cls()
            default = provider.default_model
            models = provider.available_models()

            console.print(f"\n[bold cyan]{provider_name.upper()}[/bold cyan]")
            console.print(f"[dim]Default: {default}[/dim]\n")

            table = Table(title=f"{provider_name.upper()} Models", box=rich.box.ROUNDED, header_style="bold magenta")
            table.add_column("Model", style="cyan", width=35)
            table.add_column("Max Output", justify="right", style="yellow", width=12)
            table.add_column("Notes", style="dim", width=20)

            for model in models:
                is_default = " [green](default)[/green]" if model == default else ""
                # Get max tokens from provider if available
                max_tokens_display = "N/A"
                notes = ""
                if hasattr(provider, 'MAX_OUTPUT_TOKENS'):
                    max_tokens = provider.MAX_OUTPUT_TOKENS.get(model)
                    if max_tokens:
                        # Format nicely (e.g., 128000 -> 128K, 65536 -> 65K)
                        if max_tokens >= 1000000:
                            max_tokens_display = f"{max_tokens // 1000000}M"
                        elif max_tokens >= 1000:
                            max_tokens_display = f"{max_tokens // 1000}K"
                        else:
                            max_tokens_display = str(max_tokens)
                table.add_row(f"{model}{is_default}", max_tokens_display, notes)

            console.print(table)
        except Exception as e:
            console.print(f"\n[bold cyan]{provider_name.upper()}[/bold cyan]")
            console.print(f"[red]Error: {e}[/red]")


@cli.command()
def list_providers():
    """List all available providers and their default models."""
    table = Table(title="Available LLM Providers")
    table.add_column("Provider", style="cyan", no_wrap=True)
    table.add_column("Default Model", style="magenta")
    table.add_column("Command", style="green")
    table.add_column("Models", style="dim")

    for name, provider_cls in PROVIDERS.items():
        try:
            provider = provider_cls()
            default = provider.default_model
            model_count = len(provider.available_models())
            models_text = f"{model_count} models (use 'list-models' to see all)"
            table.add_row(name, default, f"-p {name}", models_text)
        except Exception as e:
            table.add_row(name, "[red]API key not set[/red]", f"-p {name}", f"[dim]{str(e)}[/dim]")

    console.print(table)
    console.print("\n[dim]Tip: Use 'llm-explorer list-models' to see all available models.[/dim]")
    console.print("[dim]Tip: Use 'llm-explorer list-models -p provider' to see models for specific provider.[/dim]")


@cli.command()
@click.argument("prompt", type=str)
@click.option(
    "-p", "--provider",
    default="gemini",
    help="Provider to use.",
)
@click.option(
    "-m", "--model",
    help="Model to use (overrides provider default).",
)
def chat(prompt: str, provider: str, model: Optional[str]):
    """Quick chat with a single LLM.

    PROMPT: The prompt to send.

    Example:
        llm-explorer chat "Explain quantum entanglement" -p gemini -m gemini-2.5-flash
    """
    req = validate_provider_model(None, None, f"{provider}:{model}" if model else provider)

    from .providers import get_provider

    console.print(f"[cyan]Sending to {req.provider_name}/{req.model or 'default model'}...[/cyan]\n")

    try:
        llm = get_provider(req.provider_name)

        # Streaming: show plain text during generation, then replace with rendered markdown
        console.print(f"[bold cyan]{req.provider_name}:[/bold cyan]")

        content = ""
        stream_text = Text()

        def stream_callback(chunk: str):
            nonlocal content
            # Accumulate content and update streaming text display
            content += chunk
            stream_text.append(chunk)

        # Use Live to display content, replacing with markdown at the end
        with Live(stream_text, console=console, refresh_per_second=10) as live:
            result = llm.generate_streaming(
                prompt=prompt,
                model=req.model,
                temperature=1.0,
                callback=stream_callback,
            )

            if result.error:
                live.stop()
                console.print(f"[red]Error:[/red] {result.error}")
                sys.exit(1)

            # Replace with rendered markdown
            live.update(Markdown(result.content))

        if result.tokens_used:
            console.print(f"\n[dim]Tokens used: {result.tokens_used}[/dim]")
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("exploration_id", type=int)
@click.argument("provider_model", callback=lambda ctx, param, value: validate_provider_model(ctx, param, value) if value else None, default="gemini")
@click.option(
    "--db-path",
    default="explorations.db",
    help="Path to the database file.",
)
@click.option(
    "--report",
    type=click.Choice(["supervisor", "text", "auto"]),
    default="auto",
    help="Which report to use as context: supervisor (markdown), text (txt), or auto (prefer supervisor).",
)
def hist_chat(exploration_id: int, provider_model: ExplorationRequest, db_path: str, report: str):
    """Chat with a model about a previous exploration result.

    Loads the markdown report from the exploration and starts an interactive chat session.

    PROVIDER_MODEL: Provider and model (format: provider, provider:model, or provider:model:thinking_level).
                   Defaults to 'gemini' if not specified.

    Example:
        llm-explorer hist-chat 3 openai:gpt-5-mini
        llm-explorer hist-chat 3 anthropic:claude-opus-4-5:high
    """
    # Get exploration from database
    db = ExplorationDatabase(db_path)
    exploration = db.get_exploration(exploration_id)

    if not exploration:
        console.print(f"[red]Exploration {exploration_id} not found.[/red]")
        sys.exit(1)

    # Get output directory and find the report file
    output_dir = Path(exploration["config"]["output_dir"])
    timestamp = exploration["timestamp"].replace(":", "-").replace(".", "-")

    markdown_file = None
    if report in ("supervisor", "auto"):
        supervisor_file = output_dir / f"supervisor_report_{timestamp}.md"
        if supervisor_file.exists():
            markdown_file = supervisor_file

    if not markdown_file and report in ("text", "auto"):
        text_file = output_dir / f"exploration_{timestamp}.txt"
        if text_file.exists():
            markdown_file = text_file

    if not markdown_file:
        console.print(f"[yellow]No report file found for exploration {exploration_id}.[/yellow]")
        console.print(f"[dim]Searched in:[/dim] {output_dir}")
        sys.exit(1)

    # Read the markdown content
    context_content = markdown_file.read_text(encoding="utf-8")

    # Setup provider
    from .providers import get_provider
    llm = get_provider(provider_model.provider_name)

    # Display session info
    console.print()
    console.print(Panel.fit(
        f"[bold cyan]Chat Session[/bold cyan]\n"
        f"[dim]Context:[/dim] Exploration #{exploration_id}\n"
        f"[dim]Model:[/dim] {provider_model.provider_name}/{provider_model.model or 'default'}\n"
        f"[dim]Report:[/dim] {markdown_file.name}\n"
        f"[dim]Type 'quit' or 'exit' to end session[/dim]",
        title="Session",
    ))

    # Show a preview of the context
    context_preview = context_content[:200] + "..." if len(context_content) > 200 else context_content
    console.print(f"\n[dim]Context preview:[/dim]")
    console.print(f"[dim]{context_preview}[/dim]\n")

    # Interactive chat loop
    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ")

            if not user_input.strip():
                continue

            if user_input.lower().strip() in ("quit", "exit", "q"):
                console.print("[dim]Ending chat session.[/dim]")
                break

            # Build prompt with context
            system_prompt = f"""You are chatting about the following exploration report.

=== EXPLORATION REPORT ===
{context_content}
=== END OF REPORT ===

Please answer questions about this report. Be helpful and refer to the content above.
"""

            full_prompt = f"{system_prompt}\n\nUser: {user_input}"

            # Streaming: show plain text during generation, then replace with rendered markdown
            console.print(f"\n[bold cyan]{provider_model.provider_name}:[/bold cyan]")

            content = ""
            stream_text = Text()

            def stream_callback(chunk: str):
                nonlocal content
                # Accumulate content and update streaming text display
                content += chunk
                stream_text.append(chunk)

            # Use Live to display content, replacing with markdown at the end
            with Live(stream_text, console=console, refresh_per_second=10) as live:
                result = llm.generate_streaming(
                    prompt=full_prompt,
                    model=provider_model.model,
                    temperature=1.0,
                    thinking_level=provider_model.thinking_level,
                    callback=stream_callback,
                )

                if result.error:
                    live.stop()
                    console.print(f"[red]Error:[/red] {result.error}")
                    continue

                # Replace with rendered markdown
                live.update(Markdown(result.content))

            if result.tokens_used:
                console.print(f"[dim]Tokens: {result.tokens_used}[/dim]\n")

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Type 'quit' to exit.[/dim]")
        except EOFError:
            console.print("\n[dim]Ending chat session.[/dim]")
            break


@cli.group()
def history():
    """Manage and query exploration history from the database."""
    pass


@cli.command()
@click.argument("provider_model", callback=lambda ctx, param, value: validate_provider_model(ctx, param, value) if value else None, default="gemini")
@click.option(
    "--title",
    help="Title for the chat session.",
)
@click.option(
    "--db-path",
    default="explorations.db",
    help="Path to the database file.",
)
@click.option(
    "-s", "--session-id",
    type=int,
    help="Resume an existing chat session.",
)
@click.option(
    "-e", "--exploration-id",
    type=str,
    help="Start chat about exploration result(s) - comma-separated IDs to fuse ideas from multiple explorations.",
)
@click.option(
    "--report",
    type=click.Choice(["supervisor", "text", "auto"]),
    default="auto",
    help="Which report to use as context: supervisor (markdown), text (txt), or auto (prefer supervisor).",
)
def chat_new(provider_model: ExplorationRequest, title: Optional[str], db_path: str, session_id: Optional[int],
             exploration_id: Optional[str], report: str):
    """Start a new interactive chat session with history saving.

    PROVIDER_MODEL: Provider and model (format: provider, provider:model, or provider:model:thinking_level).
                   Defaults to 'gemini' if not specified.

    Example:
        llm-explorer chat-new openai:gpt-5-mini --title "Quantum Physics Discussion"
        llm-explorer chat-new gemini --session-id 5
        llm-explorer chat-new anthropic -e 3 --title "About Meditation Research"
        llm-explorer chat-new gemini -e 1,2,3 --title "Comparing Multiple Explorations"
    """
    from .providers import get_provider
    import json
    db = ExplorationDatabase(db_path)

    # Parse exploration IDs (comma-separated)
    exploration_ids = None
    if exploration_id:
        try:
            exploration_ids = [int(x.strip()) for x in exploration_id.split(",")]
        except ValueError:
            console.print(f"[red]Invalid exploration IDs: {exploration_id}[/red]")
            sys.exit(1)

    session = {}  # Initialize session dict
    context_content = None  # Optional exploration context (now can be multiple)

    if session_id:
        # Resume existing session
        loaded_session = db.get_chat_session(session_id)
        if not loaded_session:
            console.print(f"[red]Chat session {session_id} not found.[/red]")
            sys.exit(1)

        # Override provider/model from session
        provider_model = ExplorationRequest(
            provider_name=loaded_session["provider"],
            model=loaded_session["model"],
            thinking_level=None,
        )
        session = loaded_session  # Use loaded session
        console.print(f"[dim]Resuming chat session #[/dim][cyan]{session_id}[/cyan]")

        # Use exploration_ids from session if available
        if loaded_session.get("exploration_ids"):
            exploration_ids = loaded_session["exploration_ids"]
    else:
        # Create new session
        # Convert exploration_ids to JSON string for storage (or single int for backward compat)
        exploration_id_value = exploration_ids[0] if exploration_ids and len(exploration_ids) == 1 else (
            json.dumps(exploration_ids) if exploration_ids else None
        )
        session_id = db.create_chat_session(
            provider=provider_model.provider_name,
            model=provider_model.model or "default",
            title=title,
            exploration_id=exploration_id_value,
        )
        console.print(f"[dim]Created new chat session #[/dim][cyan]{session_id}[/cyan]")

    # Load exploration context if specified
    if exploration_ids and not session.get("messages"):
        contexts = []
        for eid in exploration_ids:
            exploration = db.get_exploration(eid)
            if not exploration:
                console.print(f"[red]Exploration {eid} not found.[/red]")
                sys.exit(1)

            # Get the report file
            output_dir = Path(exploration["config"]["output_dir"])
            timestamp = exploration["timestamp"].replace(":", "-").replace(".", "-")

            markdown_file = None
            if report in ("supervisor", "auto"):
                supervisor_file = output_dir / f"supervisor_report_{timestamp}.md"
                if supervisor_file.exists():
                    markdown_file = supervisor_file

            if not markdown_file and report in ("text", "auto"):
                text_file = output_dir / f"exploration_{timestamp}.txt"
                if text_file.exists():
                    markdown_file = text_file

            if markdown_file:
                content = markdown_file.read_text(encoding="utf-8")
                contexts.append(f"=== Exploration #{eid}: {exploration['prompt']} ===\n\n{content}")
                console.print(f"[dim]Loaded exploration #[/dim][cyan]{eid}[/cyan] as context")
            else:
                console.print(f"[yellow]No report file found for exploration {eid}[/yellow]")
                sys.exit(1)

        # Combine all contexts
        if contexts:
            context_content = "\n\n---\n\n".join(contexts)

    llm = get_provider(provider_model.provider_name)

    # Display session info with more details
    console.print()

    panel_lines = [
        f"[bold cyan]Chat Session:[/bold cyan] [bold magenta]#{session_id}[/bold magenta]",
        f"[dim]Model:[/dim] {provider_model.provider_name}/{provider_model.model or 'default'}",
    ]

    # Use session title if available, otherwise use the title parameter
    display_title = session.get("title") or title
    if display_title:
        panel_lines.append(f"[dim]Title:[/dim] {display_title}")

    if exploration_ids:
        if len(exploration_ids) == 1:
            panel_lines.append(f"[dim]Context:[/dim] Exploration #{exploration_ids[0]}")
        else:
            ids_str = ",".join(str(eid) for eid in exploration_ids)
            panel_lines.append(f"[dim]Context:[/dim] Explorations #{ids_str}")

    if session.get("messages"):
        panel_lines.append(f"[dim]Messages:[/dim] {len(session['messages'])} previous messages loaded")

    panel_lines.append("[dim]Type 'quit' or 'exit' to end session[/dim]")

    console.print(Panel.fit(
        "\n".join(panel_lines),
        title="Chat",
    ))

    # Load previous messages if resuming
    if session.get("messages"):
        console.print(f"\n[dim]{'='*60}[/dim]")
        console.print(f"[dim]Previous Messages ({len(session['messages'])}):[/dim]")
        console.print(f"[dim]{'='*60}[/dim]\n")
        for msg in session["messages"]:
            role_display = "[bold green]You:[/bold green]" if msg["role"] == "user" else "[bold cyan]Assistant:[/bold cyan]"
            console.print(role_display)
            # Render assistant messages as markdown
            if msg["role"] == "assistant":
                console.print(Markdown(msg["content"]))
            else:
                console.print(Text(msg["content"]))
            if msg["tokens_used"]:
                console.print(f"[dim]Tokens: {msg['tokens_used']}[/dim]")
            console.print()
        console.print(f"[dim]{'='*60}[/dim]\n")

    # Chat loop
    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ")

            if not user_input.strip():
                continue

            if user_input.lower().strip() in ("quit", "exit", "q"):
                console.print("[dim]Ending chat session.[/dim]")
                break

            # Save user message
            db.save_chat_message(session_id, "user", user_input)

            # Build prompt with exploration context and conversation history
            parts = []

            # Add exploration context if available
            if context_content:
                if exploration_ids and len(exploration_ids) == 1:
                    parts.append(f"""You are chatting about the following exploration report.

=== EXPLORATION REPORT ===
{context_content}
=== END OF REPORT ===

Please answer questions about this report. Be helpful and refer to the content above.
""")
                else:
                    parts.append(f"""You are chatting about the following exploration reports.

{context_content}

Please answer questions about these reports. Compare and contrast the different explorations when relevant. Be helpful and refer to the content above.
""")

            # Add conversation history
            if session.get("messages"):
                history_text = "\n".join([
                    f"{m['role']}: {m['content']}"
                    for m in session["messages"]
                ])
                parts.append(history_text)

            parts.append(f"user: {user_input}")
            parts.append("assistant:")

            full_prompt = "\n".join(parts)

            # Streaming: show plain text during generation, then replace with rendered markdown
            console.print(f"\n[bold cyan]{provider_model.provider_name}:[/bold cyan]")

            content = ""
            stream_text = Text()

            def stream_callback(chunk: str):
                nonlocal content
                content += chunk
                stream_text.append(chunk)

            # Use Live to display content, replacing with markdown at the end
            with Live(stream_text, console=console, refresh_per_second=10) as live:
                result = llm.generate_streaming(
                    prompt=full_prompt,
                    model=provider_model.model,
                    temperature=1.0,
                    thinking_level=provider_model.thinking_level,
                    callback=stream_callback,
                )

                if result.error:
                    live.stop()
                    console.print(f"[red]Error:[/red] {result.error}")
                    continue

                # Replace with rendered markdown
                live.update(Markdown(result.content))

            # Save assistant message
            db.save_chat_message(session_id, "assistant", result.content, result.tokens_used)

            if result.tokens_used:
                console.print(f"[dim]Tokens: {result.tokens_used}[/dim]\n")

            # Update session messages in memory
            if "messages" not in session:
                session["messages"] = []
            session["messages"].append({"role": "user", "content": user_input})
            session["messages"].append({"role": "assistant", "content": result.content})

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Type 'quit' to exit.[/dim]")
        except EOFError:
            console.print("\n[dim]Ending chat session.[/dim]")
            break


@cli.group()
def chats():
    """Manage chat history from the database."""
    pass


@chats.command("list")
@click.option("-n", "--limit", default=20, type=int, help="Maximum number of sessions to show.")
@click.option("--offset", default=0, type=int, help="Number of sessions to skip.")
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
def chats_list(limit: int, offset: int, db_path: str):
    """List chat sessions."""
    db = ExplorationDatabase(db_path)
    sessions = db.list_chat_sessions(limit=limit, offset=offset)

    if not sessions:
        console.print("[yellow]No chat sessions found.[/yellow]")
        return

    for i, s in enumerate(sessions):
        title_display = s["title"] or "(no title)"
        console.print(f"[cyan]#{s['id']}[/cyan] [dim]{s['updated_at'][:19]}[/dim]")
        console.print(f"  [bold]{title_display}[/bold]")
        console.print(f"  [dim]{s['provider']}/{s['model']}[/dim] [dim]• {s['message_count']} messages[/dim]")
        # Show exploration context if available
        exploration_ids = s.get("exploration_ids", [])
        if exploration_ids:
            if len(exploration_ids) == 1:
                eid = exploration_ids[0]
                line = f"  [dim]Context:[/dim] #[cyan]{eid}[/cyan]"
                if s.get("exploration_prompt"):
                    line += f" [dim]{s['exploration_prompt']}[/dim]"
                console.print(line)
            else:
                ids_str = ",".join(str(eid) for eid in exploration_ids)
                console.print(f"  [dim]Context:[/dim] #[cyan]{ids_str}[/cyan] [dim](multiple explorations)[/dim]")
        if i < len(sessions) - 1:
            console.print()


@chats.command("show")
@click.argument("session_id", type=int)
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
def chats_show(session_id: int, db_path: str):
    """Show details of a chat session."""
    db = ExplorationDatabase(db_path)
    session = db.get_chat_session(session_id)

    if not session:
        console.print(f"[red]Chat session {session_id} not found.[/red]")
        sys.exit(1)

    console.print(f"\n[bold cyan]Chat Session #[/bold cyan][bold magenta]{session['id']}[/bold magenta]")
    console.print(f"[dim]Model:[/dim] {session['provider']}/{session['model']}")
    console.print(f"[dim]Created:[/dim] {session['created_at']}")
    exploration_ids = session.get('exploration_ids', [])
    if exploration_ids:
        if len(exploration_ids) == 1:
            eid = exploration_ids[0]
            line = f"[dim]Exploration Context:[/dim] #[cyan]{eid}[/cyan]"
            if session.get('exploration_prompt'):
                line += f" [dim]{session['exploration_prompt']}[/dim]"
            console.print(line)
        else:
            ids_str = ",".join(str(eid) for eid in exploration_ids)
            console.print(f"[dim]Exploration Context:[/dim] #[cyan]{ids_str}[/cyan] [dim](multiple explorations)[/dim]")
    console.print(f"[dim]Messages:[/dim] {len(session['messages'])}\n")

    for msg in session["messages"]:
        role_display = "[bold green]You:[/bold green]" if msg["role"] == "user" else "[bold cyan]Assistant:[/bold cyan]"
        console.print(role_display)
        # Render assistant messages as markdown
        if msg["role"] == "assistant":
            console.print(Markdown(msg["content"]))
        else:
            console.print(Text(msg["content"]))
        if msg["tokens_used"]:
            console.print(f"[dim]Tokens: {msg['tokens_used']}[/dim]")
        console.print()


@chats.command("resume")
@click.argument("session_id", type=int)
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
@click.option(
    "--report",
    type=click.Choice(["supervisor", "text", "auto"]),
    default="auto",
    help="Which report to use as context: supervisor (markdown), text (txt), or auto (prefer supervisor).",
)
def chats_resume(session_id: int, db_path: str, report: str):
    """Resume a chat session interactively.

    Example:
        llm-explorer chats resume 3
    """
    from .providers import get_provider
    db = ExplorationDatabase(db_path)

    session = db.get_chat_session(session_id)
    if not session:
        console.print(f"[red]Chat session {session_id} not found.[/red]")
        sys.exit(1)

    # Create ExplorationRequest from session
    provider_model = ExplorationRequest(
        provider_name=session["provider"],
        model=session["model"],
        thinking_level=None,
    )

    console.print(f"[dim]Resuming chat session #[/dim][cyan]{session_id}[/cyan]")

    # Load exploration context if the session has one
    context_content = None
    exploration_ids = session.get("exploration_ids", [])
    if exploration_ids:
        contexts = []
        for eid in exploration_ids:
            exploration = db.get_exploration(eid)
            if exploration:
                # Get the report file
                output_dir = Path(exploration["config"]["output_dir"])
                timestamp = exploration["timestamp"].replace(":", "-").replace(".", "-")

                markdown_file = None
                if report in ("supervisor", "auto"):
                    supervisor_file = output_dir / f"supervisor_report_{timestamp}.md"
                    if supervisor_file.exists():
                        markdown_file = supervisor_file

                if not markdown_file and report in ("text", "auto"):
                    text_file = output_dir / f"exploration_{timestamp}.txt"
                    if text_file.exists():
                        markdown_file = text_file

                if markdown_file:
                    content = markdown_file.read_text(encoding="utf-8")
                    contexts.append(f"=== Exploration #{eid}: {exploration['prompt']} ===\n\n{content}")
                    console.print(f"[dim]Loaded exploration #[/dim][cyan]{eid}[/cyan] as context")

        # Combine all contexts
        if contexts:
            context_content = "\n\n---\n\n".join(contexts)

    llm = get_provider(provider_model.provider_name)

    # Display session info
    console.print()
    panel_lines = [
        f"[bold cyan]Chat Session:[/bold cyan] [bold magenta]#{session_id}[/bold magenta]",
        f"[dim]Model:[/dim] {provider_model.provider_name}/{provider_model.model or 'default'}",
        f"[dim]Title:[/dim] {session['title'] or '(no title)'}",
    ]
    if exploration_ids:
        if len(exploration_ids) == 1:
            panel_lines.append(f"[dim]Context:[/dim] Exploration #{exploration_ids[0]}")
        else:
            ids_str = ",".join(str(eid) for eid in exploration_ids)
            panel_lines.append(f"[dim]Context:[/dim] Explorations #{ids_str}")
    panel_lines.extend([
        f"[dim]Messages:[/dim] {len(session.get('messages', []))} previous messages",
        f"[dim]Type 'quit' or 'exit' to end session[/dim]",
    ])
    console.print(Panel.fit("\n".join(panel_lines), title="Chat"))

    # Display previous messages
    if session.get("messages"):
        console.print(f"\n[dim]{'='*60}[/dim]")
        console.print(f"[dim]Previous Messages ({len(session['messages'])}):[/dim]")
        console.print(f"[dim]{'='*60}[/dim]\n")
        for msg in session["messages"]:
            role_display = "[bold green]You:[/bold green]" if msg["role"] == "user" else "[bold cyan]Assistant:[/bold cyan]"
            console.print(role_display)
            # Render assistant messages as markdown
            if msg["role"] == "assistant":
                console.print(Markdown(msg["content"]))
            else:
                console.print(Text(msg["content"]))
            if msg["tokens_used"]:
                console.print(f"[dim]Tokens: {msg['tokens_used']}[/dim]")
            console.print()
        console.print(f"[dim]{'='*60}[/dim]\n")

    # Chat loop
    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ")

            if not user_input.strip():
                continue

            if user_input.lower().strip() in ("quit", "exit", "q"):
                console.print("[dim]Ending chat session.[/dim]")
                break

            # Save user message
            db.save_chat_message(session_id, "user", user_input)

            # Build prompt with conversation history
            parts = []
            if context_content:
                if len(exploration_ids) == 1:
                    parts.append(f"""You are chatting about the following exploration report.

=== EXPLORATION REPORT ===
{context_content}
=== END OF REPORT ===

Please answer questions about this report. Be helpful and refer to the content above.
""")
                else:
                    parts.append(f"""You are chatting about the following exploration reports.

{context_content}

Please answer questions about these reports. Compare and contrast the different explorations when relevant. Be helpful and refer to the content above.
""")
            if session.get("messages"):
                history_text = "\n".join([
                    f"{m['role']}: {m['content']}"
                    for m in session["messages"]
                ])
                parts.append(history_text)
            parts.append(f"user: {user_input}\nassistant:")
            full_prompt = "\n".join(parts)

            # Streaming
            console.print(f"\n[bold cyan]{provider_model.provider_name}:[/bold cyan]")

            content = ""
            stream_text = Text()

            def stream_callback(chunk: str):
                nonlocal content
                content += chunk
                stream_text.append(chunk)

            with Live(stream_text, console=console, refresh_per_second=10) as live:
                result = llm.generate_streaming(
                    prompt=full_prompt,
                    model=provider_model.model,
                    temperature=1.0,
                    thinking_level=provider_model.thinking_level,
                    callback=stream_callback,
                )

                if result.error:
                    live.stop()
                    console.print(f"[red]Error:[/red] {result.error}")
                    continue

                live.update(Markdown(result.content))

            # Save assistant message
            db.save_chat_message(session_id, "assistant", result.content, result.tokens_used)

            if result.tokens_used:
                console.print(f"[dim]Tokens: {result.tokens_used}[/dim]\n")

            # Update session messages in memory
            if "messages" not in session:
                session["messages"] = []
            session["messages"].append({"role": "user", "content": user_input})
            session["messages"].append({"role": "assistant", "content": result.content})

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Type 'quit' to exit.[/dim]")
        except EOFError:
            console.print("\n[dim]Ending chat session.[/dim]")
            break


@chats.command("delete")
@click.argument("session_id", type=int)
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
def chats_delete(session_id: int, db_path: str, yes: bool):
    """Delete a chat session."""
    if not yes:
        if not click.confirm(f"Are you sure you want to delete chat session {session_id}?"):
            console.print("Cancelled.")
            return

    db = ExplorationDatabase(db_path)
    if db.delete_chat_session(session_id):
        console.print(f"[green]Deleted chat session {session_id}.[/green]")
    else:
        console.print(f"[red]Chat session {session_id} not found.[/red]")


@cli.group()
def history():
    """Manage and query exploration history from the database."""
    pass


@history.command("list")
@click.option("-n", "--limit", default=20, type=int, help="Maximum number of explorations to show.")
@click.option("--offset", default=0, type=int, help="Number of explorations to skip.")
@click.option("-p", "--provider", help="Filter by provider name.")
@click.option("-m", "--model", help="Filter by model name.")
@click.option("--successful-only", is_flag=True, help="Only show explorations with no failures.")
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
def history_list(limit: int, offset: int, provider: Optional[str], model: Optional[str],
                 successful_only: bool, db_path: str):
    """List exploration history."""
    db = ExplorationDatabase(db_path)
    explorations = db.list_explorations(
        limit=limit,
        offset=offset,
        provider=provider,
        model=model,
        successful_only=successful_only,
    )

    if not explorations:
        console.print("[yellow]No explorations found.[/yellow]")
        return

    # Two-line format per entry
    for i, exp in enumerate(explorations):
        # Line 1: ID, timestamp, prompt, status
        status = "[green]✓[/green]" if exp["failed"] == 0 else f"[green]✓[/green]{exp['successful']} [red]✗[/red]{exp['failed']}"
        prompt_short = exp["prompt"][:70] + "..." if len(exp["prompt"]) > 70 else exp["prompt"]
        console.print(f"[cyan]#{exp['id']}[/cyan] [dim]{exp['timestamp'][:19]}[/dim] {status}")
        console.print(f"  [bold]{prompt_short}[/bold]")

        # Line 2: output_dir, models
        models_short = exp["models_used"][:80] + "..." if exp["models_used"] and len(exp["models_used"]) > 80 else (exp["models_used"] or "")
        console.print(f"  [dim]Dir:[/dim] {exp['output_dir']}  [dim]Models:[/dim] {models_short}")

        # Add spacing between entries
        if i < len(explorations) - 1:
            console.print()


@history.command("show")
@click.argument("exploration_id", type=int)
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
def history_show(exploration_id: int, db_path: str):
    """Show details of a specific exploration."""
    db = ExplorationDatabase(db_path)
    exploration = db.get_exploration(exploration_id)

    if not exploration:
        console.print(f"[red]Exploration {exploration_id} not found.[/red]")
        sys.exit(1)

    # Metadata
    console.print(f"\n[bold cyan]Exploration #[/bold cyan][bold magenta]{exploration['id']}[/bold magenta]")
    console.print(f"[dim]Timestamp:[/dim] {exploration['timestamp']}")
    console.print(f"[dim]Prompt:[/dim] {exploration['prompt']}")
    console.print(f"[dim]Total Generations:[/dim] {exploration['total_generations']}")
    console.print(f"[dim]Successful:[/dim] [green]{exploration['successful']}[/green]")
    console.print(f"[dim]Failed:[/dim] [red]{exploration['failed']}[/red]")
    if exploration['supervisor_model']:
        console.print(f"[dim]Supervisor:[/dim] {exploration['supervisor_model']}")

    # Results by model
    console.print(f"\n[bold]Results:[/bold]")
    grouped: dict[str, list[dict]] = {}
    for r in exploration["results"]:
        key = f"{r['provider']}/{r['model']}"
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(r)

    for model, results in grouped.items():
        console.print(f"\n[bold cyan]{model}[/bold cyan]")
        for r in results:
            status = "[green]✓[/green]" if not r["error"] else "[red]✗[/red]"
            console.print(f"  {status} Thought {r['thought_index']}")
            if r["error"]:
                console.print(f"    [red]Error: {r['error']}[/red]")
            elif r["content"]:
                content_preview = r["content"][:100] + "..." if len(r["content"]) > 100 else r["content"]
                console.print(f"    [dim]{content_preview}[/dim]")
            if r["tokens_used"]:
                console.print(f"    [dim]Tokens: {r['tokens_used']}[/dim]")


@history.command("result")
@click.argument("exploration_id", type=int)
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
@click.option("--report", type=click.Choice(["supervisor", "text", "auto"]), default="auto",
              help="Which report to show: supervisor (markdown), text (txt), or auto (prefer supervisor).")
def history_result(exploration_id: int, db_path: str, report: str):
    """Show the result markdown file for an exploration."""
    db = ExplorationDatabase(db_path)
    exploration = db.get_exploration(exploration_id)

    if not exploration:
        console.print(f"[red]Exploration {exploration_id} not found.[/red]")
        sys.exit(1)

    # Get output directory from config
    output_dir = Path(exploration["config"]["output_dir"])
    timestamp = exploration["timestamp"].replace(":", "-").replace(".", "-")

    # Try to find the appropriate report file
    markdown_file = None
    if report in ("supervisor", "auto"):
        supervisor_file = output_dir / f"supervisor_report_{timestamp}.md"
        if supervisor_file.exists():
            markdown_file = supervisor_file

    if not markdown_file and report in ("text", "auto"):
        text_file = output_dir / f"exploration_{timestamp}.txt"
        if text_file.exists():
            markdown_file = text_file

    if not markdown_file:
        console.print(f"[yellow]No report file found for exploration {exploration_id}.[/yellow]")
        console.print(f"[dim]Searched in:[/dim] {output_dir}")
        sys.exit(1)

    # Read and display the markdown
    content = markdown_file.read_text(encoding="utf-8")

    # Display with a header
    console.print()
    console.print(Panel.fit(
        f"[bold cyan]Exploration #[/bold cyan][bold magenta]{exploration_id}[/bold magenta]\n"
        f"[dim]File:[/dim] {markdown_file.name}",
        title="Report",
    ))
    console.print()

    # Render markdown
    md = Markdown(content)
    console.print(md)


@history.command("search")
@click.argument("search_term", type=str)
@click.option("-n", "--limit", default=20, type=int, help="Maximum number of results.")
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
def history_search(search_term: str, limit: int, db_path: str):
    """Search explorations by prompt content."""
    db = ExplorationDatabase(db_path)
    results = db.search_by_prompt(search_term, limit)

    if not results:
        console.print(f"[yellow]No explorations matching '{search_term}' found.[/yellow]")
        return

    table = Table(title=f"Search Results for '{search_term}'")
    table.add_column("ID", style="cyan", width=6)
    table.add_column("Timestamp", style="magenta", width=20)
    table.add_column("Prompt", style="white", width=50)
    table.add_column("Success", justify="center", style="green")
    table.add_column("Failed", justify="center", style="red")

    for exp in results:
        prompt_short = exp["prompt"][:47] + "..." if len(exp["prompt"]) > 50 else exp["prompt"]
        table.add_row(
            str(exp["id"]),
            exp["timestamp"][:19],
            prompt_short,
            str(exp["successful"]),
            str(exp["failed"]),
        )

    console.print(table)


@history.command("stats")
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
def history_stats(db_path: str):
    """Show overall exploration statistics."""
    db = ExplorationDatabase(db_path)
    stats = db.get_stats()

    console.print("\n[bold]Exploration Statistics[/bold]\n")

    # Overall stats
    console.print(f"Total Explorations: [cyan]{stats['total_explorations']}[/cyan]")
    console.print(f"Total Generations: [cyan]{stats['total_generations']}[/cyan]")
    console.print(f"Successful: [green]{stats['total_successful']}[/green]")
    console.print(f"Failed: [red]{stats['total_failed']}[/red]")
    console.print(f"Success Rate: [cyan]{stats['success_rate']:.1f}%[/cyan]")

    # Top providers
    if stats["top_providers"]:
        console.print(f"\n[bold]Top Providers:[/bold]")
        for p in stats["top_providers"]:
            console.print(f"  {p['provider']}: [cyan]{p['count']}[/cyan]")

    # Top models
    if stats["top_models"]:
        console.print(f"\n[bold]Top Models:[/bold]")
        for m in stats["top_models"]:
            console.print(f"  {m['model']}: [cyan]{m['count']}[/cyan]")

    console.print()


@history.command("delete")
@click.argument("exploration_id", type=int)
@click.option("--db-path", default="explorations.db", help="Path to the database file.")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
def history_delete(exploration_id: int, db_path: str, yes: bool):
    """Delete an exploration from the database."""
    if not yes:
        if not click.confirm(f"Are you sure you want to delete exploration {exploration_id}?"):
            console.print("Cancelled.")
            return

    db = ExplorationDatabase(db_path)
    if db.delete_exploration(exploration_id):
        console.print(f"[green]Deleted exploration {exploration_id}.[/green]")
    else:
        console.print(f"[red]Exploration {exploration_id} not found.[/red]")


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
