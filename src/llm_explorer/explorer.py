"""Core exploration logic for generating multiple thoughts from LLMs."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .database import ExplorationDatabase
from .providers import BaseProvider, get_provider, GenerationResult


@dataclass
class ExplorationConfig:
    """Configuration for an exploration session."""
    num_thoughts: int = 3
    temperature: float = 1.0
    max_tokens: Optional[int] = None
    output_dir: str = "outputs"
    parallel_workers: int = 1
    enable_search: bool = False  # Enable web search tool
    supervisor_model: Optional[str] = None  # Supervisor model for aggregation (e.g., "openai:gpt-5.2")
    db_path: str = "explorations.db"  # Path to SQLite database for tracking explorations

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExplorationRequest:
    """A single request to a provider/model."""
    provider_name: str
    model: Optional[str] = None
    thinking_level: Optional[str] = None  # "low", "medium", "high", or None


@dataclass
class ExplorationResult:
    """Result of an exploration session."""
    timestamp: str
    prompt: str
    config: ExplorationConfig
    results: list[GenerationResult]

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "prompt": self.prompt,
            "config": self.config.to_dict(),
            "results": [
                {
                    "provider": r.provider,
                    "model": r.model,
                    "content": r.content,
                    "thought_index": r.thought_index,
                    "thinking_level": r.thinking_level,
                    "error": r.error,
                    "tokens_used": r.tokens_used,
                }
                for r in self.results
            ],
            "total_generations": len(self.results),
            "successful": sum(1 for r in self.results if not r.error),
            "failed": sum(1 for r in self.results if r.error),
        }


class Explorer:
    """Main explorer class for running exploration sessions."""

    def __init__(self, config: ExplorationConfig, console: Optional[Console] = None):
        """Initialize the explorer.

        Args:
            config: Configuration for the exploration session.
            console: Rich console for output. If None, creates a new one.
        """
        self.config = config
        self.console = console or Console()

    def explore(
        self,
        prompt: str,
        requests: list[ExplorationRequest],
        progress_callback: Optional[Callable[[int, int, GenerationResult], None]] = None,
    ) -> ExplorationResult:
        """Run an exploration session.

        Args:
            prompt: The prompt to explore.
            requests: List of provider/model requests to execute.
            progress_callback: Optional callback for progress updates.

        Returns:
            ExplorationResult containing all generated thoughts.
        """
        timestamp = datetime.now().isoformat()

        # Build list of all tasks to execute
        tasks = []
        for req in requests:
            for i in range(self.config.num_thoughts):
                tasks.append((req, i + 1))

        total_generations = len(tasks)

        # Sequential execution
        if self.config.parallel_workers <= 1:
            return self._explore_sequential(prompt, requests, tasks, total_generations, timestamp, progress_callback)

        # Parallel execution
        return self._explore_parallel(prompt, tasks, total_generations, timestamp, progress_callback)

    def _explore_sequential(
        self,
        prompt: str,
        requests: list[ExplorationRequest],
        tasks: list,
        total_generations: int,
        timestamp: str,
        progress_callback: Optional[Callable[[int, int, GenerationResult], None]],
    ) -> ExplorationResult:
        """Run exploration sequentially."""
        all_results: list[GenerationResult] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self.console,
        ) as progress:
            task = progress.add_task(
                f"Exploring with {total_generations} generations...",
                total=total_generations,
            )

            # Group by request for display purposes
            for req in requests:
                provider = get_provider(req.provider_name)

                for i in range(self.config.num_thoughts):
                    progress.update(task, description=f"Generating thought {i+1}/{self.config.num_thoughts} with {req.provider_name}...")

                    result = provider.generate(
                        prompt=prompt,
                        model=req.model,
                        temperature=self.config.temperature,
                        max_tokens=self.config.max_tokens,
                        thinking_level=req.thinking_level,
                        enable_search=self.config.enable_search,
                    )
                    result.thought_index = i + 1

                    all_results.append(result)

                    if progress_callback:
                        progress_callback(len(all_results), total_generations, result)

                    progress.update(task, advance=1)

        return ExplorationResult(
            timestamp=timestamp,
            prompt=prompt,
            config=self.config,
            results=all_results,
        )

    def _explore_parallel(
        self,
        prompt: str,
        tasks: list,
        total_generations: int,
        timestamp: str,
        progress_callback: Optional[Callable[[int, int, GenerationResult], None]],
    ) -> ExplorationResult:
        """Run exploration in parallel using thread pool."""
        all_results: list[GenerationResult] = []
        results_lock = os.environ.get("EXPLORER_LOCK")  # For thread safety if needed

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self.console,
        ) as progress:
            task = progress.add_task(
                f"Exploring with {total_generations} generations (parallel: {self.config.parallel_workers} workers)...",
                total=total_generations,
            )

            def generate_single(req_task: tuple) -> GenerationResult:
                """Generate a single thought."""
                req, thought_idx = req_task
                provider = get_provider(req.provider_name)

                result = provider.generate(
                    prompt=prompt,
                    model=req.model,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    thinking_level=req.thinking_level,
                    enable_search=self.config.enable_search,
                )
                result.thought_index = thought_idx
                return result

            with ThreadPoolExecutor(max_workers=self.config.parallel_workers) as executor:
                # Submit all tasks
                future_to_task = {executor.submit(generate_single, task): task for task in tasks}

                # Collect results as they complete
                for future in as_completed(future_to_task):
                    result = future.result()
                    all_results.append(result)

                    if progress_callback:
                        progress_callback(len(all_results), total_generations, result)

                    progress.update(
                        task,
                        advance=1,
                        description=f"Completed {len(all_results)}/{total_generations} generations...",
                    )

        return ExplorationResult(
            timestamp=timestamp,
            prompt=prompt,
            config=self.config,
            results=all_results,
        )

    def save_result(self, result: ExplorationResult, filename: Optional[str] = None) -> Path:
        """Save exploration result to a file.

        Args:
            result: The exploration result to save.
            filename: Optional filename. If None, generates one based on timestamp.

        Returns:
            Path to the saved file.
        """
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            # Generate filename from timestamp
            safe_timestamp = result.timestamp.replace(":", "-").replace(".", "-")
            filename = f"exploration_{safe_timestamp}.json"

        filepath = output_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

        self.console.print(f"[green]Results saved to:[/green] {filepath}")
        return filepath

    def save_text_report(self, result: ExplorationResult, filename: Optional[str] = None) -> Path:
        """Save a human-readable text report.

        Args:
            result: The exploration result to save.
            filename: Optional filename. If None, generates one based on timestamp.

        Returns:
            Path to the saved file.
        """
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            safe_timestamp = result.timestamp.replace(":", "-").replace(".", "-")
            filename = f"exploration_{safe_timestamp}.txt"

        filepath = output_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("LLM EXPLORATION REPORT\n")
            f.write("=" * 80 + "\n\n")

            # Metadata section
            f.write("METADATA\n")
            f.write("-" * 80 + "\n")
            f.write(f"Timestamp: {result.timestamp}\n")
            f.write(f"Prompt: {result.prompt}\n")
            f.write(f"Temperature: {result.config.temperature}\n")
            if result.config.max_tokens:
                f.write(f"Max Tokens: {result.config.max_tokens}\n")
            f.write(f"Thoughts per Model: {result.config.num_thoughts}\n")
            f.write(f"Total Generations: {result.to_dict()['total_generations']}\n")
            f.write(f"Successful: {result.to_dict()['successful']}\n")
            f.write(f"Failed: {result.to_dict()['failed']}\n")

            # Build unique model list with metadata
            model_metadata: dict[str, dict] = {}
            for r in result.results:
                key = f"{r.provider}/{r.model}"
                if key not in model_metadata:
                    model_metadata[key] = {
                        "provider": r.provider,
                        "model": r.model,
                        "thinking_level": "N/A",
                        "thought_count": 0,
                    }
                # Update thinking level from result if available
                if r.thinking_level:
                    model_metadata[key]["thinking_level"] = r.thinking_level
                model_metadata[key]["thought_count"] += 1

            f.write("\nModels Used:\n")
            for key, meta in model_metadata.items():
                thinking_str = f", thinking_level={meta['thinking_level']}" if meta['thinking_level'] != "N/A" else ""
                f.write(f"  - {key}{thinking_str} ({meta['thought_count']} thoughts)\n")

            f.write("\n" + "=" * 80 + "\n\n")

            # Group results by provider/model
            grouped: dict[str, list[GenerationResult]] = {}
            for r in result.results:
                key = f"{r.provider}/{r.model}"
                if key not in grouped:
                    grouped[key] = []
                grouped[key].append(r)

            for key, thoughts in grouped.items():
                f.write(f"\n{'-' * 80}\n")
                f.write(f"MODEL: {key}\n")
                f.write(f"{'-' * 80}\n\n")

                for thought in thoughts:
                    f.write(f"--- Thought {thought.thought_index} ---\n")
                    if thought.error:
                        f.write(f"[ERROR]: {thought.error}\n")
                    else:
                        f.write(f"{thought.content}\n")
                        if thought.tokens_used:
                            f.write(f"\n(Tokens used: {thought.tokens_used})")
                    f.write("\n\n")

        self.console.print(f"[green]Report saved to:[/green] {filepath}")
        return filepath

    def save_to_database(self, result: ExplorationResult) -> int:
        """Save exploration result to the database.

        Args:
            result: The exploration result to save.

        Returns:
            The ID of the inserted exploration record.
        """
        db = ExplorationDatabase(self.config.db_path)
        exploration_id = db.save_exploration(
            timestamp=result.timestamp,
            prompt=result.prompt,
            config=result.config.to_dict(),
            results=[r.to_dict() for r in result.results],
            total_generations=len(result.results),
            successful=sum(1 for r in result.results if not r.error),
            failed=sum(1 for r in result.results if r.error),
            supervisor_model=result.config.supervisor_model,
        )
        self.console.print(f"[green]Saved to database:[/green] exploration_id={exploration_id}")
        return exploration_id

    def generate_supervisor_report(self, result: ExplorationResult) -> Optional[GenerationResult]:
        """Generate a comprehensive aggregation report using a supervisor LLM.

        Args:
            result: The exploration result containing all thoughts to aggregate.

        Returns:
            GenerationResult containing the supervisor's aggregated report, or None if no supervisor is configured.
        """
        if not self.config.supervisor_model:
            return None

        # Parse supervisor model (format: "provider:model" or "provider")
        parts = self.config.supervisor_model.split(":")
        provider_name = parts[0].lower()
        model = parts[1] if len(parts) > 1 else None

        # Build aggregation prompt
        aggregation_prompt = self._build_aggregation_prompt(result)

        self.console.print(f"[cyan]Generating supervisor report using {provider_name}/{model or 'default model'}...[/cyan]")

        try:
            provider = get_provider(provider_name)
            supervisor_result = provider.generate(
                prompt=aggregation_prompt,
                model=model,
                temperature=0.7,  # Slightly lower temperature for more focused aggregation
                max_tokens=None,  # Use provider's default maximum
                thinking_level=None,
                enable_search=False,  # Supervisor doesn't need search for aggregation
            )

            # Add metadata for identification
            supervisor_result.provider = f"{provider_name} (supervisor)"
            supervisor_result.model = model or provider.default_model
            supervisor_result.thought_index = 0

            return supervisor_result
        except Exception as e:
            self.console.print(f"[red]Error generating supervisor report:[/red] {e}")
            return None

    def _build_aggregation_prompt(self, result: ExplorationResult) -> str:
        """Build the aggregation prompt for the supervisor LLM."""
        # Build a summary of all thoughts
        thoughts_summary = []

        # Group by provider/model
        grouped: dict[str, list[GenerationResult]] = {}
        for r in result.results:
            if r.error:
                continue  # Skip errored results
            key = f"{r.provider}/{r.model}"
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(r)

        for key, thoughts in grouped.items():
            thoughts_summary.append(f"\n## {key} ({len(thoughts)} thoughts)")
            for i, thought in enumerate(thoughts, 1):
                thoughts_summary.append(f"\n### Thought {i}\n{thought.content}\n")

        prompt = f"""You are a research supervisor tasked with synthesizing insights from multiple AI models.

# Original Prompt
{result.prompt}

# Thoughts from Different Models
Below are {len(result.results)} thoughts from {len(grouped)} different AI models:

{''.join(thoughts_summary)}

# Your Task
Please provide a comprehensive synthesis report in **well-organized Markdown format** that includes:

1. **Executive Summary** - A concise overview of the key insights (2-3 paragraphs)

2. **Common Themes** - Identify recurring patterns and ideas across different models (use bullet points)

3. **Unique Perspectives** - Highlight distinctive insights from specific models (use sub-headings per model)

4. **Synthesis** - Integrate the diverse viewpoints into a coherent understanding

5. **Conclusions and Recommendations** - Based on the aggregated insights, what are the key takeaways and recommendations?

## Formatting Requirements

- Use proper Markdown headings (## for main sections, ### for subsections)
- Use bullet points for lists
- Use bold text for emphasis
- Use blockquotes (>) for important insights
- Use horizontal rules (---) to separate major sections
- Use tables where appropriate for comparisons

Please structure your report clearly with headings and bullet points where appropriate. Be thorough but concise.

**Output the final report in Markdown format only, with no additional commentary.**
"""
        return prompt
