"""Command line entry point for Pythia."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Literal, NoReturn

import typer

from pythia import __version__

app = typer.Typer(
    name="pythia",
    help="Self-hosted answers with sources you can check, and research that remembers.",
    no_args_is_help=True,
)
skill_app = typer.Typer(help="Inspect research skills.", no_args_is_help=True)
app.add_typer(skill_app, name="skill")

ConfigOption = Annotated[str, typer.Option("--config", help="Config file path")]
ModelOption = Annotated[str, typer.Option("--model", help="Override the LLM model")]
BackendOption = Annotated[
    Literal["", "ollama", "oci-genai", "muse"],
    typer.Option("--backend", help="Override the LLM backend"),
]
StreamOption = Annotated[
    bool, typer.Option("--stream", help="Stream NDJSON events instead of one JSON object")
]
RoundsOption = Annotated[
    int, typer.Option("--max-rounds", help="Override max research rounds (0 = use config)")
]


def _fail(message: str, code: int = 1) -> NoReturn:
    print(json.dumps({"error": message}), file=sys.stderr)
    raise typer.Exit(code)


def _text_or_stdin(text: str, what: str) -> str:
    text = text or ("" if sys.stdin.isatty() else sys.stdin.read().strip())
    if not text:
        _fail(f"No {what} provided. Pass it as an argument or pipe it via stdin.")
    return text


def _load_config(
    config: str,
    *,
    command: str = "",
    backend: str = "",
    model: str = "",
    auto_start: bool = False,
):
    """Load the project config with command line overrides. Returns ``(config, path)``."""
    from pythia.config import DEFAULT_CONFIG_NAME, load_config, resolve_config_path

    resolved = resolve_config_path(config)
    if resolved is not None:
        cfg = load_config(resolved)
        if backend:
            cfg.backend = backend
        if model:
            cfg.use_model(model)
        return cfg, str(resolved)

    if Path(config) != Path(DEFAULT_CONFIG_NAME):
        problem = f"Error: config file not found: {config}."
    elif "PYTHIA_CONFIG" in os.environ:
        problem = (
            f"Error: config file not found: {os.environ['PYTHIA_CONFIG']} (from PYTHIA_CONFIG)."
        )
    else:
        problem = "Error: no Pythia config found."

    guidance = "Use --config /abs/path/to/pythia.yaml or set PYTHIA_CONFIG."
    if command == "search":
        guidance += (
            " Auto-start also needs access to the project Docker assets; run from the project root"
            " or use --no-auto-start once an explicit config is set."
            if auto_start
            else " Launch from the project root or keep using --no-auto-start with an explicit config."
        )
    print(f"{problem} {guidance}", file=sys.stderr)
    raise typer.Exit(2)


def _version(show: bool) -> None:
    if show:
        print(f"pythia {__version__}")
        raise typer.Exit


@app.callback()
def main_options(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version")
    ] = False,
) -> None:
    pass


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Override the host from the config")] = "",
    port: Annotated[int, typer.Option(help="Override the port from the config")] = 0,
    config: ConfigOption = "pythia.yaml",
    backend: BackendOption = "",
    open_browser: Annotated[
        bool, typer.Option("--open", help="Open the web interface once it is up")
    ] = False,
) -> None:
    """Start the web interface and API."""
    import uvicorn

    from pythia.server.app import create_app

    cfg, _ = _load_config(config, backend=backend)
    host = host or cfg.server.host
    port = port or cfg.server.port
    if host in ("0.0.0.0", "::"):
        print(
            "Pythia has no login, so anyone who can reach this port can use it. It answers only to "
            f"these names: {', '.join(cfg.server.allowed_hosts)}. Set PYTHIA_SERVER_ALLOWED_HOSTS "
            "to add yours.",
            file=sys.stderr,
        )
    elif host not in cfg.server.allowed_hosts:
        cfg.server.allowed_hosts.append(host)

    url = f"http://{'localhost' if host in ('0.0.0.0', '::', '127.0.0.1') else host}:{port}"
    print(f"\n  Pythia {__version__}   {url}\n", file=sys.stderr)
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning")


@app.command()
def doctor(config: ConfigOption = "pythia.yaml", backend: BackendOption = "") -> None:
    """Check every service Pythia depends on, and say how to fix what is wrong."""
    from pythia.doctor import run_checks

    cfg, path = _load_config(config, backend=backend)
    raise typer.Exit(0 if asyncio.run(run_checks(cfg, path)) else 1)


@app.command()
def ask(
    text: Annotated[str, typer.Argument(help="Your question (reads stdin if omitted)")] = "",
    quick: Annotated[
        bool, typer.Option("--quick", help="Answer from search snippets, without reading pages")
    ] = False,
    fresh: Annotated[bool, typer.Option("--fresh", help="Ignore what Pythia remembers")] = False,
    config: ConfigOption = "pythia.yaml",
    model: ModelOption = "",
    backend: BackendOption = "",
) -> None:
    """Answer a question in the terminal, with sources."""
    from pythia.cli_runner import run_ask

    question = _text_or_stdin(text, "question")
    cfg, _ = _load_config(config, backend=backend, model=model)
    raise typer.Exit(0 if asyncio.run(run_ask(cfg, question, deep=not quick, fresh=fresh)) else 1)


@app.command("search")
def search_tui(
    config: ConfigOption = "pythia.yaml",
    model: ModelOption = "",
    backend: BackendOption = "",
    no_auto_start: Annotated[
        bool, typer.Option("--no-auto-start", help="Disable automatic service startup")
    ] = False,
    host: Annotated[str, typer.Option(help="Override API server host")] = "",
    port: Annotated[int, typer.Option(help="Override API server port")] = 0,
) -> None:
    """Launch the full-screen terminal interface, starting services as needed."""
    from pythia.tui.app import run_tui

    cfg, resolved = _load_config(
        config, command="search", backend=backend, model=model, auto_start=not no_auto_start
    )
    run_tui(
        cfg,
        auto_start=not no_auto_start,
        host=host or None,
        port=port or None,
        config_path=resolved,
    )


@app.command()
def query(
    text: Annotated[str, typer.Argument(help="Search query (reads stdin if omitted)")] = "",
    config: ConfigOption = "pythia.yaml",
    model: ModelOption = "",
    embed: Annotated[
        bool, typer.Option("--embed", help="Include query embedding in output")
    ] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Skip cache lookup/storage")] = False,
    deep: Annotated[bool, typer.Option("--deep", help="Scrape top URLs for full content")] = False,
    stream: StreamOption = False,
    backend: BackendOption = "",
) -> None:
    """Answer a question as JSON, for scripts."""
    from pythia.cli_runner import run_query

    question = _text_or_stdin(text, "query")
    cfg, _ = _load_config(config, backend=backend)
    asyncio.run(
        run_query(
            cfg,
            question,
            include_embedding=embed,
            use_cache=not no_cache,
            model_override=model or None,
            deep=deep,
            stream=stream,
        )
    )


@app.command()
def research(
    text: Annotated[str, typer.Argument(help="Research question (reads stdin if omitted)")] = "",
    config: ConfigOption = "pythia.yaml",
    model: ModelOption = "",
    stream: StreamOption = False,
    max_rounds: RoundsOption = 0,
    backend: BackendOption = "",
) -> None:
    """Research a question over several rounds and print a cited report as JSON."""
    from pythia.cli_runner import run_research

    question = _text_or_stdin(text, "research question")
    cfg, _ = _load_config(config, backend=backend)
    asyncio.run(
        run_research(
            cfg,
            question,
            model_override=model or None,
            stream=stream,
            max_rounds=max_rounds or None,
        )
    )


@app.command("research-continue")
def research_continue(
    slug: Annotated[str, typer.Argument(help="Research slug to continue")],
    focus: Annotated[str, typer.Option("--focus", "-f", help="Optional continuation focus")] = "",
    config: ConfigOption = "pythia.yaml",
    model: ModelOption = "",
    stream: StreamOption = False,
    max_rounds: RoundsOption = 0,
    backend: BackendOption = "",
) -> None:
    """Look for what a stored research session missed."""
    from pythia.cli_runner import run_continue_research

    cfg, _ = _load_config(config, backend=backend)
    asyncio.run(
        run_continue_research(
            cfg,
            slug,
            focus=focus or None,
            model_override=model or None,
            stream=stream,
            max_rounds=max_rounds or None,
        )
    )


@app.command("research-refine")
def research_refine(
    slug: Annotated[str, typer.Argument(help="Research slug to refine")],
    directive: Annotated[str, typer.Argument(help="What to dig into")],
    config: ConfigOption = "pythia.yaml",
    model: ModelOption = "",
    stream: StreamOption = False,
    max_rounds: RoundsOption = 0,
    backend: BackendOption = "",
) -> None:
    """Dig into one aspect of a stored research session."""
    from pythia.cli_runner import run_refine_research

    if not directive.strip():
        _fail("No refinement directive provided.")
    cfg, _ = _load_config(config, backend=backend)
    asyncio.run(
        run_refine_research(
            cfg,
            slug,
            directive=directive,
            model_override=model or None,
            stream=stream,
            max_rounds=max_rounds or None,
        )
    )


@app.command()
def embed(
    text: Annotated[str, typer.Argument(help="Text to embed (reads stdin if omitted)")] = "",
    file: Annotated[str, typer.Option("--file", help="JSONL file for batch embedding")] = "",
) -> None:
    """Print the 384-dimension embedding of a text as JSON."""
    from pythia.cli_runner import run_embed_batch, run_embed_single

    if not file:
        print(run_embed_single(_text_or_stdin(text, "text")))
        return

    path = Path(file)
    if not path.exists():
        _fail(f"File not found: {file}")
    texts = []
    for line in filter(None, map(str.strip, path.read_text().splitlines())):
        try:
            record = json.loads(line)
            texts.append(record.get("text", line) if isinstance(record, dict) else line)
        except json.JSONDecodeError:
            texts.append(line)
    for result in run_embed_batch(texts):
        print(result)


@skill_app.command("list")
def skill_list() -> None:
    """List research skills and the words that trigger them."""
    from pythia.paths import skills_dir
    from pythia.skills import SkillLoader

    for skill in SkillLoader(skills_dir()).list_skills():
        shown = ", ".join(t.strip() for t in skill.triggers[:3])
        more = f" (+{len(skill.triggers) - 3} more)" if len(skill.triggers) > 3 else ""
        print(f"  {skill.name:16s} {skill.description}\n  {'':16s} triggers: {shown}{more}\n")


@skill_app.command("show")
def skill_show(name: Annotated[str, typer.Argument(help="Skill name to inspect")]) -> None:
    """Print one skill as JSON."""
    from dataclasses import asdict

    from pythia.paths import skills_dir
    from pythia.skills import SkillLoader

    skill = SkillLoader(skills_dir()).get(name)
    if not skill:
        _fail(f"Skill not found: {name}")
    print(json.dumps(asdict(skill), indent=2))


@app.command()
def autoresearch(
    target: Annotated[
        str, typer.Argument(help="What to optimize (e.g. 'test speed', 'bundle size')")
    ] = "",
    benchmark: Annotated[
        str, typer.Option("--benchmark", "-b", help="Benchmark command to run")
    ] = "",
    metric: Annotated[str, typer.Option("--metric", "-m", help="Metric name to track")] = "",
    direction: Annotated[
        Literal["higher", "lower"],
        typer.Option("--direction", "-d", help="Whether higher or lower is better"),
    ] = "higher",
    max_iterations: Annotated[
        int, typer.Option("--max-iterations", "-n", help="Max optimization iterations")
    ] = 10,
    files: Annotated[
        list[str] | None,
        typer.Option("--file", "-f", help="Editable file in scope. Repeat for more."),
    ] = None,
    config: ConfigOption = "pythia.yaml",
    model: ModelOption = "",
    stream: StreamOption = False,
    backend: BackendOption = "",
) -> None:
    """Let the LLM edit files in a loop, keeping only changes that improve a benchmark."""
    from pythia.cli_runner import run_autoresearch

    if not target:
        _fail("No optimization target provided. Pass it as an argument.")
    if not benchmark:
        _fail("No benchmark command provided. Use --benchmark.")
    if not metric:
        _fail("No metric name provided. Use --metric.")

    cfg, _ = _load_config(config, backend=backend, model=model)
    asyncio.run(
        run_autoresearch(
            cfg,
            target=target,
            benchmark_cmd=benchmark,
            metric_name=metric,
            metric_direction=direction,
            max_iterations=max_iterations,
            files_in_scope=files or [],
            model_override=model or None,
            stream=stream,
        )
    )


def main() -> None:
    app()
