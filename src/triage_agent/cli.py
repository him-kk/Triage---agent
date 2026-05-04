"""
Command-line interface for the triage agent.

Supports:
- Batch mode (process CSV file)
- Streaming mode (process single tickets via stdin)
- Dry run mode
- Evaluation mode
- Corpus building
"""

import csv
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich.text import Text

from .config_loader import get_config, load_config
from .models import TicketInput, TriageResult
from .pipeline import TriagePipeline
from .retrieval import CorpusManager, load_support_corpus
from .eval import Evaluator


console = Console()


def print_banner():
    """Print application banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║          Multi-Domain Support Triage Agent v1.0              ║
║                                                               ║
║   HackerRank | Claude | Visa                                 ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
    """
    console.print(Panel(banner, style="bold cyan", expand=False))


def load_tickets_from_csv(filepath: str) -> List[TicketInput]:
    """Load tickets from CSV file.
    
    Args:
        filepath: Path to CSV file.
        
    Returns:
        List of TicketInput objects.
    """
    df = pd.read_csv(filepath)
    tickets = []
    
    for idx, row in df.iterrows():
        ticket = TicketInput(
            issue=str(row.get("issue", "")),
            subject=str(row.get("subject", "")) if pd.notna(row.get("subject")) else None,
            company=str(row.get("company", "")) if pd.notna(row.get("company")) else None,
        )
        tickets.append(ticket)
    
    return tickets


def save_results(results: List[TriageResult], output_path: str):
    """Save results to CSV.
    
    Args:
        results: List of triage results.
        output_path: Output file path.
    """
    output_data = []
    for r in results:
        output_data.append({
            "status": r.status.value,
            "product_area": r.product_area,
            "response": r.response,
            "justification": r.justification,
            "request_type": r.request_type.value,
            "confidence": r.confidence.overall,
            "risk_score": r.risk.score,
            "review_flag": r.review_flag,
            "escalation_reason": r.escalation_reason_code or "",
            "processing_time_ms": round(r.processing_time_ms, 2),
        })
    
    df = pd.DataFrame(output_data)
    df.to_csv(output_path, index=False)
    console.print(f"[green]Results saved to {output_path}[/green]")


def save_detailed_results(results: List[TriageResult], output_path: str):
    """Save detailed results with audit trail to JSON.
    
    Args:
        results: List of triage results.
        output_path: Output file path.
    """
    output_data = []
    for r in results:
        entry = {
            "status": r.status.value,
            "product_area": r.product_area,
            "response": r.response,
            "justification": r.justification,
            "request_type": r.request_type.value,
            "confidence": {
                "overall": r.confidence.overall,
                "retrieval": r.confidence.retrieval_score,
                "intent": r.confidence.intent_clarity,
                "coverage": r.confidence.corpus_coverage,
                "risk": r.confidence.risk_clarity,
                "needs_review": r.confidence.needs_review,
            },
            "risk": {
                "score": r.risk.score,
                "level": r.risk.level.value,
                "should_escalate": r.risk.should_escalate,
                "signals": [
                    {"type": s.signal_type, "weight": s.weight, "description": s.description}
                    for s in r.risk.signals
                ],
            },
            "citations": r.citations,
            "retrieved_chunks": [
                {"source": c.source, "score": c.score, "company": c.company}
                for c in r.retrieved_chunks
            ],
            "review_flag": r.review_flag,
            "escalation_reason_code": r.escalation_reason_code,
            "processing_time_ms": round(r.processing_time_ms, 2),
            "audit_trail": [
                {
                    "stage": a.stage.value,
                    "duration_ms": round(a.duration_ms, 2),
                    "outputs": a.outputs,
                }
                for a in r.audit_trail
            ],
        }
        output_data.append(entry)
    
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    console.print(f"[green]Detailed results saved to {output_path}[/green]")


def display_result(result: TriageResult, idx: int):
    """Display a single result in a formatted panel."""
    # Status color
    status_color = "green" if result.status.value == "replied" else "red"
    
    table = Table(show_header=False, box=None)
    table.add_column("Field", style="bold cyan", width=20)
    table.add_column("Value")
    
    table.add_row("Status", Text(result.status.value.upper(), style=f"bold {status_color}"))
    table.add_row("Product Area", result.product_area)
    table.add_row("Request Type", result.request_type.value)
    table.add_row("Confidence", f"{result.confidence.overall:.3f}")
    table.add_row("Risk Score", f"{result.risk.score} ({result.risk.level.value})")
    table.add_row("Review Flag", "Yes" if result.review_flag else "No")
    if result.escalation_reason_code:
        table.add_row("Escalation Reason", result.escalation_reason_code)
    table.add_row("Processing Time", f"{result.processing_time_ms:.1f}ms")
    
    console.print(Panel(table, title=f"Ticket #{idx + 1}", border_style=status_color))
    
    # Show response
    console.print("[bold]Response:[/bold]")
    console.print(Panel(result.response, style="white", expand=False))
    
    # Show justification
    console.print("[bold]Justification:[/bold]")
    console.print(Panel(result.justification, style="dim", expand=False))
    console.print()


def run_batch(
    input_path: str,
    output_path: str,
    corpus_dir: str,
    config_path: Optional[str] = None,
    detailed_output: Optional[str] = None,
    dry_run: bool = False,
    display: bool = False,
):
    """Run batch processing on a CSV file.
    
    Args:
        input_path: Path to input CSV.
        output_path: Path to output CSV.
        corpus_dir: Path to corpus directory.
        config_path: Optional config file path.
        detailed_output: Optional path for detailed JSON output.
        dry_run: If True, don't make API calls (simulated).
        display: If True, display results in terminal.
    """
    print_banner()
    
    # Load config
    config = load_config(config_path)
    
    console.print(f"[blue]Loading tickets from {input_path}...[/blue]")
    tickets = load_tickets_from_csv(input_path)
    console.print(f"[green]Loaded {len(tickets)} tickets[/green]")
    
    # Load corpus
    console.print(f"[blue]Loading support corpus from {corpus_dir}...[/blue]")
    corpus = load_support_corpus(corpus_dir)
    
    if dry_run:
        console.print("[yellow]DRY RUN MODE - No API calls will be made[/yellow]")
    
    # Initialize pipeline
    console.print("[blue]Initializing triage pipeline...[/blue]")
    pipeline = TriagePipeline(corpus_manager=corpus, config=config)
    
    # Build index if corpus exists
    if corpus.chunks:
        console.print("[blue]Building search index...[/blue]")
        pipeline.retriever.build_index()
    
    # Process tickets
    results = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Processing tickets...", total=len(tickets))
        
        for idx, ticket in enumerate(tickets):
            result = pipeline.process(ticket, ticket_id=str(idx))
            results.append(result)
            progress.advance(task)
            
            if display:
                display_result(result, idx)
    
    # Save results
    save_results(results, output_path)
    if detailed_output:
        save_detailed_results(results, detailed_output)
    
    # Print summary
    print_summary(results)


def run_streaming(
    corpus_dir: str,
    config_path: Optional[str] = None,
):
    """Run in streaming mode - interactive ticket processing.
    
    Args:
        corpus_dir: Path to corpus directory.
        config_path: Optional config file path.
    """
    print_banner()
    
    config = load_config(config_path)
    
    console.print("[blue]Loading support corpus...[/blue]")
    corpus = load_support_corpus(corpus_dir)
    
    console.print("[blue]Initializing triage pipeline...[/blue]")
    pipeline = TriagePipeline(corpus_manager=corpus, config=config)
    
    if corpus.chunks:
        pipeline.retriever.build_index()
    
    console.print("\n[bold green]Streaming mode activated. Enter tickets (blank line to submit, 'quit' to exit):[/bold green]\n")
    
    while True:
        # Collect ticket fields
        console.print("[bold cyan]Subject (optional, press Enter to skip):[/bold cyan]")
        subject = console.input().strip()
        
        if subject.lower() == "quit":
            break
        
        console.print("[bold cyan]Issue description:[/bold cyan]")
        lines = []
        while True:
            line = console.input()
            if line.strip() == "":
                break
            lines.append(line)
        
        issue = "\n".join(lines)
        
        if issue.lower() == "quit":
            break
        
        if not issue.strip():
            console.print("[yellow]Empty ticket, skipping...[/yellow]")
            continue
        
        console.print("[bold cyan]Company (HackerRank/Claude/Visa/blank to auto-detect):[/bold cyan]")
        company = console.input().strip()
        if company == "":
            company = None
        
        # Create ticket
        ticket = TicketInput(
            issue=issue,
            subject=subject if subject else None,
            company=company,
        )
        
        # Process
        console.print("[blue]Processing...[/blue]")
        result = pipeline.process(ticket)
        
        display_result(result, 0)


def run_evaluation(
    sample_path: str,
    output_path: str,
    corpus_dir: str,
    config_path: Optional[str] = None,
):
    """Run evaluation against sample data.
    
    Args:
        sample_path: Path to sample CSV with expected outputs.
        output_path: Path to save evaluation results.
        corpus_dir: Path to corpus directory.
        config_path: Optional config file path.
    """
    print_banner()
    
    config = load_config(config_path)
    
    console.print(f"[blue]Loading sample data from {sample_path}...[/blue]")
    
    # Load sample with expected outputs
    df = pd.read_csv(sample_path)
    
    # Load corpus
    console.print(f"[blue]Loading support corpus...[/blue]")
    corpus = load_support_corpus(corpus_dir)
    
    # Initialize pipeline
    pipeline = TriagePipeline(corpus_manager=corpus, config=config)
    if corpus.chunks:
        pipeline.retriever.build_index()
    
    # Run evaluator
    evaluator = Evaluator(pipeline)
    metrics = evaluator.evaluate_dataframe(df)
    
    # Display results
    console.print("\n[bold]Evaluation Results:[/bold]")
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    
    table.add_row("Accuracy", f"{metrics.accuracy:.3f}")
    table.add_row("Precision", f"{metrics.precision:.3f}")
    table.add_row("Recall", f"{metrics.recall:.3f}")
    table.add_row("F1 Score", f"{metrics.f1_score:.3f}")
    table.add_row("Avg Confidence", f"{metrics.avg_confidence:.3f}")
    table.add_row("Escalation Rate", f"{metrics.escalation_rate:.3f}")
    
    console.print(table)
    
    # Per-company breakdown
    if metrics.per_company:
        console.print("\n[bold]Per-Company Breakdown:[/bold]")
        
        co_table = Table(show_header=True, header_style="bold magenta")
        co_table.add_column("Company", style="cyan")
        co_table.add_column("Accuracy")
        co_table.add_column("Precision")
        co_table.add_column("Recall")
        co_table.add_column("F1")
        
        for company, scores in metrics.per_company.items():
            co_table.add_row(
                company,
                f"{scores.get('accuracy', 0):.3f}",
                f"{scores.get('precision', 0):.3f}",
                f"{scores.get('recall', 0):.3f}",
                f"{scores.get('f1', 0):.3f}",
            )
        
        console.print(co_table)
    
    # Save results
    results = {
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1_score": metrics.f1_score,
        "avg_confidence": metrics.avg_confidence,
        "escalation_rate": metrics.escalation_rate,
        "per_company": metrics.per_company,
        "confusion_matrix": metrics.confusion_matrix,
    }
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    console.print(f"\n[green]Evaluation results saved to {output_path}[/green]")


def print_summary(results: List[TriageResult]):
    """Print processing summary."""
    total = len(results)
    replied = sum(1 for r in results if r.status.value == "replied")
    escalated = sum(1 for r in results if r.status.value == "escalated")
    review_flagged = sum(1 for r in results if r.review_flag)
    avg_time = sum(r.processing_time_ms for r in results) / total if total else 0
    avg_confidence = sum(r.confidence.overall for r in results) / total if total else 0
    
    console.print("\n[bold]Processing Summary:[/bold]")
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    
    table.add_row("Total Tickets", str(total))
    table.add_row("Replied", f"[green]{replied}[/green]")
    table.add_row("Escalated", f"[red]{escalated}[/red]")
    table.add_row("Review Flagged", f"[yellow]{review_flagged}[/yellow]")
    table.add_row("Avg Processing Time", f"{avg_time:.1f}ms")
    table.add_row("Avg Confidence", f"{avg_confidence:.3f}")
    
    console.print(table)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Multi-Domain Support Triage Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Batch mode
  python -m triage_agent batch -i tickets.csv -o results.csv -c ./corpus
  
  # Streaming mode
  python -m triage_agent stream -c ./corpus
  
  # Evaluation mode
  python -m triage_agent eval -i sample.csv -o eval.json -c ./corpus
  
  # With config override
  python -m triage_agent batch -i tickets.csv -o results.csv -c ./corpus --config my_config.yaml
        """,
    )
    
    parser.add_argument("--config", "-C", help="Path to config file")
    parser.add_argument("--corpus", "-c", default="./corpus", help="Path to corpus directory")
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Batch command
    batch_parser = subparsers.add_parser("batch", help="Process tickets from CSV")
    batch_parser.add_argument("--input", "-i", required=True, help="Input CSV file")
    batch_parser.add_argument("--output", "-o", required=True, help="Output CSV file")
    batch_parser.add_argument("--detailed", "-d", help="Detailed JSON output path")
    batch_parser.add_argument("--dry-run", action="store_true", help="Dry run mode")
    batch_parser.add_argument("--display", action="store_true", help="Display results")
    
    # Streaming command
    stream_parser = subparsers.add_parser("stream", help="Interactive streaming mode")
    
    # Eval command
    eval_parser = subparsers.add_parser("eval", help="Evaluate against sample data")
    eval_parser.add_argument("--input", "-i", required=True, help="Sample CSV with expected outputs")
    eval_parser.add_argument("--output", "-o", required=True, help="Evaluation output JSON")
    
    # Build corpus command
    corpus_parser = subparsers.add_parser("build-corpus", help="Build support corpus from URLs")
    
    args = parser.parse_args()
    
    if args.command == "batch":
        run_batch(
            input_path=args.input,
            output_path=args.output,
            corpus_dir=args.corpus,
            config_path=args.config,
            detailed_output=args.detailed,
            dry_run=args.dry_run,
            display=args.display,
        )
    elif args.command == "stream":
        run_streaming(
            corpus_dir=args.corpus,
            config_path=args.config,
        )
    elif args.command == "eval":
        run_evaluation(
            sample_path=args.input,
            output_path=args.output,
            corpus_dir=args.corpus,
            config_path=args.config,
        )
    elif args.command == "build-corpus":
        console.print("[yellow]Corpus building from URLs requires additional setup.[/yellow]")
        console.print("[blue]Please manually add support documents to the corpus directory:[/blue]")
        console.print(f"  {args.corpus}/")
        console.print("    hackerrank/*.txt")
        console.print("    claude/*.txt")
        console.print("    visa/*.txt")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
