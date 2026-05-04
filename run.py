#!/usr/bin/env python3
"""
Main runner script for the Multi-Domain Support Triage Agent.

Usage:
    # Process support_tickets.csv
    python run.py

    # Process a different file
    python run.py --input my_tickets.csv --output my_results.csv

    # With detailed JSON output
    python run.py --detailed detailed_output.json

    # Show results in terminal
    python run.py --display
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from triage_agent.corpus_builder import CorpusBuilder
from triage_agent.models import TicketInput
from triage_agent.pipeline import TriagePipeline
from triage_agent.retrieval import load_support_corpus
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Domain Support Triage Agent - Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run.py                                    # Process default support_tickets.csv
    python run.py --input tickets.csv --output res.csv   # Custom files
    python run.py --display                          # Show results in terminal
    python run.py --detailed audit.json              # Save detailed JSON with audit trail
        """,
    )
    
    parser.add_argument("--input", "-i", default="data/support_tickets.csv",
                        help="Input CSV file (default: data/support_tickets.csv)")
    parser.add_argument("--output", "-o", default="output/triage_results.csv",
                        help="Output CSV file (default: output/triage_results.csv)")
    parser.add_argument("--corpus", "-c", default="corpus",
                        help="Corpus directory (default: corpus)")
    parser.add_argument("--detailed", "-d", default=None,
                        help="Save detailed results with audit trail to JSON")
    parser.add_argument("--display", action="store_true",
                        help="Display results in terminal")
    parser.add_argument("--build-corpus", action="store_true",
                        help="Build default corpus before processing")
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Build corpus if needed
    corpus_dir = Path(args.corpus)
    if args.build_corpus or not corpus_dir.exists() or not any(corpus_dir.iterdir()):
        print("Building default support corpus...")
        builder = CorpusBuilder(output_dir=str(corpus_dir))
        builder.build_default_corpus()
    
    # Load corpus
    print(f"Loading corpus from {corpus_dir}...")
    corpus = load_support_corpus(str(corpus_dir))
    stats = corpus.get_stats()
    print(f"  Loaded: {stats['total_chunks']} chunks across {len(stats['by_company'])} companies")
    
    # Initialize pipeline
    print("Initializing triage pipeline...")
    pipeline = TriagePipeline(corpus_manager=corpus)
    if pipeline.retriever:
        pipeline.retriever.build_index()
    
    # Check if input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        print("Please provide a valid CSV file with 'issue', 'subject', and 'company' columns.")
        sys.exit(1)
    
    # Load tickets
    print(f"Loading tickets from {input_path}...")
    df = pd.read_csv(input_path)
    df.columns = df.columns.str.lower()  # ← add this line
    print(f"  Loaded {len(df)} tickets")
    
    # Process tickets
    print("Processing tickets...")
    results = []
    
    for idx, row in df.iterrows():
        ticket = TicketInput(
            issue=str(row.get("issue", "")),
            subject=str(row.get("subject", "")) if pd.notna(row.get("subject")) else None,
            company=str(row.get("company", "")) if pd.notna(row.get("company")) else None,
        )
        
        result = pipeline.process(ticket, ticket_id=str(idx))
        results.append(result)
        
        if args.display:
            status_icon = "REPLIED" if result.status.value == "replied" else "ESCALATED"
            print(f"\n[{idx+1}/{len(df)}] {status_icon} | {result.product_area} | "
                  f"confidence={result.confidence.overall:.2f} | risk={result.risk.score}")
            if result.escalation_reason_code:
                print(f"  Reason: {result.escalation_reason_code}")
            print(f"  Response: {result.response[:120]}...")
    
    # Save results
    print(f"\nSaving results to {args.output}...")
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
    
    output_df = pd.DataFrame(output_data)
    output_df.to_csv(args.output, index=False)
    print(f"  Saved {len(output_df)} results")
    
    # Save detailed results if requested
    if args.detailed:
        print(f"Saving detailed results to {args.detailed}...")
        detailed_data = []
        for r in results:
            entry = {
                "ticket_id": r.ticket_id,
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
                    {"source": c.source, "score": c.score, "company": c.company, "text": c.text[:200]}
                    for c in r.retrieved_chunks
                ],
                "review_flag": r.review_flag,
                "escalation_reason_code": r.escalation_reason_code,
                "processing_time_ms": round(r.processing_time_ms, 2),
                "audit_trail": [
                    {
                        "stage": a.stage.value,
                        "duration_ms": round(a.duration_ms, 2),
                    }
                    for a in r.audit_trail
                ],
            }
            detailed_data.append(entry)
        
        import json
        with open(args.detailed, "w") as f:
            json.dump(detailed_data, f, indent=2)
        print(f"  Saved detailed audit trail")
    
    # Print summary
    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)
    
    total = len(results)
    replied = sum(1 for r in results if r.status.value == "replied")
    escalated = sum(1 for r in results if r.status.value == "escalated")
    review_flagged = sum(1 for r in results if r.review_flag)
    avg_time = sum(r.processing_time_ms for r in results) / total if total else 0
    avg_conf = sum(r.confidence.overall for r in results) / total if total else 0
    
    print(f"  Total tickets:      {total}")
    print(f"  Replied:            {replied} ({replied/total*100:.1f}%)")
    print(f"  Escalated:          {escalated} ({escalated/total*100:.1f}%)")
    print(f"  Review flagged:     {review_flagged}")
    print(f"  Avg process time:   {avg_time:.1f}ms")
    print(f"  Avg confidence:     {avg_conf:.3f}")
    
    # Per-company breakdown
    company_stats = {}
    for r in results:
        company = r.original_input.company or "auto-detected"
        if company not in company_stats:
            company_stats[company] = {"total": 0, "replied": 0, "escalated": 0}
        company_stats[company]["total"] += 1
        if r.status.value == "replied":
            company_stats[company]["replied"] += 1
        else:
            company_stats[company]["escalated"] += 1
    
    print("\n  Per-Company Breakdown:")
    for company, stats in sorted(company_stats.items()):
        print(f"    {company:15s}: {stats['replied']} replied, {stats['escalated']} escalated")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
