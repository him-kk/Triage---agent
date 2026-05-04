#!/usr/bin/env python3
"""
Verification script for the Multi-Domain Support Triage Agent.

Checks that all components are properly installed and functioning.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def check_imports():
    """Verify all modules can be imported."""
    print("Checking imports...")
    modules = [
        "triage_agent.models",
        "triage_agent.config_loader",
        "triage_agent.safety",
        "triage_agent.intent",
        "triage_agent.risk",
        "triage_agent.retrieval",
        "triage_agent.response_gen",
        "triage_agent.confidence",
        "triage_agent.pipeline",
        "triage_agent.corpus_builder",
        "triage_agent.eval",
    ]
    
    failed = []
    for mod in modules:
        try:
            __import__(mod)
            print(f"  [OK] {mod}")
        except Exception as e:
            print(f"  [FAIL] {mod}: {e}")
            failed.append(mod)
    
    return len(failed) == 0


def check_pipeline():
    """Verify pipeline can be created and process a ticket."""
    print("\nChecking pipeline...")
    try:
        from triage_agent.corpus_builder import CorpusBuilder
        from triage_agent.models import TicketInput
        from triage_agent.pipeline import TriagePipeline
        from triage_agent.retrieval import load_support_corpus
        
        # Build/load corpus
        corpus_dir = Path(__file__).parent / "corpus"
        if not corpus_dir.exists() or not any(corpus_dir.iterdir()):
            builder = CorpusBuilder(output_dir=str(corpus_dir))
            builder.build_default_corpus()
        
        corpus = load_support_corpus(str(corpus_dir))
        
        # Create pipeline
        pipeline = TriagePipeline(corpus_manager=corpus)
        if pipeline.retriever:
            pipeline.retriever.build_index()
        
        # Process test ticket
        ticket = TicketInput(
            issue="How do I reset my password?",
            subject="Password help",
            company="HackerRank",
        )
        result = pipeline.process(ticket)
        
        # Verify result
        checks = [
            result.status.value in ("replied", "escalated"),
            len(result.response) > 0,
            len(result.justification) > 0,
            result.request_type.value in ("product_issue", "feature_request", "bug", "invalid"),
            result.confidence.overall >= 0,
            len(result.audit_trail) > 0,
        ]
        
        if all(checks):
            print(f"  [OK] Pipeline processing successful")
            print(f"       Status: {result.status.value}")
            print(f"       Confidence: {result.confidence.overall:.3f}")
            print(f"       Risk: {result.risk.score}")
            print(f"       Stages: {len(result.audit_trail)}")
            return True
        else:
            print(f"  [FAIL] Result checks failed")
            return False
            
    except Exception as e:
        print(f"  [FAIL] Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_data_files():
    """Check that required data files exist."""
    print("\nChecking data files...")
    files = {
        "Config": "config/default_config.yaml",
        "Sample tickets": "data/sample_support_tickets.csv",
        "Support tickets": "data/support_tickets.csv",
        "Run script": "run.py",
        "Setup": "setup.py",
        "Requirements": "requirements.txt",
    }
    
    all_ok = True
    for name, path in files.items():
        full_path = Path(__file__).parent / path
        if full_path.exists():
            print(f"  [OK] {name}: {path}")
        else:
            print(f"  [MISSING] {name}: {path}")
            all_ok = False
    
    return all_ok


def check_corpus():
    """Check corpus is built."""
    print("\nChecking corpus...")
    corpus_dir = Path(__file__).parent / "corpus"
    
    if not corpus_dir.exists():
        print(f"  [MISSING] Corpus directory not found")
        return False
    
    companies = [d for d in corpus_dir.iterdir() if d.is_dir()]
    print(f"  Found {len(companies)} companies in corpus:")
    for company_dir in companies:
        files = list(company_dir.glob("*.txt"))
        print(f"    - {company_dir.name}: {len(files)} files")
    
    return len(companies) >= 3


def main():
    print("=" * 60)
    print("MULTI-DOMAIN SUPPORT TRIAGE AGENT - VERIFICATION")
    print("=" * 60)
    
    results = []
    
    results.append(("Imports", check_imports()))
    results.append(("Data Files", check_data_files()))
    results.append(("Corpus", check_corpus()))
    results.append(("Pipeline", check_pipeline()))
    
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        icon = "[OK]" if passed else "[FAIL]"
        print(f"  {icon} {name}: {status}")
    
    all_passed = all(r[1] for r in results)
    
    if all_passed:
        print("\nAll checks passed! System is ready.")
        return 0
    else:
        print("\nSome checks failed. Please review the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
