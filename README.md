# Multi-Domain Support Triage Agent

A production-ready, terminal-based support triage agent that handles support tickets across three ecosystems: **HackerRank**, **Claude**, and **Visa**.

## Features

### Core Pipeline
- **10-Stage Processing Pipeline**: PII Scan → Injection Detection → Intent Splitting → Safety Gate → Domain Routing → Parallel Retrieval → Risk Assessment → Response Generation → Hallucination Check → Confidence Scoring
- **Embedding-Based RAG Retrieval**: Semantic search with sentence-transformers + BM25 hybrid retrieval
- **Multi-Stage Reasoning**: Specialized components for intent detection, domain routing, risk assessment, and response generation
- **Safety & Security**: Prompt injection detection, PII redaction, adversarial input handling
- **Confidence Scoring**: Multi-factor confidence with human review flagging
- **Full Audit Trail**: Every decision is logged and traceable

### Advanced Features
- **Risk Scoring Rubric**: Keyword-based signals, billing thresholds, compound request detection
- **Hallucination Checking**: Response verification against retrieved corpus chunks
- **Citation Tracking**: Every claim is footnoted to specific documentation
- **Tone Adaptation**: Formal for Visa, friendly for Claude, professional for HackerRank
- **Cross-Domain Detection**: Handles tickets spanning multiple support domains
- **Out-of-Scope Handling**: Gracefully handles irrelevant requests

## Architecture

```
INPUT TICKET
     |
     ├── [PII Scan]
     ├── [Injection Detection]
     └── [Intent Splitting]
            |
     [Safety Gate]
            |
     [Domain Route]
            |
     [Parallel Retrieval] ← Embedding-based RAG
            |
     [Risk + Tone Assessment]
            |
     [Response Generation]
            |
     [Hallucination Check]
            |
     [Confidence Score]
            |
         OUTPUT
```

## Installation

### Requirements
- Python 3.9+
- pip

### Setup

```bash
# Clone or extract the project
cd triage_agent

# Install dependencies
pip install -r requirements.txt

# Or install as package
pip install -e .
```

### Optional: GPU Acceleration
For faster embeddings with sentence-transformers:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install sentence-transformers
```

## Quick Start

### 1. Build the Default Corpus

The system includes built-in support documentation for all three companies:

```python
from triage_agent.corpus_builder import CorpusBuilder

builder = CorpusBuilder(output_dir="./corpus")
builder.build_default_corpus()
```

### 2. Process Tickets

#### Python API
```python
from triage_agent.models import TicketInput
from triage_agent.pipeline import TriagePipeline
from triage_agent.retrieval import load_support_corpus

# Load corpus
corpus = load_support_corpus("./corpus")

# Initialize pipeline
pipeline = TriagePipeline(corpus_manager=corpus)
pipeline.retriever.build_index()

# Process a ticket
ticket = TicketInput(
    issue="How do I reset my password?",
    subject="Password help",
    company="HackerRank"
)
result = pipeline.process(ticket)

print(f"Status: {result.status.value}")
print(f"Response: {result.response}")
print(f"Confidence: {result.confidence.overall}")
```

#### CLI - Batch Mode
```bash
python -m triage_agent batch \
  -i data/support_tickets.csv \
  -o output/results.csv \
  -c ./corpus
```

#### CLI - Streaming Mode
```bash
python -m triage_agent stream -c ./corpus
```

#### CLI - Evaluation Mode
```bash
python -m triage_agent eval \
  -i data/sample_support_tickets.csv \
  -o output/eval.json \
  -c ./corpus
```

## Input Format

### CSV Schema
```csv
issue,subject,company
"How do I reset my password?","Password help","HackerRank"
"I was charged twice","Billing issue","Visa"
```

Fields:
- `issue` (required): The main ticket body or question
- `subject` (optional): Subject line, may be blank or noisy
- `company` (optional): HackerRank, Claude, Visa, or None (auto-detect)

## Output Format

### CSV Output
```csv
status,product_area,response,justification,request_type,confidence,risk_score,review_flag,escalation_reason
```

Fields:
- `status`: `replied` or `escalated`
- `product_area`: Support category (e.g., Account, Billing, API)
- `response`: User-facing answer
- `justification`: Explanation of the decision
- `request_type`: `product_issue`, `feature_request`, `bug`, or `invalid`
- `confidence`: Confidence score (0-1)
- `risk_score`: Risk score (0-100)
- `review_flag`: Whether human review is recommended
- `escalation_reason`: Code for escalation (if escalated)

## Configuration

All thresholds and parameters are configurable via `config/default_config.yaml`:

```yaml
risk:
  escalate_threshold: 70        # Auto-escalate if risk >= 70
  keywords:
    critical: ["fraud", "hacked", "breach"]
    high: ["account locked", "refund"]

confidence:
  review_flag_threshold: 0.55   # Flag for review if confidence < 0.55

embedding:
  model_name: "all-MiniLM-L6-v2"
  top_k: 5
  similarity_threshold: 0.25
```

Override with environment variables:
```bash
export TRIAGE_RISK__ESCALATE_THRESHOLD=60
export TRIAGE_EMBEDDING__TOP_K=10
```

## Project Structure

```
triage_agent/
├── config/
│   └── default_config.yaml       # Default configuration
├── src/
│   └── triage_agent/
│       ├── __init__.py
│       ├── __main__.py            # CLI entry point
│       ├── models.py              # Pydantic data models
│       ├── config_loader.py       # Configuration management
│       ├── safety.py              # Safety & adversarial detection
│       ├── intent.py              # Intent detection & domain routing
│       ├── risk.py                # Risk assessment
│       ├── retrieval.py           # RAG retrieval system
│       ├── response_gen.py        # Response generation
│       ├── confidence.py          # Confidence scoring
│       ├── pipeline.py            # Main orchestrator
│       ├── cli.py                 # CLI interface
│       ├── eval.py                # Evaluation framework
│       └── corpus_builder.py      # Corpus management
├── data/                          # Input data files
├── corpus/                        # Support corpus
├── logs/                          # Audit logs
├── tests/                         # Test suite
├── requirements.txt
├── setup.py
└── README.md
```

## Pipeline Stages

### 1. PII Scan
Detects and redacts personally identifiable information (credit cards, emails, phone numbers, API keys).

### 2. Injection Detection
Detects prompt injection attempts using pattern matching and heuristics.

### 3. Intent Splitting
Classifies intent into categories: how_to, problem_report, account_access, billing, security, feature_request, complaint, information_request. Detects compound requests.

### 4. Safety Gate
Blocks and escalates tickets with injection attempts or other safety concerns.

### 5. Domain Routing
Routes to the correct support domain (HackerRank, Claude, Visa) with cross-domain detection.

### 6. Parallel Retrieval
Retrieves relevant documentation using hybrid search (semantic + keyword).

### 7. Risk + Tone Assessment
Scores risk based on keywords, billing amounts, account access patterns, and compound requests.

### 8. Response Generation
Generates grounded responses with tone adaptation per company.

### 9. Hallucination Check
Verifies responses only cite retrieved content.

### 10. Confidence Scoring
Computes overall confidence and flags borderline cases for review.

## Risk Escalation Criteria

The agent escalates when any of the following are detected:

- **Critical keywords**: fraud, hacked, breach, legal, lawsuit
- **High billing amounts**: charges >= $500
- **Account access issues**: locked accounts, identity ambiguity
- **Prompt injection attempts**: ignore instructions, override patterns
- **Compound requests**: any part contains high-risk signals
- **Corpus gap + medium+ risk**: no documentation available with some risk

## Evaluation

Run the evaluation framework against labeled sample data:

```bash
python -m triage_agent eval -i data/sample_support_tickets.csv -o output/eval.json -c ./corpus
```

Metrics computed:
- Accuracy, Precision, Recall, F1
- Per-company breakdown
- Confusion matrix
- Confidence and escalation rate statistics

## Extending the System

### Adding a New Company
1. Add company documentation to `corpus/newcompany/`
2. Add domain keywords to `intent.py` `DOMAIN_KEYWORDS`
3. Add product areas to `config/default_config.yaml`
4. Add tone configuration

### Adding New Risk Signals
1. Add keywords to `config/default_config.yaml` risk.keywords
2. Or add custom detection logic to `risk.py`

### Using Different Embedding Models
Edit `config/default_config.yaml`:
```yaml
embedding:
  model_name: "your-model-name"
```

## Testing

```bash
# Run end-to-end test
python test_end_to_end.py

# Run with sample data
python -m triage_agent batch \
  -i data/sample_support_tickets.csv \
  -o output/results.csv \
  -c ./corpus \
  --display
```

## License

Proprietary - Internal Use Only
