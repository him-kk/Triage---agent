"""
Data models for the triage agent using Pydantic.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Status(str, Enum):
    REPLIED = "replied"
    ESCALATED = "escalated"


class RequestType(str, Enum):
    PRODUCT_ISSUE = "product_issue"
    FEATURE_REQUEST = "feature_request"
    BUG = "bug"
    INVALID = "invalid"


class RiskLevel(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


class TicketInput(BaseModel):
    """Input ticket schema."""
    issue: str = Field(..., description="The main ticket body or question")
    subject: Optional[str] = Field(None, description="Subject line, may be blank or noisy")
    company: Optional[str] = Field(None, description="HackerRank, Claude, Visa, or None")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved corpus chunk with metadata."""
    text: str
    source: str
    score: float
    company: str
    chunk_id: str


class RiskSignal(BaseModel):
    """An individual risk signal."""
    signal_type: str
    description: str
    weight: int
    evidence: str


class RiskAssessment(BaseModel):
    """Complete risk assessment results."""
    score: int = Field(0, ge=0, le=100, description="Risk score 0-100")
    level: RiskLevel = RiskLevel.NONE
    signals: List[RiskSignal] = Field(default_factory=list)
    should_escalate: bool = False
    reason: str = ""


class IntentResult(BaseModel):
    """Intent detection result."""
    primary_intent: str
    secondary_intents: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    is_compound: bool = False


class DomainRoute(BaseModel):
    """Domain routing result."""
    primary_domain: str
    secondary_domains: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    is_cross_domain: bool = False


class SafetyCheck(BaseModel):
    """Safety check results."""
    has_injection: bool = False
    injection_patterns: List[str] = Field(default_factory=list)
    has_pii: bool = False
    pii_types: List[str] = Field(default_factory=list)
    redacted_text: Optional[str] = None
    is_safe: bool = True


class ConfidenceScore(BaseModel):
    """Confidence score breakdown."""
    overall: float = 0.0
    retrieval_score: float = 0.0
    intent_clarity: float = 0.0
    corpus_coverage: float = 0.0
    risk_clarity: float = 0.0
    needs_review: bool = False


class PipelineStage(str, Enum):
    PII_SCAN = "pii_scan"
    INJECT_DETECT = "injection_detection"
    INTENT_SPLIT = "intent_splitting"
    SAFETY_GATE = "safety_gate"
    DOMAIN_ROUTE = "domain_routing"
    RETRIEVAL = "retrieval"
    RISK_TONE = "risk_tone_assessment"
    RESPONSE_GEN = "response_generation"
    HALLUCINATION_CHECK = "hallucination_check"
    CONFIDENCE_SCORE = "confidence_scoring"


class AuditLogEntry(BaseModel):
    """Single audit log entry for a pipeline stage."""
    stage: PipelineStage
    timestamp: datetime
    duration_ms: float
    inputs: Dict[str, Any] = Field(default_factory=dict)
    outputs: Dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class TriageResult(BaseModel):
    """Final triage result for a ticket."""
    # Core output fields
    status: Status
    product_area: str
    response: str
    justification: str
    request_type: RequestType
    
    # Extended output fields
    confidence: ConfidenceScore
    risk: RiskAssessment
    citations: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    review_flag: bool = False
    escalation_reason_code: Optional[str] = None
    
    # Audit trail
    audit_trail: List[AuditLogEntry] = Field(default_factory=list)
    processing_time_ms: float = 0.0
    
    # Original input reference
    ticket_id: Optional[str] = None
    original_input: Optional[TicketInput] = None


class EvaluationMetrics(BaseModel):
    """Evaluation metrics for the triage agent."""
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    per_company: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    confusion_matrix: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    avg_confidence: float = 0.0
    escalation_rate: float = 0.0
