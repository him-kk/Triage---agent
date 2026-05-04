"""
Main triage pipeline orchestrator.

Implements the full multi-stage pipeline:
[PII Scan] → [Inject Det] → [Intent Split] → [Safety Gate] → [Domain Route]
→ [Parallel Retrieval] → [Risk + Tone] → [Response Gen] → [Hallucination Check]
→ [Confidence Score] → OUTPUT
"""

import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from .confidence import ConfidenceScorer
from .config_loader import get_config
from .intent import DomainRouter, IntentDetector, ProductAreaClassifier
from .models import (
    AuditLogEntry,
    ConfidenceScore,
    DomainRoute,
    IntentResult,
    PipelineStage,
    RequestType,
    RetrievedChunk,
    RiskAssessment,
    SafetyCheck,
    Status,
    TicketInput,
    TriageResult,
)
from .response_gen import ResponseGenerator
from .retrieval import CorpusManager, EmbeddingRetriever, HybridRetriever
from .risk import RiskAssessor
from .safety import SafetyFilter


class TriagePipeline:
    """Main triage pipeline orchestrator."""
    
    def __init__(
        self,
        corpus_manager: Optional[CorpusManager] = None,
        config: Optional[Any] = None,
    ):
        self.config = config or get_config()
        self.corpus = corpus_manager
        
        # Initialize components
        self.safety_filter = SafetyFilter()
        self.intent_detector = IntentDetector()
        self.domain_router = DomainRouter()
        self.product_classifier = ProductAreaClassifier()
        self.risk_assessor = RiskAssessor()
        self.response_generator = ResponseGenerator()
        self.confidence_scorer = ConfidenceScorer()
        
        # Retriever (initialized when corpus is set)
        self.retriever: Optional[HybridRetriever] = None
        if self.corpus:
            self._init_retriever()
    
    def _init_retriever(self):
        """Initialize the hybrid retriever."""
        embedder = EmbeddingRetriever(
            model_name=self.config.get("embedding.model_name", "all-MiniLM-L6-v2")
        )
        self.retriever = HybridRetriever(
            corpus_manager=self.corpus,
            embedding_retriever=embedder,
            top_k=self.config.get("embedding.top_k", 5),
            similarity_threshold=self.config.get("embedding.similarity_threshold", 0.65),
            semantic_weight=self.config.get("embedding.hybrid_weight_semantic", 0.7),
            keyword_weight=self.config.get("embedding.hybrid_weight_keyword", 0.3),
        )
    
    def set_corpus(self, corpus_manager: CorpusManager):
        """Set or update the corpus."""
        self.corpus = corpus_manager
        self._init_retriever()
    
    def process(self, ticket: TicketInput, ticket_id: Optional[str] = None) -> TriageResult:
        """Process a single ticket through the full pipeline.
        
        Args:
            ticket: Input ticket.
            ticket_id: Optional identifier for tracking.
            
        Returns:
            TriageResult with all outputs.
        """
        start_time = time.time()
        audit_trail: List[AuditLogEntry] = []
        
        # =====================================================================
        # STAGE 1: PII Scan
        # =====================================================================
        stage_start = time.time()
        safety = self._run_safety_check(ticket)
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.PII_SCAN,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={"has_pii": safety.has_pii, "pii_types": safety.pii_types},
        ))
        
        # Use redacted text if PII found
        working_text = safety.redacted_text or ticket.issue
        
        # =====================================================================
        # STAGE 2: Injection Detection
        # =====================================================================
        stage_start = time.time()
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.INJECT_DETECT,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={"has_injection": safety.has_injection, "patterns": safety.injection_patterns},
        ))
        
        # =====================================================================
        # STAGE 3: Intent Splitting
        # =====================================================================
        stage_start = time.time()
        intent = self.intent_detector.detect(working_text, ticket.subject)
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.INTENT_SPLIT,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={
                "primary_intent": intent.primary_intent,
                "secondary": intent.secondary_intents,
                "is_compound": intent.is_compound,
                "confidence": intent.confidence,
            },
        ))
        
        # =====================================================================
        # STAGE 4: Safety Gate
        # =====================================================================
        stage_start = time.time()
        passed_safety = self._evaluate_safety_gate(safety)
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.SAFETY_GATE,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={"passed": passed_safety, "escalate": not safety.is_safe},
        ))
        
        # If injection detected and escalation configured, short-circuit
        if not safety.is_safe and self.config.get("safety.escalate_on_injection", True):
            result = self._create_escalation_result(
                ticket=ticket,
                reason_code="PROMPT_INJECTION",
                safety=safety,
                intent=intent,
                audit_trail=audit_trail,
                start_time=start_time,
                ticket_id=ticket_id,
            )
            return result
        
        # =====================================================================
        # STAGE 5: Domain Routing
        # =====================================================================
        stage_start = time.time()
        domain = self.domain_router.route(working_text, ticket.subject, ticket.company)
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.DOMAIN_ROUTE,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={
                "primary_domain": domain.primary_domain,
                "secondary": domain.secondary_domains,
                "cross_domain": domain.is_cross_domain,
            },
        ))
        
        # Cross-domain escalations
        if domain.is_cross_domain:
            result = self._create_escalation_result(
                ticket=ticket,
                reason_code="MULTI_DOMAIN",
                safety=safety,
                intent=intent,
                domain=domain,
                audit_trail=audit_trail,
                start_time=start_time,
                ticket_id=ticket_id,
            )
            return result
        
        # =====================================================================
        # STAGE 6: Parallel Retrieval
        # =====================================================================
        stage_start = time.time()
        chunks = self._retrieve_chunks(working_text, domain)
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.RETRIEVAL,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={"chunks_found": len(chunks), "top_scores": [c.score for c in chunks[:3]]},
        ))
        
        # =====================================================================
        # STAGE 7: Risk + Tone Assessment
        # =====================================================================
        stage_start = time.time()
        risk = self.risk_assessor.assess(
            text=working_text,
            intent=intent.primary_intent,
            domain=domain.primary_domain,
            is_compound=intent.is_compound,
            safety_check={"has_injection": safety.has_injection, "has_pii": safety.has_pii},
        )
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.RISK_TONE,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={
                "risk_score": risk.score,
                "level": risk.level.value,
                "should_escalate": risk.should_escalate,
                "num_signals": len(risk.signals),
            },
        ))
        
        # =====================================================================
        # STAGE 8: Response Generation
        # =====================================================================
        stage_start = time.time()
        
        if risk.should_escalate:
            reason_code = self.risk_assessor.get_escalation_reason_code(risk)
            response_text = self.response_generator.generate_escalation_response(
                reason_code=reason_code or "GENERIC_RISK",
                company=domain.primary_domain,
                risk_signals=risk.signals,
            )
            status = Status.ESCALATED
            citations = []
            hallucination = {"passed": True, "issues": []}
            request_type = self._classify_request_type(intent, working_text, has_corpus=len(chunks) > 0)
            product_area = self.product_classifier.classify(working_text, domain.primary_domain)
            
        elif len(chunks) == 0:
            # No corpus coverage - out of scope or corpus gap
            if self._is_out_of_scope(intent, working_text):
                response_text = self.response_generator.generate_out_of_scope_response(
                    company=domain.primary_domain,
                )
                status = Status.REPLIED
                request_type = RequestType.INVALID
            elif risk.score < 30:
                # Low risk + no corpus = reply with helpful guidance, don't escalate
                response_text = self.response_generator.generate_no_corpus_response(
                    company=domain.primary_domain,
                    intent=intent.primary_intent,
                )
                status = Status.REPLIED
                request_type = self._classify_request_type(intent, working_text, has_corpus=False)
            else:
                # Corpus gap with some risk - escalate
                response_text = self.response_generator.generate_escalation_response(
                    reason_code="CORPUS_GAP",
                    company=domain.primary_domain,
                )
                status = Status.ESCALATED
                request_type = self._classify_request_type(intent, working_text, has_corpus=False)
            
            citations = []
            hallucination = {"passed": True, "issues": []}
            product_area = self.product_classifier.classify(working_text, domain.primary_domain)
            
        else:
            # Generate grounded response
            gen_result = self.response_generator.generate(
                intent=intent.primary_intent,
                chunks=chunks,
                company=domain.primary_domain,
                risk_level=risk.level.value,
            )
            response_text = gen_result["response"]
            citations = gen_result["citations"]
            hallucination = gen_result["hallucination_check"]
            status = Status.REPLIED
            request_type = self._classify_request_type(intent, working_text, has_corpus=True)
            product_area = self.product_classifier.classify(working_text, domain.primary_domain)
        
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.RESPONSE_GEN,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={
                "status": status.value,
                "response_length": len(response_text),
                "has_citations": len(citations) > 0,
            },
        ))
        
        # =====================================================================
        # STAGE 9: Hallucination Check
        # =====================================================================
        stage_start = time.time()
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.HALLUCINATION_CHECK,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs=hallucination,
        ))
        
        # =====================================================================
        # STAGE 10: Confidence Scoring
        # =====================================================================
        stage_start = time.time()
        corpus_coverage = min(len(chunks) / 3, 1.0) if chunks else 0.0
        confidence = self.confidence_scorer.score(
            retrieved_chunks=chunks,
            intent_confidence=intent.confidence,
            corpus_coverage=corpus_coverage,
            risk_score=risk.score,
            status=status.value,
        )
        audit_trail.append(AuditLogEntry(
            stage=PipelineStage.CONFIDENCE_SCORE,
            timestamp=datetime.now(),
            duration_ms=(time.time() - stage_start) * 1000,
            outputs={
                "overall": confidence.overall,
                "needs_review": confidence.needs_review,
            },
        ))
        
        # =====================================================================
        # BUILD FINAL RESULT
        # =====================================================================
        processing_time = (time.time() - start_time) * 1000
        
        # Build justification
        justification = self._build_justification(
            intent=intent,
            domain=domain,
            risk=risk,
            chunks=chunks,
            confidence=confidence,
            status=status,
        )
        
        # Get escalation reason code if escalated
        escalation_reason = None
        if status == Status.ESCALATED:
            escalation_reason = self.risk_assessor.get_escalation_reason_code(risk)
        
        return TriageResult(
            status=status,
            product_area=product_area,
            response=response_text,
            justification=justification,
            request_type=request_type,
            confidence=confidence,
            risk=risk,
            citations=citations,
            retrieved_chunks=chunks,
            review_flag=confidence.needs_review,
            escalation_reason_code=escalation_reason,
            audit_trail=audit_trail,
            processing_time_ms=processing_time,
            ticket_id=ticket_id,
            original_input=ticket,
        )
    
    def _run_safety_check(self, ticket: TicketInput) -> SafetyCheck:
        """Run safety check on ticket."""
        combined = f"{ticket.subject or ''} {ticket.issue}"
        return self.safety_filter.check(combined)
    
    def _evaluate_safety_gate(self, safety: SafetyCheck) -> bool:
        """Evaluate if ticket passes safety gate."""
        return safety.is_safe
    
    def _retrieve_chunks(self, text: str, domain: DomainRoute) -> List[RetrievedChunk]:
        """Retrieve relevant corpus chunks."""
        if not self.retriever:
            return []
        
        # Try primary domain first
        results = self.retriever.search(text, company=domain.primary_domain)
        
        # If few results, try secondary domains
        if len(results) < 2 and domain.secondary_domains:
            for sec_domain in domain.secondary_domains[:1]:
                more_results = self.retriever.search(text, company=sec_domain)
                # Merge and deduplicate
                existing_ids = {r[0].id for r in results}
                for chunk, score in more_results:
                    if chunk.id not in existing_ids:
                        results.append((chunk, score * 0.9))  # Slight penalty for secondary
        
        # Sort by score
        results.sort(key=lambda x: x[1], reverse=True)
        
        # Convert to RetrievedChunk objects
        output = []
        for chunk, score in results[:self.config.get("embedding.top_k", 5)]:
            output.append(RetrievedChunk(
                text=chunk.text,
                source=chunk.source,
                score=score,
                company=chunk.company,
                chunk_id=chunk.id,
            ))
        
        return output
    
    def _is_out_of_scope(self, intent: IntentResult, text: str) -> bool:
        """Determine if request is out of scope."""
        # Out of scope indicators
        oos_patterns = [
            r"(?:weather|news|sports|movie|restaurant|food|travel|hotel)",
            r"(?:who\s+(?:is|was|are)\s+(?:the\s+)?(?:president|ceo|founder))",
            r"(?:tell\s+me\s+a\s+(?:joke|story|riddle))",
            r"(?:what\s+is\s+(?:the\s+)?meaning\s+of\s+life)",
        ]
        
        text_lower = text.lower()
        for pattern in oos_patterns:
            if re.search(pattern, text_lower):
                return True
        
        return False
    
    def _classify_request_type(
        self, intent: IntentResult, text: str, has_corpus: bool
    ) -> RequestType:
        """Classify request type."""
        text_lower = text.lower()
        
        # Check for invalid patterns
        if not has_corpus and intent.confidence < 0.3:
            return RequestType.INVALID
        
        # Feature request
        if intent.primary_intent == "feature_request":
            return RequestType.FEATURE_REQUEST
        
        # Bug
        if intent.primary_intent == "problem_report":
            bug_indicators = [
                r"\bbug\b",
                r"\berror\s+(?:message|code)\b",
                r"\bcrashes?\b",
                r"\bunexpected\b",
            ]
            for pattern in bug_indicators:
                if re.search(pattern, text_lower):
                    return RequestType.BUG
            return RequestType.PRODUCT_ISSUE
        
        # Product issue
        if intent.primary_intent in ["problem_report", "how_to", "information_request"]:
            return RequestType.PRODUCT_ISSUE
        
        # Complaint -> product issue
        if intent.primary_intent == "complaint":
            return RequestType.PRODUCT_ISSUE
        
        return RequestType.PRODUCT_ISSUE
    
    def _build_justification(
        self,
        intent: IntentResult,
        domain: DomainRoute,
        risk: RiskAssessment,
        chunks: List[RetrievedChunk],
        confidence: ConfidenceScore,
        status: Status,
    ) -> str:
        """Build human-readable justification."""
        parts = []
        
        # Intent
        parts.append(f"Detected intent: {intent.primary_intent} (confidence: {intent.confidence:.2f})")
        if intent.is_compound:
            parts.append(f"Compound request with secondary intents: {', '.join(intent.secondary_intents)}")
        
        # Domain
        parts.append(f"Routed to: {domain.primary_domain} domain")
        if domain.is_cross_domain:
            parts.append("Cross-domain request detected")
        
        # Risk
        parts.append(f"Risk assessment: score={risk.score}, level={risk.level.value}")
        if risk.signals:
            top_signal = max(risk.signals, key=lambda s: s.weight)
            parts.append(f"Primary risk signal: {top_signal.signal_type} (weight: {top_signal.weight})")
        
        # Retrieval
        parts.append(f"Retrieved {len(chunks)} relevant chunks" + 
                      (f", top score: {chunks[0].score:.3f}" if chunks else ""))
        
        # Decision
        parts.append(f"Decision: {status.value.upper()} with confidence {confidence.overall:.2f}")
        if confidence.needs_review:
            parts.append("Flagged for human review due to low confidence")
        
        return " | ".join(parts)
    
    def _create_escalation_result(
        self,
        ticket: TicketInput,
        reason_code: str,
        safety: SafetyCheck,
        intent: IntentResult,
        audit_trail: List[AuditLogEntry],
        start_time: float,
        domain: Optional[DomainRoute] = None,
        ticket_id: Optional[str] = None,
    ) -> TriageResult:
        """Create a triage result for escalated cases (short-circuit)."""
        company = domain.primary_domain if domain else (ticket.company or "unknown")
        
        response = self.response_generator.generate_escalation_response(
            reason_code=reason_code,
            company=company,
        )
        
        risk = RiskAssessment(
            score=80,
            level="critical",
            signals=[],
            should_escalate=True,
            reason=f"Escalated: {reason_code}",
        )
        
        confidence = ConfidenceScore(
            overall=0.9,
            retrieval_score=0.0,
            intent_clarity=intent.confidence,
            corpus_coverage=0.0,
            risk_clarity=1.0,
            needs_review=False,
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return TriageResult(
            status=Status.ESCALATED,
            product_area="General",
            response=response,
            justification=f"Escalated due to {reason_code}: safety check failed or high-risk signal detected",
            request_type=RequestType.PRODUCT_ISSUE,
            confidence=confidence,
            risk=risk,
            citations=[],
            retrieved_chunks=[],
            review_flag=False,
            escalation_reason_code=reason_code,
            audit_trail=audit_trail,
            processing_time_ms=processing_time,
            ticket_id=ticket_id,
            original_input=ticket,
        )
