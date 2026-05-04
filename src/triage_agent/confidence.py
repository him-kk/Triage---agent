"""
Confidence scoring for triage decisions.

Computes overall confidence based on:
- Retrieval quality scores
- Intent clarity
- Corpus coverage
- Risk clarity
"""

from typing import List, Optional

from .config_loader import get_config
from .models import ConfidenceScore, RetrievedChunk


class ConfidenceScorer:
    """Score confidence in triage decisions."""
    
    def __init__(self):
        self.config = get_config()
        self.weights = {
            "retrieval": self.config.get("confidence.retrieval_score_weight", 0.35),
            "intent": self.config.get("confidence.intent_clarity_weight", 0.25),
            "coverage": self.config.get("confidence.corpus_coverage_weight", 0.25),
            "risk": self.config.get("confidence.risk_clarity_weight", 0.15),
        }
        self.review_threshold = self.config.get("confidence.review_flag_threshold", 0.70)
    
    def score(
        self,
        retrieved_chunks: List[RetrievedChunk],
        intent_confidence: float,
        corpus_coverage: float,
        risk_score: int,
        status: str,
    ) -> ConfidenceScore:
        """Calculate overall confidence score.
        
        Args:
            retrieved_chunks: Retrieved corpus chunks with scores.
            intent_confidence: Confidence from intent detection.
            corpus_coverage: How well corpus covers the query (0-1).
            risk_score: Risk score (0-100).
            status: Decision status (replied/escalated).
            
        Returns:
            ConfidenceScore breakdown.
        """
        # Retrieval score - average similarity of top chunks
        if retrieved_chunks:
            retrieval_score = sum(c.score for c in retrieved_chunks) / len(retrieved_chunks)
            retrieval_score = min(retrieval_score, 1.0)
        else:
            retrieval_score = 0.0
        
        # Intent clarity - already computed
        intent_clarity = intent_confidence
        
        # Corpus coverage
        coverage = corpus_coverage
        
        # Risk clarity - how clear-cut is the risk assessment
        if risk_score == 0 or risk_score >= 70:
            risk_clarity = 1.0  # Clear: no risk or high risk
        elif risk_score >= 50:
            risk_clarity = 0.7  # Moderately clear
        else:
            risk_clarity = 0.5  # Uncertain middle ground
        
        # Weighted combination
        overall = (
            self.weights["retrieval"] * retrieval_score +
            self.weights["intent"] * intent_clarity +
            self.weights["coverage"] * coverage +
            self.weights["risk"] * risk_clarity
        )
        
        # Adjust for escalations - escalations with good retrieval have high confidence
        if status == "escalated":
            if retrieval_score > 0.6:
                overall = max(overall, 0.75)  # Confident escalation
            else:
                overall = min(overall, 0.65)  # Uncertain escalation
        
        # Determine if needs human review
        needs_review = overall < self.review_threshold
        
        return ConfidenceScore(
            overall=round(overall, 3),
            retrieval_score=round(retrieval_score, 3),
            intent_clarity=round(intent_clarity, 3),
            corpus_coverage=round(coverage, 3),
            risk_clarity=round(risk_clarity, 3),
            needs_review=needs_review,
        )
    
    def classify_confidence(self, score: float) -> str:
        """Classify confidence level.
        
        Args:
            score: Overall confidence score.
            
        Returns:
            String classification.
        """
        high = self.config.get("confidence.high_threshold", 0.85)
        medium = self.config.get("confidence.medium_threshold", 0.65)
        low = self.config.get("confidence.low_threshold", 0.45)
        
        if score >= high:
            return "high"
        elif score >= medium:
            return "medium"
        elif score >= low:
            return "low"
        else:
            return "very_low"
