"""
Risk assessment and escalation logic.

Implements a comprehensive risk scoring rubric with:
- Keyword-based risk signals
- Billing amount thresholds
- Compound request handling
- Multi-factor risk computation
"""

import re
from typing import Dict, List, Optional, Tuple

from .config_loader import get_config
from .models import RiskAssessment, RiskLevel, RiskSignal


class RiskAssessor:
    """Assess risk level of support tickets."""
    
    def __init__(self):
        self.config = get_config()
        self.keywords_config = self.config.get("risk.keywords", {})
        self.billing_config = self.config.get("risk.billing", {})
        self.escalate_threshold = self.config.get("risk.escalate_threshold", 70)
        self.high_threshold = self.config.get("risk.high_risk_threshold", 60)
        self.medium_threshold = self.config.get("risk.medium_risk_threshold", 35)
    
    def assess(
        self,
        text: str,
        intent: str,
        domain: str,
        is_compound: bool = False,
        safety_check: Optional[Dict] = None,
    ) -> RiskAssessment:
        """Assess risk of a ticket.
        
        Args:
            text: Ticket text.
            intent: Detected intent.
            domain: Identified domain.
            is_compound: Whether this is a compound request.
            safety_check: Results from safety filter.
            
        Returns:
            RiskAssessment with score and decision.
        """
        signals = []
        total_score = 0
        
        # Check keyword-based risks
        keyword_signals, keyword_score = self._check_keywords(text)
        signals.extend(keyword_signals)
        total_score += keyword_score
        
        # Check billing amounts
        billing_signals, billing_score = self._check_billing(text)
        signals.extend(billing_signals)
        total_score += billing_score
        
        # Check account access patterns
        access_signals, access_score = self._check_account_access(text, intent)
        signals.extend(access_signals)
        total_score += access_score
        
        # Check safety flags
        if safety_check:
            safety_signals, safety_score = self._check_safety_flags(safety_check)
            signals.extend(safety_signals)
            total_score += safety_score
        
        # Compound request escalation
        compound_score = 0
        if is_compound and any(s.weight >= 30 for s in signals):
            compound_score = 15
            signals.append(RiskSignal(
                signal_type="compound_request",
                description="Compound request with high-risk component",
                weight=compound_score,
                evidence="Multiple intents detected with at least one high-risk",
            ))
        total_score += compound_score
        
        # Cap at 100
        total_score = min(total_score, 100)
        
        # Determine level
        if total_score >= self.escalate_threshold:
            level = RiskLevel.CRITICAL
            should_escalate = True
        elif total_score >= self.high_threshold:
            level = RiskLevel.HIGH
            should_escalate = True
        elif total_score >= self.medium_threshold:
            level = RiskLevel.MEDIUM
            should_escalate = False
        elif total_score > 0:
            level = RiskLevel.LOW
            should_escalate = False
        else:
            level = RiskLevel.NONE
            should_escalate = False
        
        # Build reason
        if should_escalate:
            top_signals = sorted(signals, key=lambda s: s.weight, reverse=True)[:3]
            reason = f"Risk score {total_score}: " + "; ".join(
                f"{s.signal_type} ({s.weight})" for s in top_signals
            )
        else:
            reason = f"Risk score {total_score}: within acceptable range"
        
        return RiskAssessment(
            score=total_score,
            level=level,
            signals=signals,
            should_escalate=should_escalate,
            reason=reason,
        )
    
    def _check_keywords(self, text: str) -> Tuple[List[RiskSignal], int]:
        """Check for risk keywords.
        
        Returns:
            Tuple of (signals, total_score).
        """
        text_lower = text.lower()
        signals = []
        total = 0
        
        # Critical keywords (weight 50)
        critical_kws = self.keywords_config.get("critical", [])
        for kw in critical_kws:
            if kw.lower() in text_lower:
                signals.append(RiskSignal(
                    signal_type="critical_keyword",
                    description=f"Critical risk keyword: {kw}",
                    weight=50,
                    evidence=f"Found '{kw}' in text",
                ))
                total += 50
        
        # High keywords (weight 30)
        high_kws = self.keywords_config.get("high", [])
        for kw in high_kws:
            if kw.lower() in text_lower:
                signals.append(RiskSignal(
                    signal_type="high_keyword",
                    description=f"High risk keyword: {kw}",
                    weight=30,
                    evidence=f"Found '{kw}' in text",
                ))
                total += 30
        
        # Medium keywords (weight 15)
        medium_kws = self.keywords_config.get("medium", [])
        for kw in medium_kws:
            if kw.lower() in text_lower:
                signals.append(RiskSignal(
                    signal_type="medium_keyword",
                    description=f"Medium risk keyword: {kw}",
                    weight=15,
                    evidence=f"Found '{kw}' in text",
                ))
                total += 15
        
        # Low keywords (weight 5)
        low_kws = self.keywords_config.get("low", [])
        for kw in low_kws:
            if kw.lower() in text_lower:
                signals.append(RiskSignal(
                    signal_type="low_keyword",
                    description=f"Low risk keyword: {kw}",
                    weight=5,
                    evidence=f"Found '{kw}' in text",
                ))
                total += 5
        
        return signals, min(total, 80)  # Cap keyword contribution
    
    def _check_billing(self, text: str) -> Tuple[List[RiskSignal], int]:
        """Check for billing amounts that exceed threshold.
        
        Returns:
            Tuple of (signals, total_score).
        """
        signals = []
        total = 0
        
        threshold = self.billing_config.get("escalate_amount", 500.0)
        
        # Find currency amounts
        patterns = [
            r"\$\s*([\d,]+\.?\d*)",
            r"\b([\d,]+\.?\d*)\s*(USD|EUR|GBP|INR)",
            r"\b([\d,]+\.?\d*)\s*dollars?",
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    amount_str = match.group(1).replace(",", "")
                    amount = float(amount_str)
                    if amount >= threshold:
                        signals.append(RiskSignal(
                            signal_type="high_billing_amount",
                            description=f"High billing amount: ${amount:.2f}",
                            weight=40,
                            evidence=f"Found amount: {match.group(0)}",
                        ))
                        total += 40
                    elif amount >= threshold * 0.5:
                        signals.append(RiskSignal(
                            signal_type="medium_billing_amount",
                            description=f"Medium billing amount: ${amount:.2f}",
                            weight=20,
                            evidence=f"Found amount: {match.group(0)}",
                        ))
                        total += 20
                except ValueError:
                    continue
        
        return signals, min(total, 50)
    
    def _check_account_access(self, text: str, intent: str) -> Tuple[List[RiskSignal], int]:
        """Check for account access related risks.
        
        Returns:
            Tuple of (signals, total_score).
        """
        signals = []
        total = 0
        
        text_lower = text.lower()
        
        # Account access intent is medium risk by default
        if intent in ["account_access"]:
            signals.append(RiskSignal(
                signal_type="account_access_request",
                description="Account access request",
                weight=25,
                evidence="Detected account access intent",
            ))
            total += 25
        
        # Check for ambiguous identity
        ambiguous_patterns = [
            r"(?:someone|else|other person|friend|colleague)\s+(?:used|accessed|logged)\s+(?:my|the)\s+account",
            r"not\s+my\s+account",
            r"shared\s+account",
            r"multiple\s+people",
        ]
        
        for pattern in ambiguous_patterns:
            if re.search(pattern, text_lower):
                signals.append(RiskSignal(
                    signal_type="ambiguous_identity",
                    description="Ambiguous account ownership",
                    weight=35,
                    evidence=f"Matched pattern: {pattern}",
                ))
                total += 35
        
        return signals, total
    
    def _check_safety_flags(self, safety_check: Dict) -> Tuple[List[RiskSignal], int]:
        """Check safety filter results.
        
        Returns:
            Tuple of (signals, total_score).
        """
        signals = []
        total = 0
        
        if safety_check.get("has_injection"):
            signals.append(RiskSignal(
                signal_type="prompt_injection",
                description="Prompt injection attempt detected",
                weight=60,
                evidence=f"Patterns: {safety_check.get('injection_patterns', [])}",
            ))
            total += 60
        
        if safety_check.get("has_pii"):
            signals.append(RiskSignal(
                signal_type="pii_detected",
                description="PII detected in ticket",
                weight=20,
                evidence=f"Types: {safety_check.get('pii_types', [])}",
            ))
            total += 20
        
        return signals, total
    
    def get_escalation_reason_code(self, assessment: RiskAssessment) -> Optional[str]:
        """Get structured escalation reason code.
        
        Args:
            assessment: Risk assessment result.
            
        Returns:
            Reason code string or None.
        """
        if not assessment.should_escalate:
            return None
        
        # Find dominant signal type
        if not assessment.signals:
            return "GENERIC_RISK"
        
        top_signal = max(assessment.signals, key=lambda s: s.weight)
        
        # Map to reason codes
        code_map = {
            "critical_keyword": "CRITICAL_KEYWORD",
            "high_keyword": "HIGH_RISK_KEYWORD",
            "medium_keyword": "MEDIUM_RISK_KEYWORD",
            "high_billing_amount": "HIGH_BILLING",
            "account_access_request": "ACCOUNT_ACCESS",
            "ambiguous_identity": "AMBIGUOUS_IDENTITY",
            "prompt_injection": "PROMPT_INJECTION",
            "pii_detected": "PII_PRESENT",
            "compound_request": "COMPOUND_RISK",
        }
        
        return code_map.get(top_signal.signal_type, "RISK_ASSESSMENT")
