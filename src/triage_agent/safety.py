"""
Safety and adversarial detection layer.

Handles:
- PII detection and redaction
- Prompt injection detection
- Jailbreak pattern matching
- Input sanitization
"""

import re
from typing import List, Optional, Tuple

from .config_loader import get_config
from .models import SafetyCheck


class SafetyFilter:
    """Pre-processing safety filter for incoming tickets."""
    
    def __init__(self):
        self.config = get_config()
        self.injection_patterns = self.config.get("safety.injection_patterns", [])
        self.pii_patterns = self.config.get("safety.pii_patterns", {})
        self.redact_pii = self.config.get("safety.redact_pii", True)
        self.escalate_on_injection = self.config.get("safety.escalate_on_injection", True)
    
    def check(self, text: str) -> SafetyCheck:
        """Run full safety check on input text.
        
        Args:
            text: Raw input text from ticket.
            
        Returns:
            SafetyCheck with all findings.
        """
        # Check for prompt injection
        injection_result = self._detect_injection(text)
        
        # Check for PII
        pii_result = self._detect_pii(text)
        
        # Redact if needed
        redacted = None
        if pii_result[0] and self.redact_pii:
            redacted = self._redact_pii(text, pii_result[2])
        
        is_safe = not (injection_result[0] and self.escalate_on_injection)
        
        return SafetyCheck(
            has_injection=injection_result[0],
            injection_patterns=injection_result[1],
            has_pii=pii_result[0],
            pii_types=pii_result[1],
            redacted_text=redacted,
            is_safe=is_safe,
        )
    
    def _detect_injection(self, text: str) -> Tuple[bool, List[str]]:
        """Detect prompt injection attempts.
        
        Returns:
            Tuple of (has_injection, matched_patterns).
        """
        text_lower = text.lower()
        matched = []
        
        for pattern in self.injection_patterns:
            if pattern.lower() in text_lower:
                matched.append(pattern)
        
        # Additional heuristic: repeated special characters or boundary phrases
        boundary_phrases = [
            r"---\s*system",
            r"<\s*system\s*>",
            r"\[\s*system\s*\]",
            r"user\s*:\s*\n\s*assistant\s*:",
        ]
        for phrase in boundary_phrases:
            if re.search(phrase, text_lower):
                matched.append(f"boundary_pattern:{phrase}")
        
        return len(matched) > 0, matched
    
    def _detect_pii(self, text: str) -> Tuple[bool, List[str], List[Tuple[str, str]]]:
        """Detect PII in text.
        
        Returns:
            Tuple of (has_pii, pii_types, list_of_matches).
        """
        patterns = {
            "credit_card": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
            "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
            "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            "phone": r"\b(?:\+?\d{1,3}[-.]?)?\(?\d{3}\)?[-.]?\d{3}[-.]?\d{4}\b",
            "api_key": r"\b(?:api[_-]?key|token|secret|password)\s*[:=]\s*\S+",
        }
        
        found_types = []
        all_matches = []
        
        for pii_type, pattern in patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                found_types.append(pii_type)
                all_matches.append((pii_type, match.group()))
        
        return len(found_types) > 0, list(set(found_types)), all_matches
    
    def _redact_pii(self, text: str, matches: List[Tuple[str, str]]) -> str:
        """Redact detected PII from text.
        
        Args:
            text: Original text.
            matches: List of (pii_type, matched_string) tuples.
            
        Returns:
            Text with PII redacted.
        """
        redacted = text
        for pii_type, match_str in matches:
            replacement = f"[{pii_type.upper()}_REDACTED]"
            redacted = redacted.replace(match_str, replacement)
        return redacted
    
    def sanitize(self, text: str) -> str:
        """Sanitize text by removing potentially harmful content.
        
        Args:
            text: Input text.
            
        Returns:
            Sanitized text.
        """
        # Remove control characters except newlines and tabs
        sanitized = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)
        # Normalize excessive whitespace
        sanitized = re.sub(r"\n{4,}", "\n\n\n", sanitized)
        sanitized = re.sub(r" {4,}", " ", sanitized)
        return sanitized.strip()
