"""
Intent detection and domain routing.

Handles:
- Primary and secondary intent classification
- Compound request detection
- Domain routing (which company/support site)
- Cross-domain detection
"""

import re
from typing import Dict, List, Optional, Tuple

from .config_loader import get_config
from .models import DomainRoute, IntentResult


class IntentDetector:
    """Detect user intent from ticket text."""
    
    # Intent keyword patterns
    INTENT_PATTERNS = {
        "how_to": [
            r"how\s+(?:do|can|to)",
            r"where\s+(?:can|do)",
            r"what\s+is",
            r"help\s+(?:me|with)",
            r"guide",
            r"tutorial",
            r"steps?\s+(?:to|for)",
        ],
        "problem_report": [
            r"(?:not?\s+)?working",
            r"(?:not?\s+)?able\s+to",
            r"error",
            r"bug",
            r"issue",
            r"broken",
            r"failed",
            r"problem",
            r"something\s+wrong",
        ],
        "account_access": [
            r"(?:can'?t|cannot|unable\s+to)\s+(?:log\s+in|sign\s+in|access)",
            r"locked\s+out",
            r"forgot\s+(?:password|username)",
            r"reset\s+password",
            r"account\s+(?:locked|suspended|disabled)",
            r"verification",
            r"authenticate",
        ],
        "billing": [
            r"bill",
            r"charg(?:e|ed|ing)",
            r"payment",
            r"refund",
            r"subscription",
            r"invoice",
            r"overcharged",
            r"(?:unauthorized|unexpected)\s+charge",
            r"cancel\s+(?:plan|subscription)",
        ],
        "security": [
            r"hack",
            r"breach",
            r"unauthorized",
            r"suspicious",
            r"fraud",
            r"compromised",
            r"stolen",
            r"phishing",
            r"malware",
        ],
        "feature_request": [
            r"(?:would\s+like|want)\s+to\s+(?:see|have|add)",
            r"feature\s+request",
            r"suggestion",
            r"it\s+would\s+be\s+nice",
            r"please\s+add",
            r"missing\s+feature",
            r"enhancement",
        ],
        "complaint": [
            r"(?:unhappy|disappointed|frustrated|terrible|awful|worst)",
            r"complaint",
            r"(?:very|extremely)\s+(?:bad|poor|disappointing)",
            r"not\s+acceptable",
            r"ridiculous",
        ],
        "information_request": [
            r"(?:tell|inform)\s+me\s+about",
            r"what\s+(?:are|is)\s+(?:the|your)",
            r"explain",
            r"clarify",
            r"question\s+about",
        ],
    }
    
    def __init__(self):
        self.config = get_config()
    
    def detect(self, text: str, subject: Optional[str] = None) -> IntentResult:
        """Detect intent from ticket text.
        
        Args:
            text: Main ticket body.
            subject: Optional subject line.
            
        Returns:
            IntentResult with detected intents.
        """
        combined = f"{subject or ''} {text}".lower()
        
        # Score each intent
        intent_scores = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, combined)
                score += len(matches) * 10  # Base score per match
            if score > 0:
                intent_scores[intent] = score
        
        # Detect compound requests
        is_compound = self._detect_compound(combined, intent_scores)
        
        # Get sorted intents
        sorted_intents = sorted(intent_scores.items(), key=lambda x: x[1], reverse=True)
        
        if not sorted_intents:
            return IntentResult(
                primary_intent="unknown",
                confidence=0.0,
                is_compound=False,
            )
        
        primary = sorted_intents[0][0]
        secondary = [i[0] for i in sorted_intents[1:] if i[1] >= sorted_intents[0][1] * 0.5]
        
        # Calculate confidence
        total_score = sum(intent_scores.values())
        confidence = sorted_intents[0][1] / total_score if total_score > 0 else 0.0
        
        return IntentResult(
            primary_intent=primary,
            secondary_intents=secondary,
            confidence=min(confidence * 1.5, 1.0),  # Scale up
            is_compound=is_compound,
        )
    
    def _detect_compound(self, text: str, intent_scores: Dict[str, float]) -> bool:
        """Detect if this is a compound request with multiple intents."""
        # Count significant intents
        significant = sum(1 for s in intent_scores.values() if s >= 10)
        
        # Check for conjunctions that join requests
        conjunctions = r"\b(and also|additionally|furthermore|also|plus|besides|moreover)\b"
        has_conjunctions = bool(re.search(conjunctions, text))
        
        # Check for multiple sentences with different intents
        sentences = re.split(r'[.!?]+', text)
        
        return significant >= 2 or (has_conjunctions and significant >= 2) or len([s for s in sentences if len(s.strip()) > 10]) >= 3


class DomainRouter:
    """Route tickets to the correct support domain."""
    
    # Domain-specific keywords
    DOMAIN_KEYWORDS = {
        "HackerRank": [
            r"hackerrank",
            r"hr\s+platform",
            r"assessment",
            r"coding\s+(?:test|challenge|interview)",
            r"candidate",
            r"recruiter",
            r"work\s+sample",
            r"pair\s+programming",
            r"codepair",
            r"interview\s+studio",
            r"plagiarism",
            r"proctoring",
            r"test\s+case",
            r"submission",
            r"leaderboard",
            r"badge",
            r"certification",
        ],
        "Claude": [
            r"\bclaude\b",
            r"anthropic",
            r"api\s+key",
            r"llm",
            r"ai\s+model",
            r"token\s+limit",
            r"context\s+window",
            r"prompt",
            r"conversation",
            r"chat",
            r"sonnet",
            r"haiku",
            r"opus",
            r"constitutional\s+ai",
            r"safety",
            r"alignment",
        ],
        "Visa": [
            r"\bvisa\b",
            r"card",
            r"payment",
            r"transaction",
            r"merchant",
            r"chargeback",
            r"dispute",
            r"authorization",
            r"settlement",
            r"acquirer",
            r"issuer",
            r"bin",
            r"pci",
            r"3d\s+secure",
            r"verified\s+by\s+visa",
            r"contactless",
            r"tap\s+to\s+pay",
            r"chip",
            r"pin",
        ],
    }
    
    def route(self, text: str, subject: Optional[str] = None, explicit_company: Optional[str] = None) -> DomainRoute:
        combined = f"{subject or ''} {text}".lower()

        if explicit_company:
            normalized = explicit_company.strip()
            for domain_key in self.DOMAIN_KEYWORDS:
                if domain_key.lower() == normalized.lower():
                    return DomainRoute(
                        primary_domain=domain_key,
                        confidence=0.9,
                        is_cross_domain=False,
                    )
        
        # Score each domain
        domain_scores = {}
        for domain, patterns in self.DOMAIN_KEYWORDS.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, combined)
                score += len(matches) * 10
            domain_scores[domain] = score
        
        # Check for cross-domain mentions
        significant_domains = [d for d, s in domain_scores.items() if s >= 10]
        is_cross_domain = len(significant_domains) >= 2
        
        # Sort by score
        sorted_domains = sorted(domain_scores.items(), key=lambda x: x[1], reverse=True)
        
        if not sorted_domains or sorted_domains[0][1] == 0:
            # No clear domain - generic or needs inference
            return DomainRoute(
                primary_domain="generic",
                confidence=0.3,
                is_cross_domain=False,
            )
        
        primary = sorted_domains[0][0]
        secondary = [d for d, s in sorted_domains[1:] if s >= sorted_domains[0][1] * 0.3]
        
        # Calculate confidence
        total_score = sum(domain_scores.values())
        confidence = sorted_domains[0][1] / total_score if total_score > 0 else 0.0
        
        return DomainRoute(
            primary_domain=primary,
            secondary_domains=secondary,
            confidence=min(confidence * 1.5, 1.0),
            is_cross_domain=is_cross_domain,
        )


class ProductAreaClassifier:
    """Classify ticket into product area."""
    
    AREA_PATTERNS = {
        "HackerRank": {
            "Assessments": [r"assessment", r"test", r"quiz", r"evaluation", r"screening"],
            "Interviews": [r"interview", r"codepair", r"live\s+coding", r"panel"],
            "Platform": [r"platform", r"website", r"dashboard", r"navigation", r"ui"],
            "Billing": [r"bill", r"payment", r"subscription", r"plan", r"pricing"],
            "Account": [r"account", r"profile", r"login", r"sign\s+in", r"password"],
            "API": [r"api", r"integration", r"webhook", r"sdk"],
            "Content": [r"challenge", r"question", r"problem", r"test\s+case", r"editorial"],
        },
        "Claude": {
            "API": [r"api", r"integration", r"endpoint", r"request", r"key"],
            "Console": [r"console", r"dashboard", r"web\s+interface", r"ui"],
            "Billing": [r"bill", r"payment", r"usage", r"credit", r"pricing", r"plan"],
            "Account": [r"account", r"profile", r"login", r"sign\s+in", r"organization"],
            "Safety": [r"safety", r"harm", r"content\s+policy", r"moderation"],
            "Features": [r"feature", r"capability", r"functionality", r"model"],
        },
        "Visa": {
            "Payments": [r"payment", r"transaction", r"processing", r"authorization"],
            "Security": [r"security", r"authentication", r"verification", r"3d\s+secure"],
            "Fraud": [r"fraud", r"suspicious", r"unauthorized", r"chargeback", r"dispute"],
            "Cards": [r"card", r"credit", r"debit", r"prepaid", r"virtual\s+card"],
            "Merchants": [r"merchant", r"acquirer", r"acceptance", r"point\s+of\s+sale"],
            "Account": [r"account", r"service", r"profile", r"login"],
        },
    }
    
    def classify(self, text: str, domain: str) -> str:
        """Classify into product area for given domain.
        
        Args:
            text: Ticket text.
            domain: Identified domain.
            
        Returns:
            Product area string.
        """
        text_lower = text.lower()
        
        # Get patterns for domain
        patterns = self.AREA_PATTERNS.get(domain, {})
        if not patterns:
            return "General"
        
        # Score each area
        area_scores = {}
        for area, keywords in patterns.items():
            score = 0
            for kw in keywords:
                matches = re.findall(kw, text_lower)
                score += len(matches) * 10
            area_scores[area] = score
        
        # Return highest scoring area
        if area_scores:
            best_area = max(area_scores.items(), key=lambda x: x[1])
            if best_area[1] > 0:
                return best_area[0]
        
        return "General"
