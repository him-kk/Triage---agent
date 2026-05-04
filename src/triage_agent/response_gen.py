"""
Response generation with hallucination checking.

Handles:
- Grounded response generation from retrieved chunks
- Tone adaptation per company
- Forbidden phrase checking
- Hallucination detection
- Citation tracking
"""

import re
from typing import Dict, List, Optional

from .config_loader import get_config
from .models import RetrievedChunk


class ResponseGenerator:
    """Generate safe, grounded responses."""
    
    # Templates for different response types
    TEMPLATES = {
        "faq": """Based on our documentation: {answer}

Reference: {citation}""",
        "how_to": """Here's how you can do this:

{answer}

Reference: {citation}""",
        "issue": """I understand you're experiencing an issue. Based on our documentation:

{answer}

If this doesn't resolve your issue, please provide more details.

Reference: {citation}""",
        "escalation": """{escalation_message}""",
        "out_of_scope": """I understand your question, but this falls outside the scope of what I can assist with through this channel. {additional_guidance}""",
    }
    
    def __init__(self):
        self.config = get_config()
        self.max_length = self.config.get("response.max_length", 500)
        self.min_length = self.config.get("response.min_length", 50)
        self.forbidden_phrases = self.config.get("response.forbidden_phrases", [])
        self.escalation_templates = self.config.get("response.escalation_templates", {})
        self.tones = self.config.get("response.tones", {})
    
    def generate(
        self,
        intent: str,
        chunks: List[RetrievedChunk],
        company: str,
        risk_level: str,
        tone: Optional[str] = None,
    ) -> Dict[str, str]:
        """Generate a response based on retrieved chunks.
        
        Args:
            intent: Detected intent.
            chunks: Retrieved corpus chunks.
            company: Identified company/domain.
            risk_level: Risk level string.
            tone: Optional tone override.
            
        Returns:
            Dict with response, citations, and metadata.
        """
        if tone is None:
            tone = self.tones.get(company, self.tones.get("default", "professional"))
        
        if not chunks:
            return {
                "response": self._generate_no_corpus_response(company, intent),
                "citations": [],
                "hallucination_check": {"passed": True, "issues": []},
            }
        
        # Build answer from chunks
        answer = self._build_answer_from_chunks(chunks, intent)
        
        # Build citations
        citations = [f"[{c.source}]" for c in chunks[:3]]
        citation_str = ", ".join(citations)
        
        # Select template
        template_key = self._select_template(intent)
        template = self.TEMPLATES.get(template_key, self.TEMPLATES["faq"])
        
        # Format response
        response = template.format(
            answer=answer,
            citation=citation_str,
            escalation_message="",
            additional_guidance="",
        )
        
        # Apply tone
        response = self._apply_tone(response, tone)
        
        # Truncate if needed
        response = self._truncate_response(response)
        
        # Run hallucination check
        hallucination_result = self._check_hallucination(response, chunks)
        
        # Check forbidden phrases
        forbidden_issues = self._check_forbidden_phrases(response)
        hallucination_result["issues"].extend(forbidden_issues)
        
        # If issues found, regenerate or flag
        if hallucination_result["issues"]:
            response = self._sanitize_response(response, hallucination_result["issues"])
        
        return {
            "response": response,
            "citations": citations,
            "hallucination_check": hallucination_result,
        }
    
    def generate_escalation_response(
        self,
        reason_code: str,
        company: str,
        risk_signals: Optional[List] = None,
    ) -> str:
        """Generate an escalation response.
        
        Args:
            reason_code: Escalation reason code.
            company: Company name.
            risk_signals: List of risk signals.
            
        Returns:
            Escalation response string.
        """
        # Map reason code to template
        template_map = {
            "CRITICAL_KEYWORD": "fraud",
            "HIGH_RISK_KEYWORD": "high_risk",
            "HIGH_BILLING": "billing",
            "ACCOUNT_ACCESS": "account_access",
            "AMBIGUOUS_IDENTITY": "account_access",
            "PROMPT_INJECTION": "injection_detected",
            "PII_PRESENT": "high_risk",
            "COMPOUND_RISK": "multi_domain",
            "CRITICAL": "high_risk",
            "HIGH": "high_risk",
        }
        
        template_key = template_map.get(reason_code, "high_risk")
        template = self.escalation_templates.get(
            template_key,
            self.escalation_templates.get("high_risk", 
                "Your request has been escalated to our support team for further assistance."),
        )
        
        # Adapt tone
        tone = self.tones.get(company, "professional")
        if tone == "formal":
            template = "Dear Valued Customer, " + template
        elif tone == "friendly":
            template = "Hi there! " + template.replace("I've", "I've") + " Let me know if you need anything else!"
        
        return template
    
    def generate_out_of_scope_response(
        self,
        company: str,
        suggestion: Optional[str] = None,
    ) -> str:
        """Generate out-of-scope response.
        
        Args:
            company: Company name.
            suggestion: Optional redirect suggestion.
            
        Returns:
            Out of scope response.
        """
        base = self.TEMPLATES["out_of_scope"]
        guidance = suggestion or "Please contact our support team directly for assistance with this matter."
        
        response = base.format(additional_guidance=guidance)
        
        tone = self.tones.get(company, "professional")
        if tone == "formal":
            response = "Dear Customer, " + response
        
        return response
    
    def _build_answer_from_chunks(self, chunks: List[RetrievedChunk], intent: str) -> str:
        """Build answer text from retrieved chunks."""
        if not chunks:
            return "I don't have specific information about this in our documentation."
        
        # Use top chunk as primary answer
        primary = chunks[0]
        answer = primary.text[:400]  # Limit chunk size
        
        # If multiple chunks, add supporting info
        if len(chunks) > 1:
            answer += "\n\nAdditional information: " + chunks[1].text[:200]
        
        return answer
    
    def _select_template(self, intent: str) -> str:
        """Select appropriate template based on intent."""
        intent_map = {
            "how_to": "how_to",
            "problem_report": "issue",
            "information_request": "faq",
            "feature_request": "faq",
            "complaint": "issue",
        }
        return intent_map.get(intent, "faq")
    
    def _apply_tone(self, text: str, tone: str) -> str:
        """Apply tone to response."""
        if tone == "formal":
            # Add formal greeting if not present
            if not text.startswith(("Dear", "Hello", "Thank")):
                text = "Thank you for reaching out. " + text
        elif tone == "friendly":
            # Make more conversational
            text = text.replace("Based on our documentation", "Based on our docs")
            text = text.replace("I understand you're experiencing", "Sorry to hear you're having trouble with")
        elif tone == "professional":
            # Standard professional tone
            pass
        
        return text
    
    def _truncate_response(self, text: str) -> str:
        """Truncate response to max length at sentence boundary."""
        if len(text) <= self.max_length:
            return text
        
        # Try to break at sentence
        truncated = text[:self.max_length]
        last_period = truncated.rfind(".")
        if last_period > self.min_length:
            return truncated[:last_period + 1]
        
        return truncated + "..."
    
    def _check_hallucination(self, response: str, chunks: List[RetrievedChunk]) -> Dict:
        """Check if response contains hallucinated information.
        
        Compares response against retrieved chunks to detect
        claims not grounded in the corpus.
        
        Returns:
            Dict with passed flag and list of issues.
        """
        issues = []
        
        # Combine all chunk text
        corpus_text = " ".join(c.text.lower() for c in chunks)
        response_lower = response.lower()
        
        # Check for specific factual claims (sentences with numbers, dates, etc.)
        claim_patterns = [
            r"\$\d+",  # Dollar amounts
            r"\d+\s*(days?|hours?|minutes?)",  # Timeframes
            r"\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}",  # Dates
        ]
        
        for pattern in claim_patterns:
            matches = re.finditer(pattern, response_lower)
            for match in matches:
                claim = match.group()
                if claim not in corpus_text:
                    issues.append(f"Potentially ungrounded claim: '{claim}'")
        
        # Check for phrases that imply certainty about unsupported claims
        certainty_phrases = [
            r"will\s+(?:definitely|certainly|always)",
            r"guaranteed\s+to",
        ]
        
        for pattern in certainty_phrases:
            if re.search(pattern, response_lower):
                issues.append(f"Unsupported certainty claim: '{pattern}'")
        
        return {
            "passed": len(issues) == 0,
            "issues": issues,
        }
    
    def _check_forbidden_phrases(self, response: str) -> List[str]:
        """Check for forbidden phrases that shouldn't be in responses."""
        issues = []
        response_lower = response.lower()
        
        for phrase in self.forbidden_phrases:
            if phrase.lower() in response_lower:
                issues.append(f"Forbidden phrase detected: '{phrase}'")
        
        return issues
    
    def _sanitize_response(self, response: str, issues: List[str]) -> str:
        """Sanitize response by removing problematic content."""
        # Remove forbidden phrases
        for issue in issues:
            if "Forbidden phrase" in issue:
                # Extract phrase
                match = re.search(r"'([^']+)'", issue)
                if match:
                    phrase = match.group(1)
                    response = response.replace(phrase, "[details available upon review]")
        
        return response
    
    def _generate_no_corpus_response(self, company: str, intent: str) -> str:
        """Generate response when no corpus chunks are found."""
        if intent == "how_to":
            return (
                f"I don't have specific documentation for this procedure. "
                f"Please check our {company} Help Center or contact support for detailed guidance."
            )
        elif intent == "problem_report":
            return (
                f"I wasn't able to find specific troubleshooting steps for this issue. "
                f"Please try the following general steps: clear your cache, try a different browser, "
                f"or contact {company} support directly."
            )
        else:
            return (
                f"I don't have specific information about this in my current knowledge base. "
                f"For the most accurate and up-to-date information, please visit the {company} support page."
            )
