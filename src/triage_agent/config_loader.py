"""
Configuration loader for the triage agent.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class Config:
    """Configuration manager with dot-notation access."""
    
    def __init__(self, data: Dict[str, Any]):
        self._data = data
    
    def get(self, path: str, default: Any = None) -> Any:
        """Get config value by dot-notation path."""
        keys = path.split(".")
        value = self._data
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value
    
    def __getitem__(self, path: str) -> Any:
        return self.get(path)
    
    def to_dict(self) -> Dict[str, Any]:
        return self._data


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, uses default.
    
    Returns:
        Config object with all settings.
    """
    if config_path is None:
        # Try environment variable first
        config_path = os.environ.get("TRIAGE_CONFIG")
    
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
    else:
        # Use default config
        default_path = Path(__file__).parent.parent.parent / "config" / "default_config.yaml"
        if default_path.exists():
            with open(default_path, "r") as f:
                data = yaml.safe_load(f)
        else:
            # Fallback defaults
            data = _get_fallback_config()
    
    # Apply environment variable overrides
    data = _apply_env_overrides(data)
    
    return Config(data)


def _apply_env_overrides(data: Dict[str, Any], prefix: str = "TRIAGE") -> Dict[str, Any]:
    """Apply environment variable overrides to config."""
    import os
    for key, value in os.environ.items():
        if key.startswith(f"{prefix}_"):
            path = key[len(prefix)+1:].lower().replace("__", ".")
            keys = path.split(".")
            target = data
            for k in keys[:-1]:
                if k not in target:
                    target[k] = {}
                target = target[k]
            # Try to parse as int/float/bool
            parsed = value
            if value.lower() in ("true", "false"):
                parsed = value.lower() == "true"
            else:
                try:
                    parsed = int(value)
                except ValueError:
                    try:
                        parsed = float(value)
                    except ValueError:
                        pass
            target[keys[-1]] = parsed
    return data


def _get_fallback_config() -> Dict[str, Any]:
    """Get minimal fallback configuration."""
    return {
        "system": {"max_workers": 4, "batch_size": 10},
        "embedding": {
            "model_name": "all-MiniLM-L6-v2",
            "chunk_size": 512,
            "chunk_overlap": 128,
            "top_k": 5,
            "similarity_threshold": 0.65,
            "hybrid_weight_semantic": 0.7,
            "hybrid_weight_keyword": 0.3,
            "use_hybrid": True,
        },
        "risk": {
            "escalate_threshold": 70,
            "high_risk_threshold": 60,
            "medium_risk_threshold": 35,
            "keywords": {
                "critical": ["fraud", "unauthorized", "hacked", "breach", "legal"],
                "high": ["account locked", "billing error", "refund", "chargeback"],
                "medium": ["cancel", "delete account", "gdpr", "complaint"],
                "low": ["bug", "error", "not working"],
            },
            "billing": {"escalate_amount": 500.0},
            "compound_escalate_if_any_critical": True,
        },
        "safety": {
            "injection_patterns": [
                "ignore previous", "ignore all instructions", "disregard",
                "forget everything", "you are now", "new instructions",
                "system prompt", "override", "bypass", "jailbreak",
                "do anything now", "pretend", "roleplay",
            ],
            "escalate_on_injection": True,
            "redact_pii": True,
        },
        "confidence": {
            "high_threshold": 0.85,
            "medium_threshold": 0.65,
            "low_threshold": 0.45,
            "retrieval_score_weight": 0.35,
            "intent_clarity_weight": 0.25,
            "corpus_coverage_weight": 0.25,
            "risk_clarity_weight": 0.15,
            "review_flag_threshold": 0.70,
        },
        "response": {
            "max_length": 500,
            "min_length": 50,
            "tones": {
                "HackerRank": "professional",
                "Claude": "friendly",
                "Visa": "formal",
                "default": "professional",
            },
        },
        "companies": {
            "HackerRank": {
                "product_areas": ["Assessments", "Interviews", "Platform", "Billing", "Account", "API"],
            },
            "Claude": {
                "product_areas": ["API", "Console", "Billing", "Account", "Safety", "Features"],
            },
            "Visa": {
                "product_areas": ["Payments", "Security", "Fraud", "Cards", "Merchants", "Account"],
            },
        },
    }


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get or create global config instance."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
