"""
Evaluation framework for the triage agent.

Provides:
- Accuracy metrics (precision, recall, F1)
- Per-company breakdown
- Confusion matrix
- Regression testing
"""

from typing import Dict, List, Optional

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from .models import EvaluationMetrics, TicketInput, TriageResult
from .pipeline import TriagePipeline


class Evaluator:
    """Evaluate triage agent performance."""
    
    def __init__(self, pipeline: TriagePipeline):
        self.pipeline = pipeline
    
    def evaluate_dataframe(self, df: pd.DataFrame) -> EvaluationMetrics:
        """Evaluate against a DataFrame with expected outputs.
        
        Expected columns in df:
        - issue: ticket body
        - subject: optional subject
        - company: optional company
        - expected_status: expected status (replied/escalated)
        - expected_product_area: expected product area
        - expected_request_type: expected request type
        
        Args:
            df: DataFrame with test cases.
            
        Returns:
            EvaluationMetrics.
        """
        predictions = []
        expected_statuses = []
        expected_areas = []
        expected_types = []
        
        company_results: Dict[str, List[Dict]] = {}
        
        for idx, row in df.iterrows():
            # Create ticket
            ticket = TicketInput(
                issue=str(row.get("issue", "")),
                subject=str(row.get("subject", "")) if pd.notna(row.get("subject")) else None,
                company=str(row.get("company", "")) if pd.notna(row.get("company")) else None,
            )
            
            # Process
            result = self.pipeline.process(ticket, ticket_id=str(idx))
            predictions.append(result)
            
            # Collect expected values
            exp_status = row.get("expected_status", "")
            exp_area = row.get("expected_product_area", "")
            exp_type = row.get("expected_request_type", "")
            
            if pd.notna(exp_status):
                expected_statuses.append(exp_status)
            if pd.notna(exp_area):
                expected_areas.append(exp_area)
            if pd.notna(exp_type):
                expected_types.append(exp_type)
            
            # Track by company
            company = ticket.company or "unknown"
            if company not in company_results:
                company_results[company] = []
            
            company_results[company].append({
                "predicted_status": result.status.value,
                "expected_status": exp_status if pd.notna(exp_status) else None,
                "predicted_area": result.product_area,
                "expected_area": exp_area if pd.notna(exp_area) else None,
                "predicted_type": result.request_type.value,
                "expected_type": exp_type if pd.notna(exp_type) else None,
            })
        
        # Calculate overall metrics
        metrics = self._calculate_metrics(predictions, expected_statuses)
        
        # Per-company breakdown
        per_company = {}
        for company, results in company_results.items():
            company_metrics = self._calculate_company_metrics(results)
            if company_metrics:
                per_company[company] = company_metrics
        
        metrics.per_company = per_company
        
        # Confusion matrix
        if expected_statuses:
            y_true = expected_statuses
            y_pred = [p.status.value for p in predictions]
            labels = sorted(list(set(y_true + y_pred)))
            
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            cm_dict = {}
            for i, true_label in enumerate(labels):
                cm_dict[true_label] = {}
                for j, pred_label in enumerate(labels):
                    cm_dict[true_label][pred_label] = int(cm[i, j])
            
            metrics.confusion_matrix = cm_dict
        
        return metrics
    
    def evaluate_predictions(
        self,
        predictions: List[TriageResult],
        expected: List[Dict],
    ) -> EvaluationMetrics:
        """Evaluate pre-generated predictions against expected values.
        
        Args:
            predictions: List of TriageResults.
            expected: List of dicts with expected_status, expected_product_area, etc.
            
        Returns:
            EvaluationMetrics.
        """
        expected_statuses = [e.get("status", e.get("expected_status", "")) for e in expected]
        
        metrics = self._calculate_metrics(predictions, expected_statuses)
        
        # Confusion matrix
        if expected_statuses:
            y_true = expected_statuses
            y_pred = [p.status.value for p in predictions]
            labels = sorted(list(set(y_true + y_pred)))
            
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            cm_dict = {}
            for i, true_label in enumerate(labels):
                cm_dict[true_label] = {}
                for j, pred_label in enumerate(labels):
                    cm_dict[true_label][pred_label] = int(cm[i, j])
            
            metrics.confusion_matrix = cm_dict
        
        return metrics
    
    def _calculate_metrics(
        self,
        predictions: List[TriageResult],
        expected_statuses: List[str],
    ) -> EvaluationMetrics:
        """Calculate overall metrics."""
        metrics = EvaluationMetrics()
        
        # Basic stats
        total = len(predictions)
        escalated = sum(1 for p in predictions if p.status.value == "escalated")
        metrics.escalation_rate = escalated / total if total > 0 else 0
        metrics.avg_confidence = sum(p.confidence.overall for p in predictions) / total if total > 0 else 0
        
        # Compare with expected
        if expected_statuses and len(expected_statuses) == len(predictions):
            y_true = expected_statuses
            y_pred = [p.status.value for p in predictions]
            
            # Filter out empty expected values
            valid_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t]
            if valid_pairs:
                y_true_f, y_pred_f = zip(*valid_pairs)
                
                try:
                    metrics.accuracy = sum(1 for t, p in zip(y_true_f, y_pred_f) if t == p) / len(y_true_f)
                    metrics.precision = precision_score(y_true_f, y_pred_f, average="weighted", zero_division=0)
                    metrics.recall = recall_score(y_true_f, y_pred_f, average="weighted", zero_division=0)
                    metrics.f1_score = f1_score(y_true_f, y_pred_f, average="weighted", zero_division=0)
                except Exception:
                    # Fallback: simple accuracy
                    metrics.accuracy = sum(1 for t, p in zip(y_true_f, y_pred_f) if t == p) / len(y_true_f)
                    metrics.precision = metrics.accuracy
                    metrics.recall = metrics.accuracy
                    metrics.f1_score = metrics.accuracy
        
        return metrics
    
    def _calculate_company_metrics(self, results: List[Dict]) -> Optional[Dict]:
        """Calculate metrics for a single company."""
        # Filter valid comparisons
        valid = [r for r in results if r.get("expected_status")]
        if not valid:
            return None
        
        correct = sum(1 for r in valid if r["predicted_status"] == r["expected_status"])
        accuracy = correct / len(valid) if valid else 0
        
        # Product area accuracy
        valid_areas = [r for r in results if r.get("expected_area")]
        area_correct = sum(1 for r in valid_areas if r["predicted_area"] == r["expected_area"])
        area_accuracy = area_correct / len(valid_areas) if valid_areas else 0
        
        # Request type accuracy
        valid_types = [r for r in results if r.get("expected_type")]
        type_correct = sum(1 for r in valid_types if r["predicted_type"] == r["expected_type"])
        type_accuracy = type_correct / len(valid_types) if valid_types else 0
        
        return {
            "accuracy": accuracy,
            "product_area_accuracy": area_accuracy,
            "request_type_accuracy": type_accuracy,
            "sample_size": len(valid),
        }


class RegressionSuite:
    """Regression test suite for known-good cases."""
    
    def __init__(self, pipeline: TriagePipeline):
        self.pipeline = pipeline
        self.test_cases: List[Dict] = []
    
    def add_test_case(
        self,
        ticket: TicketInput,
        expected_status: str,
        expected_product_area: Optional[str] = None,
        expected_request_type: Optional[str] = None,
        description: str = "",
    ):
        """Add a regression test case."""
        self.test_cases.append({
            "ticket": ticket,
            "expected_status": expected_status,
            "expected_product_area": expected_product_area,
            "expected_request_type": expected_request_type,
            "description": description,
        })
    
    def run(self) -> Dict:
        """Run regression tests.
        
        Returns:
            Dict with pass/fail results.
        """
        results = {
            "total": len(self.test_cases),
            "passed": 0,
            "failed": 0,
            "failures": [],
        }
        
        for tc in self.test_cases:
            result = self.pipeline.process(tc["ticket"])
            
            passed = True
            failures = []
            
            if result.status.value != tc["expected_status"]:
                passed = False
                failures.append(f"Status: expected {tc['expected_status']}, got {result.status.value}")
            
            if tc.get("expected_product_area") and result.product_area != tc["expected_product_area"]:
                passed = False
                failures.append(f"Product area: expected {tc['expected_product_area']}, got {result.product_area}")
            
            if tc.get("expected_request_type") and result.request_type.value != tc["expected_request_type"]:
                passed = False
                failures.append(f"Request type: expected {tc['expected_request_type']}, got {result.request_type.value}")
            
            if passed:
                results["passed"] += 1
            else:
                results["failed"] += 1
                results["failures"].append({
                    "description": tc.get("description", ""),
                    "failures": failures,
                    "ticket": tc["ticket"].issue[:100],
                })
        
        return results
