"""
Data Validation — Great Expectations integration for schema validation.

Validates incoming documents before embedding to ensure the vector index
stays consistent with source content. Prevents corrupted or malformed
data from entering the pipeline.
"""

import logging
from typing import List, Dict, Any, Tuple
from src.ingestion import Document, load_config

logger = logging.getLogger(__name__)


class DataValidator:
    """
    Validates document data quality before embedding.

    Uses a lightweight validation framework inspired by Great Expectations.
    In production, this integrates directly with the GE library for
    full expectation suite management.
    """

    def __init__(self):
        self.expectations = []
        self.validation_results = []

    def add_expectation(self, field: str, expectation_type: str, **kwargs):
        """Add a validation expectation."""
        self.expectations.append({
            "field": field,
            "type": expectation_type,
            **kwargs,
        })

    def load_expectations_from_config(self, config_path: str = "config.yaml"):
        """Load validation expectations from pipeline config."""
        config = load_config(config_path)
        validation_cfg = config.get("validation", {})

        if not validation_cfg.get("enabled", False):
            logger.info("Validation is disabled in config.")
            return

        for exp in validation_cfg.get("expectations", []):
            self.add_expectation(
                field=exp["column"],
                expectation_type=exp["type"],
                min_value=exp.get("min_value"),
                max_value=exp.get("max_value"),
            )
        logger.info(f"Loaded {len(self.expectations)} expectations from config.")

    def validate_documents(
        self, documents: List[Document]
    ) -> Tuple[List[Document], Dict[str, Any]]:
        """
        Validate a list of documents against all expectations.

        Returns:
            Tuple of (valid_documents, validation_report)
        """
        valid_docs = []
        invalid_docs = []
        results = {
            "total_documents": len(documents),
            "expectations_checked": len(self.expectations),
            "failures": [],
        }

        for doc in documents:
            doc_valid = True
            doc_failures = []

            for exp in self.expectations:
                passed, message = self._check_expectation(doc, exp)
                if not passed:
                    doc_valid = False
                    doc_failures.append({
                        "document": doc.metadata.get("source", "unknown"),
                        "expectation": exp["type"],
                        "field": exp["field"],
                        "message": message,
                    })

            if doc_valid:
                valid_docs.append(doc)
            else:
                invalid_docs.append(doc)
                results["failures"].extend(doc_failures)

        results["valid_count"] = len(valid_docs)
        results["invalid_count"] = len(invalid_docs)
        results["success"] = len(invalid_docs) == 0
        results["success_rate"] = (
            f"{len(valid_docs) / len(documents) * 100:.1f}%"
            if documents else "N/A"
        )

        if invalid_docs:
            logger.warning(
                f"Validation: {len(invalid_docs)}/{len(documents)} documents failed"
            )
        else:
            logger.info(
                f"Validation passed: all {len(documents)} documents are valid"
            )

        return valid_docs, results

    def _check_expectation(
        self, document: Document, expectation: Dict[str, Any]
    ) -> Tuple[bool, str]:
        """Check a single expectation against a document."""
        field = expectation["field"]
        exp_type = expectation["type"]

        # Get field value
        if field == "text":
            value = document.text
        else:
            value = document.metadata.get(field)

        # Run expectation check
        if exp_type == "expect_column_values_to_not_be_null":
            if value is None or (isinstance(value, str) and not value.strip()):
                return False, f"Field '{field}' is null or empty"
            return True, "OK"

        elif exp_type == "expect_column_value_lengths_to_be_between":
            if value is None:
                return False, f"Field '{field}' is null"
            length = len(str(value))
            min_val = expectation.get("min_value", 0)
            max_val = expectation.get("max_value", float("inf"))
            if not (min_val <= length <= max_val):
                return False, (
                    f"Field '{field}' length {length} is outside "
                    f"range [{min_val}, {max_val}]"
                )
            return True, "OK"

        elif exp_type == "expect_column_values_to_be_in_set":
            allowed = expectation.get("value_set", [])
            if value not in allowed:
                return False, f"Field '{field}' value '{value}' not in {allowed}"
            return True, "OK"

        else:
            logger.warning(f"Unknown expectation type: {exp_type}")
            return True, "Skipped (unknown type)"


def validate_before_embedding(
    documents: List[Document],
    config_path: str = "config.yaml",
) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Convenience function: validate documents using config expectations.
    Returns only valid documents and a validation report.
    """
    validator = DataValidator()
    validator.load_expectations_from_config(config_path)
    return validator.validate_documents(documents)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.ingestion import run_ingestion

    chunks = run_ingestion()
    valid_chunks, report = validate_before_embedding(chunks)

    print(f"\n{'=' * 60}")
    print(f"Validation Report")
    print(f"{'=' * 60}")
    print(f"Total documents:     {report['total_documents']}")
    print(f"Valid:               {report['valid_count']}")
    print(f"Invalid:             {report['invalid_count']}")
    print(f"Success rate:        {report['success_rate']}")
    print(f"Expectations checked: {report['expectations_checked']}")

    if report["failures"]:
        print(f"\nFailures:")
        for f in report["failures"]:
            print(f"  - {f['document']}: {f['message']}")
