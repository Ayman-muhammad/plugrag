
"""Tests for pure retrieval evaluation metrics."""

import pytest

from plugrag.application.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

RETRIEVED = ["chunk-a", "chunk-b", "chunk-c", "chunk-d"]
RELEVANT = {"chunk-b", "chunk-d"}


class TestPrecisionAtK:
    def test_calculates_precision_at_k(self):
        assert precision_at_k(RETRIEVED, RELEVANT, 4) == 0.5

    def test_uses_only_top_k_results(self):
        assert precision_at_k(RETRIEVED, RELEVANT, 2) == 0.5

    def test_uses_k_as_denominator_when_fewer_results_returned(self):
        assert precision_at_k(["chunk-b"], RELEVANT, 5) == 0.2

    def test_returns_zero_when_no_results_are_relevant(self):
        assert precision_at_k(["chunk-x", "chunk-y"], RELEVANT, 2) == 0.0

    def test_returns_zero_for_empty_retrieval_results(self):
        assert precision_at_k([], RELEVANT, 5) == 0.0


class TestRecallAtK:
    def test_calculates_recall_at_k(self):
        assert recall_at_k(RETRIEVED, RELEVANT, 4) == 1.0

    def test_calculates_partial_recall(self):
        assert recall_at_k(RETRIEVED, RELEVANT, 2) == 0.5

    def test_returns_zero_when_no_relevant_chunks_are_retrieved(self):
        assert recall_at_k(["chunk-x", "chunk-y"], RELEVANT, 2) == 0.0

    def test_returns_zero_for_empty_retrieval_results(self):
        assert recall_at_k([], RELEVANT, 5) == 0.0


class TestReciprocalRankAtK:
    def test_returns_reciprocal_rank_of_first_relevant_result(self):
        assert reciprocal_rank_at_k(RETRIEVED, RELEVANT, 4) == 0.5

    def test_returns_one_when_first_result_is_relevant(self):
        assert reciprocal_rank_at_k(
            ["chunk-d", "chunk-a"],
            RELEVANT,
            2,
        ) == 1.0

    def test_returns_zero_when_no_relevant_result_is_in_top_k(self):
        assert reciprocal_rank_at_k(
            ["chunk-x", "chunk-a", "chunk-b"],
            RELEVANT,
            2,
        ) == 0.0

    def test_returns_zero_for_empty_retrieval_results(self):
        assert reciprocal_rank_at_k([], RELEVANT, 5) == 0.0


class TestMetricValidation:
    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    @pytest.mark.parametrize("invalid_k", [0, -1])
    def test_rejects_non_positive_k(self, metric, invalid_k):
        with pytest.raises(ValueError):
            metric(RETRIEVED, RELEVANT, invalid_k)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    @pytest.mark.parametrize("invalid_k", [True, 1.5, "5"])
    def test_rejects_non_integer_k(self, metric, invalid_k):
        with pytest.raises(TypeError):
            metric(RETRIEVED, RELEVANT, invalid_k)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    def test_rejects_empty_ground_truth(self, metric):
        with pytest.raises(ValueError):
            metric(RETRIEVED, set(), 3)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    def test_rejects_duplicate_retrieved_ids(self, metric):
        with pytest.raises(ValueError):
            metric(["chunk-a", "chunk-a"], RELEVANT, 2)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    def test_rejects_duplicate_relevant_ids(self, metric):
        with pytest.raises(ValueError):
            metric(RETRIEVED, ["chunk-a", "chunk-a"], 2)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    def test_rejects_invalid_retrieved_id(self, metric):
        with pytest.raises(ValueError):
            metric(["chunk-a", ""], RELEVANT, 2)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    def test_rejects_invalid_relevant_id(self, metric):
        with pytest.raises(ValueError):
            metric(RETRIEVED, {"chunk-a", ""}, 2)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    def test_rejects_string_instead_of_retrieved_sequence(self, metric):
        with pytest.raises(TypeError):
            metric("chunk-a", RELEVANT, 1)

    @pytest.mark.parametrize("metric", [
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
    ])
    def test_rejects_string_instead_of_relevant_collection(self, metric):
        with pytest.raises(TypeError):
            metric(RETRIEVED, "chunk-a", 1)
