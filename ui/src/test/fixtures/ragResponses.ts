import type { RAGQueryResponse } from "../../features/rag/types/rag";

export const completedResponse: RAGQueryResponse = {
  status: "completed",
  duration_ms: 842,
  answer: "PlugRAG retrieves relevant evidence before generating an answer.",
  generation: {
    status: "completed",
    duration_ms: 510,
    model_name: "qwen2.5:0.5b",
    completion_status: "completed",
    finish_reason: "stop",
    usage: {
      input_tokens: 420,
      output_tokens: 68
    }
  },
  evidence: [
    {
      chunk_id: "chunk-001",
      document_id: "doc-001",
      source: "architecture.md",
      content: "PlugRAG uses a modular retrieval pipeline.",
      score: 0.9234,
      chunk_index: 2,
      start_char: 120,
      end_char: 175,
      retrieval_position: 1,
      metadata: {
        document_type: "technical",
        verified: true,
        revision: 3
      }
    }
  ],
  excluded_evidence: [
    {
      chunk_id: "chunk-002",
      retrieval_position: 2,
      reason: "exceeds_budget",
      token_count: 850
    }
  ],
  context: {
    token_count: 1000,
    max_tokens: 4000,
    counter_id: "qwen-tokenizer",
    is_exact: true,
    retrieved_count: 2,
    selected_count: 1,
    excluded_count: 1
  },
  failure: null
};

export const incompleteResponse: RAGQueryResponse = {
  ...completedResponse,
  status: "incomplete",
  answer: "The available evidence provides a partial answer.",
  generation: {
    ...completedResponse.generation!,
    status: "incomplete",
    completion_status: "incomplete",
    finish_reason: "length"
  },
  failure: {
    stage: "generation",
    code: "rag_operation_failed",
    message: "Generation did not finish within the available output budget."
  }
};

export const noEvidenceResponse: RAGQueryResponse = {
  status: "no_evidence",
  duration_ms: 120,
  answer: null,
  generation: null,
  evidence: [],
  excluded_evidence: [],
  context: null,
  failure: null
};

export const failedResponse: RAGQueryResponse = {
  status: "failed",
  duration_ms: 95,
  answer: null,
  generation: null,
  evidence: [],
  excluded_evidence: [],
  context: null,
  failure: {
    stage: "retrieval",
    code: "rag_operation_failed",
    message: "The retrieval operation could not be completed."
  }
};
