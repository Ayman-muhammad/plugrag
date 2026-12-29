export type MetadataScalar = string | number | boolean;

export interface RAGQueryFilters {
  source?: string | null;
  document_id?: string | null;
  metadata?: Record<string, MetadataScalar>;
}

export interface RAGQueryRequest {
  query: string;
  retrieval_limit?: number | null;
  filters?: RAGQueryFilters | null;
  min_score?: number | null;
  prompt_variables?: Record<string, string>;
  temperature?: number | null;
  max_output_tokens?: number | null;
  timeout_seconds?: number | null;
}

export type JSONValue =
  | string
  | number
  | boolean
  | null
  | JSONValue[]
  | { [key: string]: JSONValue };

export type RAGExecutionStatus =
  | "completed"
  | "incomplete"
  | "no_evidence"
  | "failed";

export interface EvidenceResponse {
  chunk_id: string;
  document_id: string;
  source: string;
  content: string;
  score: number;
  chunk_index: number;
  start_char: number;
  end_char: number;
  retrieval_position: number;
  metadata: Record<string, JSONValue>;
}

export interface ExcludedEvidenceResponse {
  chunk_id: string;
  retrieval_position: number;
  reason: "exceeds_budget";
  token_count: number;
}

export interface ContextAccountingResponse {
  token_count: number;
  max_tokens: number;
  counter_id: string;
  is_exact: boolean;
  retrieved_count: number;
  selected_count: number;
  excluded_count: number;
}

export interface GenerationUsageResponse {
  input_tokens: number | null;
  output_tokens: number | null;
}

export type GenerationStatus =
  | "completed"
  | "incomplete"
  | "failed";

export interface GenerationMetadataResponse {
  status: GenerationStatus;
  duration_ms: number;
  model_name: string | null;
  completion_status: "completed" | "incomplete" | null;
  finish_reason: string | null;
  usage: GenerationUsageResponse | null;
}

export type RAGFailureStage =
  | "retrieval"
  | "context_assembly"
  | "prompt_construction"
  | "generation";

export interface FailureResponse {
  stage: RAGFailureStage;
  code: "rag_operation_failed";
  message: string;
}

export interface RAGQueryResponse {
  status: RAGExecutionStatus;
  duration_ms: number;
  answer: string | null;
  generation: GenerationMetadataResponse | null;
  evidence: EvidenceResponse[];
  excluded_evidence: ExcludedEvidenceResponse[];
  context: ContextAccountingResponse | null;
  failure: FailureResponse | null;
}
