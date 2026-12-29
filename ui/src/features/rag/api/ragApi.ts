import { requestJson, type ApiRequestOptions } from "../../../lib/api/client";

import type {
  RAGQueryRequest,
  RAGQueryResponse
} from "../types/rag";

export async function executeRAGQuery(
  request: RAGQueryRequest,
  options: ApiRequestOptions = {}
): Promise<RAGQueryResponse> {
  return requestJson<RAGQueryResponse>(
    "/v1/rag/query",
    request,
    options
  );
}
