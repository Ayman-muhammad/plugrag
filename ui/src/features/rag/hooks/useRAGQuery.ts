import { useCallback, useEffect, useRef, useState } from "react";

import {
  ApiError,
  ApiTimeoutError
} from "../../../lib/api/client";

import { executeRAGQuery } from "../api/ragApi";

import type {
  RAGQueryRequest,
  RAGQueryResponse
} from "../types/rag";

export type RAGQueryState =
  | "idle"
  | "loading"
  | "success"
  | "error";

export interface UseRAGQueryResult {
  state: RAGQueryState;
  result: RAGQueryResponse | null;
  error: string | null;
  isLoading: boolean;
  submitQuery: (
    request: RAGQueryRequest
  ) => Promise<RAGQueryResponse | null>;
  cancel: () => void;
  reset: () => void;
}

function isAbortError(error: unknown): boolean {
  return (
    error instanceof DOMException &&
    error.name === "AbortError"
  );
}

function getErrorMessage(error: unknown): string {
  if (error instanceof ApiTimeoutError) {
    return "The request took too long. Please try again.";
  }

  if (error instanceof ApiError) {
    if (error.status === 422) {
      return "The query request was rejected. Check the supplied values.";
    }

    if (error.status === 503) {
      return "PlugRAG is not ready to process requests. Please try again shortly.";
    }

    if (error.status >= 500) {
      return "PlugRAG encountered a server error. Please try again.";
    }

    return error.message;
  }

  if (error instanceof TypeError) {
    return "Unable to reach the PlugRAG API. Check your connection and try again.";
  }

  return "An unexpected error occurred while processing your query.";
}

function getRequestTimeout(request: RAGQueryRequest): number {
  const generationTimeout = request.timeout_seconds;

  if (
    generationTimeout === undefined ||
    generationTimeout === null
  ) {
    return 120_000;
  }

  // Round the generation timeout up to whole milliseconds first.
  // Add 15 seconds for retrieval, serialization, and transport.
  // This avoids floating-point addition errors before Math.ceil().
  return Math.ceil(generationTimeout * 1_000) + 15_000;
}

export function useRAGQuery(): UseRAGQueryResult {
  const [state, setState] = useState<RAGQueryState>("idle");
  const [result, setResult] = useState<RAGQueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const controllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef(0);

  const cancel = useCallback(() => {
    requestIdRef.current += 1;

    controllerRef.current?.abort();
    controllerRef.current = null;

    setState("idle");
  }, []);

  const reset = useCallback(() => {
    requestIdRef.current += 1;

    controllerRef.current?.abort();
    controllerRef.current = null;

    setState("idle");
    setResult(null);
    setError(null);
  }, []);

  const submitQuery = useCallback(
    async (
      request: RAGQueryRequest
    ): Promise<RAGQueryResponse | null> => {
      controllerRef.current?.abort();

      const controller = new AbortController();
      controllerRef.current = controller;

      const requestId = ++requestIdRef.current;

      setState("loading");
      setResult(null);
      setError(null);

      try {
        const response = await executeRAGQuery(
          request,
          {
            signal: controller.signal,
            timeoutMs: getRequestTimeout(request)
          }
        );

        if (requestId !== requestIdRef.current) {
          return null;
        }

        setResult(response);
        setState("success");

        return response;
      } catch (requestError) {
        if (requestId !== requestIdRef.current) {
          return null;
        }

        if (isAbortError(requestError)) {
          setState("idle");
          return null;
        }

        setError(getErrorMessage(requestError));
        setState("error");

        return null;
      } finally {
        if (requestId === requestIdRef.current) {
          controllerRef.current = null;
        }
      }
    },
    []
  );

  useEffect(() => {
    return () => {
      requestIdRef.current += 1;
      controllerRef.current?.abort();
      controllerRef.current = null;
    };
  }, []);

  return {
    state,
    result,
    error,
    isLoading: state === "loading",
    submitQuery,
    cancel,
    reset
  };
}
