import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  ApiTimeoutError
} from "../../../lib/api/client";

import { completedResponse } from "../../../test/fixtures/ragResponses";

import { executeRAGQuery } from "../api/ragApi";
import type {
  RAGQueryRequest,
  RAGQueryResponse
} from "../types/rag";

import { useRAGQuery } from "./useRAGQuery";

vi.mock("../api/ragApi", () => ({
  executeRAGQuery: vi.fn()
}));

const mockedExecuteRAGQuery = vi.mocked(executeRAGQuery);

const request: RAGQueryRequest = {
  query: "How does PlugRAG retrieve evidence?"
};

function createApiError(
  status: number,
  message = `HTTP ${status} error`
): ApiError {
  return new ApiError({
    status,
    statusText: "Error",
    message,
    details: null,
    requestId: null
  });
}

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;

  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });

  return {
    promise,
    resolve,
    reject
  };
}

describe("useRAGQuery", () => {
  beforeEach(() => {
    mockedExecuteRAGQuery.mockReset();
  });

  describe("initial state", () => {
    it("starts idle without a result or error", () => {
      const { result } = renderHook(() => useRAGQuery());

      expect(result.current.state).toBe("idle");
      expect(result.current.result).toBeNull();
      expect(result.current.error).toBeNull();
      expect(result.current.isLoading).toBe(false);
    });
  });

  describe("successful requests", () => {
    it("submits a query and stores the successful response", async () => {
      mockedExecuteRAGQuery.mockResolvedValue(completedResponse);

      const { result } = renderHook(() => useRAGQuery());

      let response: RAGQueryResponse | null = null;

      await act(async () => {
        response = await result.current.submitQuery(request);
      });

      expect(mockedExecuteRAGQuery).toHaveBeenCalledWith(
        request,
        expect.objectContaining({
          signal: expect.any(AbortSignal),
          timeoutMs: 120_000
        })
      );

      expect(response).toEqual(completedResponse);
      expect(result.current.state).toBe("success");
      expect(result.current.result).toEqual(completedResponse);
      expect(result.current.error).toBeNull();
      expect(result.current.isLoading).toBe(false);
    });

    it("calculates the transport timeout from timeout_seconds", async () => {
      mockedExecuteRAGQuery.mockResolvedValue(completedResponse);

      const { result } = renderHook(() => useRAGQuery());

      const requestWithTimeout: RAGQueryRequest = {
        ...request,
        timeout_seconds: 30
      };

      await act(async () => {
        await result.current.submitQuery(requestWithTimeout);
      });

      expect(mockedExecuteRAGQuery).toHaveBeenCalledWith(
        requestWithTimeout,
        expect.objectContaining({
          timeoutMs: 45_000
        })
      );
    });

    it("rounds calculated timeout values up to whole milliseconds", async () => {
      mockedExecuteRAGQuery.mockResolvedValue(completedResponse);

      const { result } = renderHook(() => useRAGQuery());

      const requestWithTimeout: RAGQueryRequest = {
        ...request,
        timeout_seconds: 1.001
      };

      await act(async () => {
        await result.current.submitQuery(requestWithTimeout);
      });

      expect(mockedExecuteRAGQuery).toHaveBeenCalledWith(
        requestWithTimeout,
        expect.objectContaining({
          timeoutMs: 16_001
        })
      );
    });
  });

  describe("loading state", () => {
    it("exposes loading while a request is pending", async () => {
      const deferred = createDeferred<RAGQueryResponse>();

      mockedExecuteRAGQuery.mockReturnValue(deferred.promise);

      const { result } = renderHook(() => useRAGQuery());

      let pending!: Promise<RAGQueryResponse | null>;

      act(() => {
        pending = result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("loading");
      expect(result.current.isLoading).toBe(true);
      expect(result.current.result).toBeNull();
      expect(result.current.error).toBeNull();

      await act(async () => {
        deferred.resolve(completedResponse);
        await pending;
      });

      expect(result.current.state).toBe("success");
      expect(result.current.isLoading).toBe(false);
    });

    it("clears a previous result when a new request starts", async () => {
      mockedExecuteRAGQuery
        .mockResolvedValueOnce(completedResponse)
        .mockReturnValueOnce(
          createDeferred<RAGQueryResponse>().promise
        );

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.result).toEqual(completedResponse);

      act(() => {
        void result.current.submitQuery({
          query: "A second query"
        });
      });

      expect(result.current.state).toBe("loading");
      expect(result.current.result).toBeNull();
      expect(result.current.error).toBeNull();
    });
  });

  describe("error handling", () => {
    it("maps API validation errors to a safe user-facing message", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(createApiError(422));

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("error");
      expect(result.current.error).toBe(
        "The query request was rejected. Check the supplied values."
      );
    });

    it("maps service-unavailable errors", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(createApiError(503));

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.error).toBe(
        "PlugRAG is not ready to process requests. Please try again shortly."
      );
    });

    it("maps server errors without exposing internal details", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(
        createApiError(500, "Internal database credentials leaked")
      );

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("error");
      expect(result.current.error).toBe(
        "PlugRAG encountered a server error. Please try again."
      );
      expect(result.current.error).not.toContain("credentials");
    });

    it("preserves safe client API error messages for other statuses", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(
        createApiError(404, "Requested resource was not found.")
      );

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.error).toBe(
        "Requested resource was not found."
      );
    });

    it("maps API timeout errors", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(
        new ApiTimeoutError(30_000)
      );

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("error");
      expect(result.current.error).toBe(
        "The request took too long. Please try again."
      );
    });

    it("maps network errors", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(
        new TypeError("Failed to fetch")
      );

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("error");
      expect(result.current.error).toBe(
        "Unable to reach the PlugRAG API. Check your connection and try again."
      );
    });

    it("maps unexpected errors to a generic message", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(
        new Error("Sensitive internal implementation detail")
      );

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("error");
      expect(result.current.error).toBe(
        "An unexpected error occurred while processing your query."
      );
      expect(result.current.error).not.toContain("Sensitive");
    });

    it("returns null when a request fails", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(createApiError(500));

      const { result } = renderHook(() => useRAGQuery());

      let response: RAGQueryResponse | null = completedResponse;

      await act(async () => {
        response = await result.current.submitQuery(request);
      });

      expect(response).toBeNull();
      expect(result.current.result).toBeNull();
    });
  });

  describe("cancellation", () => {
    it("aborts the active request and returns to idle", async () => {
      const deferred = createDeferred<RAGQueryResponse>();

      mockedExecuteRAGQuery.mockReturnValue(deferred.promise);

      const { result } = renderHook(() => useRAGQuery());

      let pending!: Promise<RAGQueryResponse | null>;

      act(() => {
        pending = result.current.submitQuery(request);
      });

      const options = mockedExecuteRAGQuery.mock.calls[0][1];
      const signal = options?.signal;

      expect(signal).toBeDefined();
      expect(signal?.aborted).toBe(false);

      act(() => {
        result.current.cancel();
      });

      expect(signal?.aborted).toBe(true);
      expect(result.current.state).toBe("idle");
      expect(result.current.isLoading).toBe(false);

      await act(async () => {
        deferred.resolve(completedResponse);
        await pending;
      });

      expect(result.current.state).toBe("idle");
      expect(result.current.result).toBeNull();
      expect(result.current.error).toBeNull();
    });

    it("ignores an AbortError from the active request", async () => {
      mockedExecuteRAGQuery.mockRejectedValue(
        new DOMException("Request aborted", "AbortError")
      );

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("idle");
      expect(result.current.error).toBeNull();
      expect(result.current.result).toBeNull();
    });

    it("aborts an active request when a newer request is submitted", async () => {
      const firstDeferred = createDeferred<RAGQueryResponse>();

      mockedExecuteRAGQuery
        .mockReturnValueOnce(firstDeferred.promise)
        .mockResolvedValueOnce(completedResponse);

      const { result } = renderHook(() => useRAGQuery());

      let firstPending!: Promise<RAGQueryResponse | null>;

      act(() => {
        firstPending = result.current.submitQuery({
          query: "First query"
        });
      });

      const firstSignal =
        mockedExecuteRAGQuery.mock.calls[0][1]?.signal;

      await act(async () => {
        await result.current.submitQuery({
          query: "Second query"
        });
      });

      expect(firstSignal?.aborted).toBe(true);
      expect(result.current.state).toBe("success");
      expect(result.current.result).toEqual(completedResponse);

      await act(async () => {
        firstDeferred.resolve(completedResponse);
        await firstPending;
      });

      expect(result.current.state).toBe("success");
      expect(result.current.result).toEqual(completedResponse);
    });
  });

  describe("stale request protection", () => {
    it("does not allow an older request to overwrite a newer result", async () => {
      const firstDeferred = createDeferred<RAGQueryResponse>();

      const secondResponse: RAGQueryResponse = {
        ...completedResponse,
        answer: "Answer from the newer request."
      };

      mockedExecuteRAGQuery
        .mockReturnValueOnce(firstDeferred.promise)
        .mockResolvedValueOnce(secondResponse);

      const { result } = renderHook(() => useRAGQuery());

      let firstPending!: Promise<RAGQueryResponse | null>;

      act(() => {
        firstPending = result.current.submitQuery({
          query: "Older query"
        });
      });

      await act(async () => {
        await result.current.submitQuery({
          query: "Newer query"
        });
      });

      expect(result.current.result?.answer).toBe(
        "Answer from the newer request."
      );

      await act(async () => {
        firstDeferred.resolve(completedResponse);
        await firstPending;
      });

      expect(result.current.result?.answer).toBe(
        "Answer from the newer request."
      );
    });

    it("does not allow a stale failure to overwrite a newer success", async () => {
      const firstDeferred = createDeferred<RAGQueryResponse>();

      mockedExecuteRAGQuery
        .mockReturnValueOnce(firstDeferred.promise)
        .mockResolvedValueOnce(completedResponse);

      const { result } = renderHook(() => useRAGQuery());

      let firstPending!: Promise<RAGQueryResponse | null>;

      act(() => {
        firstPending = result.current.submitQuery({
          query: "Older query"
        });
      });

      await act(async () => {
        await result.current.submitQuery({
          query: "Newer query"
        });
      });

      await act(async () => {
        firstDeferred.reject(createApiError(500));
        await firstPending;
      });

      expect(result.current.state).toBe("success");
      expect(result.current.result).toEqual(completedResponse);
      expect(result.current.error).toBeNull();
    });
  });

  describe("reset", () => {
    it("clears the result, error and state", async () => {
      mockedExecuteRAGQuery.mockResolvedValue(completedResponse);

      const { result } = renderHook(() => useRAGQuery());

      await act(async () => {
        await result.current.submitQuery(request);
      });

      expect(result.current.state).toBe("success");

      act(() => {
        result.current.reset();
      });

      expect(result.current.state).toBe("idle");
      expect(result.current.result).toBeNull();
      expect(result.current.error).toBeNull();
      expect(result.current.isLoading).toBe(false);
    });

    it("aborts an active request when reset is called", async () => {
      const deferred = createDeferred<RAGQueryResponse>();

      mockedExecuteRAGQuery.mockReturnValue(deferred.promise);

      const { result } = renderHook(() => useRAGQuery());

      let pending!: Promise<RAGQueryResponse | null>;

      act(() => {
        pending = result.current.submitQuery(request);
      });

      const signal = mockedExecuteRAGQuery.mock.calls[0][1]?.signal;

      act(() => {
        result.current.reset();
      });

      expect(signal?.aborted).toBe(true);
      expect(result.current.state).toBe("idle");
      expect(result.current.result).toBeNull();

      await act(async () => {
        deferred.resolve(completedResponse);
        await pending;
      });

      expect(result.current.state).toBe("idle");
      expect(result.current.result).toBeNull();
    });
  });

  describe("unmount cleanup", () => {
    it("aborts an active request when the hook unmounts", async () => {
      const deferred = createDeferred<RAGQueryResponse>();

      mockedExecuteRAGQuery.mockReturnValue(deferred.promise);

      const { result, unmount } = renderHook(() => useRAGQuery());

      act(() => {
        void result.current.submitQuery(request);
      });

      const signal = mockedExecuteRAGQuery.mock.calls[0][1]?.signal;

      expect(signal?.aborted).toBe(false);

      unmount();

      await waitFor(() => {
        expect(signal?.aborted).toBe(true);
      });

      deferred.resolve(completedResponse);
    });
  });
});
