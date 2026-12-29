export interface ApiErrorDetails {
    status: number;
    statusText: string;
    message: string;
    details: unknown;
    requestId: string | null;
  }

  export class ApiError extends Error {
    readonly status: number;
    readonly statusText: string;
    readonly details: unknown;
    readonly requestId: string | null;

    constructor({
      status,
      statusText,
      message,
      details,
      requestId
    }: ApiErrorDetails) {
      super(message);

      this.name = "ApiError";
      this.status = status;
      this.statusText = statusText;
      this.details = details;
      this.requestId = requestId;
    }
  }

  export class ApiTimeoutError extends Error {
    readonly timeoutMs: number;

    constructor(timeoutMs: number) {
      super(`The API request timed out after ${timeoutMs} milliseconds.`);

      this.name = "ApiTimeoutError";
      this.timeoutMs = timeoutMs;
    }
  }

  export interface ApiRequestOptions {
    signal?: AbortSignal;
    timeoutMs?: number;
    headers?: HeadersInit;
  }

  export const DEFAULT_TIMEOUT_MS = 120_000;

  export const API_BASE_URL = (
    import.meta.env.VITE_API_BASE_URL ?? ""
  ).replace(/\/+$/, "");

  function getErrorMessage(
    payload: unknown,
    fallback: string
  ): string {
    if (
      typeof payload === "object" &&
      payload !== null &&
      "detail" in payload
    ) {
      const detail = payload.detail;

      if (typeof detail === "string" && detail.trim()) {
        return detail;
      }

      if (Array.isArray(detail)) {
        return "The API rejected the request. Check the supplied input.";
      }
    }

    if (
      typeof payload === "object" &&
      payload !== null &&
      "message" in payload &&
      typeof payload.message === "string" &&
      payload.message.trim()
    ) {
      return payload.message;
    }

    return fallback;
  }

  async function readResponseBody(
    response: Response
  ): Promise<unknown> {
    const body = await response.text();

    if (!body) {
      return null;
    }

    try {
      return JSON.parse(body) as unknown;
    } catch {
      return body;
    }
  }

  export async function requestJson<T>(
    path: string,
    body: unknown,
    options: ApiRequestOptions = {}
  ): Promise<T> {
    const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

    if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
      throw new RangeError("timeoutMs must be a positive finite number.");
    }

    if (options.signal?.aborted) {
      throw new DOMException(
        "The API request was aborted.",
        "AbortError"
      );
    }

    const controller = new AbortController();

    let timedOut = false;

    const handleExternalAbort = () => {
      controller.abort(options.signal?.reason);
    };

    options.signal?.addEventListener(
      "abort",
      handleExternalAbort,
      { once: true }
    );

    const timeoutId = setTimeout(() => {
      timedOut = true;

      controller.abort(
        new DOMException(
          "The API request timed out.",
          "TimeoutError"
        )
      );
    }, timeoutMs);

    try {
      const response = await fetch(
        `${API_BASE_URL}${path}`,
        {
          method: "POST",
          headers: {
            Accept: "application/json",
            "Content-Type": "application/json",
            ...options.headers
          },
          body: JSON.stringify(body),
          signal: controller.signal
        }
      );

      const payload = await readResponseBody(response);

      if (!response.ok) {
        throw new ApiError({
          status: response.status,
          statusText: response.statusText,
          message: getErrorMessage(
            payload,
            `API request failed with HTTP ${response.status}.`
          ),
          details: payload,
          requestId: response.headers.get("X-Request-ID")
        });
      }

      if (typeof payload !== "object" || payload === null) {
        throw new ApiError({
          status: response.status,
          statusText: response.statusText,
          message: "The API returned an invalid JSON response.",
          details: payload,
          requestId: response.headers.get("X-Request-ID")
        });
      }

      return payload as T;
    } catch (error) {
      if (timedOut) {
        throw new ApiTimeoutError(timeoutMs);
      }

      throw error;
    } finally {
      clearTimeout(timeoutId);

      options.signal?.removeEventListener(
        "abort",
        handleExternalAbort
      );
    }
  }