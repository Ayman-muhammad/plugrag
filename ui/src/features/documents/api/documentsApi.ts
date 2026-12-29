import {
    API_BASE_URL,
    ApiError
  } from "../../../lib/api/client";

  import type {
    DocumentUploadResponse,
    UploadProgress
  } from "../types/documents";

  export interface UploadDocumentsOptions {
    signal?: AbortSignal;
    onProgress?: (progress: UploadProgress) => void;
  }

  const UPLOAD_TIMEOUT_MS = 10 * 60 * 1000;

  function parseResponseBody(
    responseText: string
  ): unknown {
    if (!responseText) {
      return null;
    }

    try {
      return JSON.parse(responseText) as unknown;
    } catch {
      return responseText;
    }
  }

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
        return "The upload request was rejected. Check the selected files.";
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

  export function uploadDocuments(
    files: File[],
    options: UploadDocumentsOptions = {}
  ): Promise<DocumentUploadResponse> {
    if (files.length === 0) {
      return Promise.reject(
        new RangeError("At least one document must be selected.")
      );
    }

    if (options.signal?.aborted) {
      return Promise.reject(
        new DOMException(
          "The upload was aborted.",
          "AbortError"
        )
      );
    }

    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();

      for (const file of files) {
        formData.append("files", file, file.name);
      }

      let settled = false;

      const cleanup = () => {
        options.signal?.removeEventListener(
          "abort",
          handleAbort
        );
      };

      const resolveOnce = (
        response: DocumentUploadResponse
      ) => {
        if (settled) {
          return;
        }

        settled = true;
        cleanup();
        resolve(response);
      };

      const rejectOnce = (error: Error) => {
        if (settled) {
          return;
        }

        settled = true;
        cleanup();
        reject(error);
      };

      const handleAbort = () => {
        xhr.abort();
      };

      options.signal?.addEventListener(
        "abort",
        handleAbort,
        { once: true }
      );

      xhr.open(
        "POST",
        `${API_BASE_URL}/v1/documents`
      );

      xhr.timeout = UPLOAD_TIMEOUT_MS;
      xhr.setRequestHeader("Accept", "application/json");

      xhr.upload.onprogress = (event) => {
        if (!event.lengthComputable || event.total <= 0) {
          return;
        }

        options.onProgress?.({
          loaded: event.loaded,
          total: event.total,
          percent: Math.min(
            100,
            Math.round((event.loaded / event.total) * 100)
          )
        });
      };

      xhr.onload = () => {
        const payload = parseResponseBody(xhr.responseText);

        if (xhr.status < 200 || xhr.status >= 300) {
          rejectOnce(
            new ApiError({
              status: xhr.status,
              statusText: xhr.statusText,
              message: getErrorMessage(
                payload,
                `Document upload failed with HTTP ${xhr.status}.`
              ),
              details: payload,
              requestId: xhr.getResponseHeader("X-Request-ID")
            })
          );

          return;
        }

        if (
          typeof payload !== "object" ||
          payload === null ||
          !("files" in payload) ||
          !Array.isArray(payload.files)
        ) {
          rejectOnce(
            new ApiError({
              status: xhr.status,
              statusText: xhr.statusText,
              message: "The API returned an invalid document-upload response.",
              details: payload,
              requestId: xhr.getResponseHeader("X-Request-ID")
            })
          );

          return;
        }

        resolveOnce(payload as DocumentUploadResponse);
      };

      xhr.onerror = () => {
        rejectOnce(
          new Error(
            "A network error prevented the documents from being uploaded."
          )
        );
      };

      xhr.ontimeout = () => {
        rejectOnce(
          new Error(
            "The document upload timed out. Check the connection and try again."
          )
        );
      };

      xhr.onabort = () => {
        rejectOnce(
          new DOMException(
            "The document upload was cancelled.",
            "AbortError"
          )
        );
      };

      try {
        // Do not set Content-Type manually. The browser must add the
        // multipart boundary to the generated Content-Type header.
        xhr.send(formData);
      } catch {
        rejectOnce(
          new Error(
            "The document upload could not be started."
          )
        );
      }
    });
  }