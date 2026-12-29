import { useCallback, useRef, useState } from "react";

import { uploadDocuments } from "../api/documentsApi";

import type {
  DocumentUploadHookState,
  UploadProgress
} from "../types/documents";

const INITIAL_STATE: DocumentUploadHookState = {
  state: "idle",
  progress: null,
  result: null,
  error: null,
  isUploading: false
};

function isAbortError(error: unknown): boolean {
  return (
    error instanceof DOMException &&
    error.name === "AbortError"
  );
}

function getUploadErrorMessage(error: unknown): string {
  if (error instanceof Error && error.message.trim()) {
    return error.message;
  }

  return "The documents could not be uploaded. Please try again.";
}

export function useDocumentUpload() {
  const [uploadState, setUploadState] =
    useState<DocumentUploadHookState>(INITIAL_STATE);

  const controllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef(0);

  const upload = useCallback(async (files: File[]): Promise<void> => {
    if (files.length === 0 || controllerRef.current) {
      return;
    }

    const controller = new AbortController();
    const requestId = ++requestIdRef.current;

    controllerRef.current = controller;

    setUploadState({
      state: "uploading",
      progress: null,
      result: null,
      error: null,
      isUploading: true
    });

    const updateProgress = (progress: UploadProgress) => {
      if (requestIdRef.current !== requestId) {
        return;
      }

      setUploadState((current) => ({
        ...current,
        progress
      }));
    };

    try {
      const result = await uploadDocuments(files, {
        signal: controller.signal,
        onProgress: updateProgress
      });

      if (requestIdRef.current !== requestId) {
        return;
      }

      setUploadState({
        state: "success",
        progress: {
          loaded: 0,
          total: 0,
          percent: 100
        },
        result,
        error: null,
        isUploading: false
      });
    } catch (error) {
      if (requestIdRef.current !== requestId) {
        return;
      }

      if (isAbortError(error)) {
        setUploadState({
          state: "cancelled",
          progress: null,
          result: null,
          error: null,
          isUploading: false
        });

        return;
      }

      setUploadState({
        state: "error",
        progress: null,
        result: null,
        error: getUploadErrorMessage(error),
        isUploading: false
      });
    } finally {
      if (requestIdRef.current === requestId) {
        controllerRef.current = null;
      }
    }
  }, []);

  const cancel = useCallback(() => {
    controllerRef.current?.abort();
  }, []);

  const reset = useCallback(() => {
    requestIdRef.current += 1;

    const controller = controllerRef.current;
    controllerRef.current = null;

    controller?.abort();

    setUploadState(INITIAL_STATE);
  }, []);

  return {
    ...uploadState,
    upload,
    cancel,
    reset
  };
}
