export type DocumentUploadStatus =
  | "indexed"
  | "partial_success"
  | "skipped"
  | "failed"
  | "rejected";

export type DocumentUploadErrorCode =
  | "unsupported_file_type"
  | "file_too_large"
  | "storage_failed"
  | "indexing_failed";

export interface DocumentUploadError {
  code: DocumentUploadErrorCode;
  message: string;
}

export interface DocumentUploadFileResponse {
  filename: string;
  status: DocumentUploadStatus;
  chunks_created: number;
  chunks_embedded: number;
  chunks_indexed: number;
  duration_ms: number;
  error: DocumentUploadError | null;
}

export interface DocumentUploadResponse {
  total_files: number;
  indexed_count: number;
  partial_success_count: number;
  skipped_count: number;
  failed_count: number;
  rejected_count: number;
  files: DocumentUploadFileResponse[];
}

export interface UploadProgress {
  loaded: number;
  total: number;
  percent: number;
}

export type DocumentUploadState =
  | "idle"
  | "uploading"
  | "success"
  | "error"
  | "cancelled";

export interface DocumentUploadHookState {
  state: DocumentUploadState;
  progress: UploadProgress | null;
  result: DocumentUploadResponse | null;
  error: string | null;
  isUploading: boolean;
}