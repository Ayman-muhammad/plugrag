
import {
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent
} from "react";

import { useDocumentUpload } from "../hooks/useDocumentUpload";

import type {
  DocumentUploadFileResponse,
  DocumentUploadStatus
} from "../types/documents";

import "./DocumentsWorkspace.css";

interface SelectedDocument {
  id: string;
  file: File;
}

const STATUS_LABELS: Record<DocumentUploadStatus, string> = {
  indexed: "Indexed",
  partial_success: "Partially indexed",
  skipped: "Skipped",
  failed: "Failed",
  rejected: "Rejected"
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getFileExtension(filename: string): string {
  const index = filename.lastIndexOf(".");

  if (index < 0) {
    return "FILE";
  }

  return filename.slice(index + 1).toUpperCase();
}

function createDocumentId(file: File, index: number): string {
  return [
    file.name,
    file.size,
    file.lastModified,
    index
  ].join("-");
}

function getOutcomeDescription(
  file: DocumentUploadFileResponse
): string {
  if (file.error) {
    return file.error.message;
  }

  switch (file.status) {
    case "indexed":
      return `${file.chunks_indexed} chunks indexed successfully.`;

    case "partial_success":
      return `${file.chunks_indexed} of ${file.chunks_created} created chunks were indexed.`;

    case "skipped":
      return "No indexable content was produced.";

    case "failed":
      return "The document could not be indexed.";

    case "rejected":
      return "The document was rejected by the server.";
  }
}

function OutcomeRow({
  file
}: {
  file: DocumentUploadFileResponse;
}) {
  return (
    <li className="documents-outcome">
      <div className="documents-outcome-main">
        <div className="documents-file-icon" aria-hidden="true">
          {getFileExtension(file.filename).slice(0, 4)}
        </div>

        <div className="documents-outcome-details">
          <strong>{file.filename}</strong>
          <span>{getOutcomeDescription(file)}</span>
        </div>
      </div>

      <div className="documents-outcome-meta">
        <span
          className={`documents-status documents-status--${file.status}`}
        >
          {STATUS_LABELS[file.status]}
        </span>

        <span className="documents-duration">
          {Math.round(file.duration_ms)} ms
        </span>
      </div>
    </li>
  );
}

function DocumentsWorkspace() {
  const inputRef = useRef<HTMLInputElement>(null);

  const [selectedDocuments, setSelectedDocuments] =
    useState<SelectedDocument[]>([]);

  const [isDragging, setIsDragging] = useState(false);

  const {
    state,
    progress,
    result,
    error,
    isUploading,
    upload,
    cancel,
    reset
  } = useDocumentUpload();

  function addFiles(files: FileList | File[]) {
    if (isUploading) {
      return;
    }

    const incoming = Array.from(files);

    if (incoming.length === 0) {
      return;
    }

    setSelectedDocuments((current) => {
      const next = [...current];

      incoming.forEach((file, index) => {
        const duplicate = next.some(
          (item) =>
            item.file.name === file.name &&
            item.file.size === file.size &&
            item.file.lastModified === file.lastModified
        );

        if (!duplicate) {
          next.push({
            id: createDocumentId(file, next.length + index),
            file
          });
        }
      });

      return next;
    });

    reset();
  }

  function handleFileSelection(
    event: ChangeEvent<HTMLInputElement>
  ) {
    if (event.currentTarget.files) {
      addFiles(event.currentTarget.files);
    }

    event.currentTarget.value = "";
  }

  function handleDragOver(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();

    if (!isUploading) {
      setIsDragging(true);
    }
  }

  function handleDragLeave(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();

    if (
      event.currentTarget === event.target ||
      !event.currentTarget.contains(event.relatedTarget as Node)
    ) {
      setIsDragging(false);
    }
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);

    if (!isUploading) {
      addFiles(event.dataTransfer.files);
    }
  }

  function removeDocument(id: string) {
    if (isUploading) {
      return;
    }

    setSelectedDocuments((current) =>
      current.filter((document) => document.id !== id)
    );

    reset();
  }

  function startUpload() {
    if (selectedDocuments.length === 0 || isUploading) {
      return;
    }

    void upload(
      selectedDocuments.map((document) => document.file)
    );
  }

  function startAnotherUpload() {
    reset();
    setSelectedDocuments([]);
  }

  return (
    <div className="documents-workspace">
      <div className="documents-page-heading">
        <div>
          <p className="documents-eyebrow">
            KNOWLEDGE MANAGEMENT
          </p>

          <h1>Manage your documents.</h1>

          <p className="documents-description">
            Add documents to your local knowledge base. PlugRAG
            extracts their content, creates embeddings, and indexes
            them for retrieval.
          </p>
        </div>

        <div className="documents-heading-mark" aria-hidden="true">
          <span>▤</span>
        </div>
      </div>

      <section
        className="documents-upload-section"
        aria-labelledby="documents-upload-title"
      >
        <div className="documents-section-heading">
          <div>
            <span className="documents-section-index">01</span>

            <h2 id="documents-upload-title">
              Add documents
            </h2>
          </div>

          <span className="documents-section-caption">
            MULTIPART UPLOAD
          </span>
        </div>

        <div
          className={[
            "documents-dropzone",
            isDragging ? "documents-dropzone--active" : "",
            isUploading ? "documents-dropzone--disabled" : ""
          ].filter(Boolean).join(" ")}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          data-testid="documents-dropzone"
        >
          <input
            ref={inputRef}
            className="documents-file-input"
            type="file"
            multiple
            disabled={isUploading}
            onChange={handleFileSelection}
            aria-label="Choose documents"
          />

          <div className="documents-dropzone-icon" aria-hidden="true">
            <span>↑</span>
          </div>

          <h3>Drop your documents here</h3>

          <p>
            or{" "}
            <button
              type="button"
              className="documents-browse-button"
              onClick={() => inputRef.current?.click()}
              disabled={isUploading}
            >
              browse files
            </button>
          </p>

          <span className="documents-dropzone-note">
            Select multiple files in one upload.
            File type and size restrictions are validated by the server.
          </span>
        </div>

        {selectedDocuments.length > 0 && (
          <div className="documents-selection">
            <div className="documents-selection-heading">
              <div>
                <h3>Selected files</h3>
                <span>
                  {selectedDocuments.length}{" "}
                  {selectedDocuments.length === 1 ? "file" : "files"}
                  {" · "}
                  {formatBytes(
                    selectedDocuments.reduce(
                      (total, item) => total + item.file.size,
                      0
                    )
                  )}
                </span>
              </div>

              {!isUploading && (
                <button
                  className="documents-clear-button"
                  type="button"
                  onClick={() => {
                    setSelectedDocuments([]);
                    reset();
                  }}
                >
                  Clear all
                </button>
              )}
            </div>

            <ul className="documents-file-list">
              {selectedDocuments.map((document) => (
                <li
                  className="documents-selected-file"
                  key={document.id}
                >
                  <div className="documents-file-icon" aria-hidden="true">
                    {getFileExtension(document.file.name).slice(0, 4)}
                  </div>

                  <div className="documents-selected-file-details">
                    <strong>{document.file.name}</strong>
                    <span>{formatBytes(document.file.size)}</span>
                  </div>

                  {!isUploading && (
                    <button
                      className="documents-remove-button"
                      type="button"
                      aria-label={`Remove ${document.file.name}`}
                      onClick={() => removeDocument(document.id)}
                    >
                      ×
                    </button>
                  )}
                </li>
              ))}
            </ul>

            {isUploading && (
              <div
                className="documents-progress"
                role="status"
                aria-live="polite"
              >
                <div className="documents-progress-heading">
                  <span>Uploading documents</span>
                  <span>
                    {progress
                      ? `${progress.percent}%`
                      : "Preparing upload"}
                  </span>
                </div>

                <div
                  className="documents-progress-track"
                  role="progressbar"
                  aria-label="Document upload progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={progress?.percent ?? 0}
                >
                  <span
                    style={{
                      width: `${progress?.percent ?? 0}%`
                    }}
                  />
                </div>

                <div className="documents-progress-footer">
                  <span>
                    {progress
                      ? `${formatBytes(progress.loaded)} of ${formatBytes(progress.total)}`
                      : "Waiting for upload progress"}
                  </span>

                  <button
                    type="button"
                    className="documents-cancel-button"
                    onClick={cancel}
                  >
                    Cancel upload
                  </button>
                </div>
              </div>
            )}

            {!isUploading && state !== "success" && (
              <div className="documents-upload-actions">
                <span>
                  Files are sent together and processed independently.
                </span>

                <button
                  type="button"
                  className="documents-upload-button"
                  onClick={startUpload}
                  disabled={selectedDocuments.length === 0}
                >
                  <span aria-hidden="true">↑</span>
                  Upload {selectedDocuments.length}{" "}
                  {selectedDocuments.length === 1 ? "document" : "documents"}
                </button>
              </div>
            )}
          </div>
        )}

        {state === "cancelled" && (
          <div
            className="documents-notice documents-notice--warning"
            role="status"
          >
            The upload was cancelled. You can retry with the selected files.
          </div>
        )}

        {error && (
          <div
            className="documents-notice documents-notice--error"
            role="alert"
          >
            <strong>Upload failed</strong>
            <span>{error}</span>
          </div>
        )}
      </section>

      {result && (
        <section
          className="documents-results-section"
          aria-labelledby="documents-results-title"
        >
          <div className="documents-section-heading">
            <div>
              <span className="documents-section-index">02</span>

              <h2 id="documents-results-title">
                Upload results
              </h2>
            </div>

            <button
              type="button"
              className="documents-new-upload-button"
              onClick={startAnotherUpload}
            >
              + New upload
            </button>
          </div>

          <div className="documents-summary">
            <div className="documents-summary-total">
              <strong>{result.total_files}</strong>
              <span>Processed</span>
            </div>

            <div className="documents-summary-item documents-summary-item--success">
              <strong>{result.indexed_count}</strong>
              <span>Indexed</span>
            </div>

            <div className="documents-summary-item documents-summary-item--warning">
              <strong>{result.partial_success_count}</strong>
              <span>Partial</span>
            </div>

            <div className="documents-summary-item">
              <strong>{result.skipped_count}</strong>
              <span>Skipped</span>
            </div>

            <div className="documents-summary-item documents-summary-item--danger">
              <strong>
                {result.failed_count + result.rejected_count}
              </strong>
              <span>Failed / rejected</span>
            </div>
          </div>

          <ul className="documents-outcome-list">
            {result.files.map(
              (file: DocumentUploadFileResponse, index: number) => (
                <OutcomeRow
                  key={`${file.filename}-${index}`}
                  file={file}
                />
              )
            )}
          </ul>

          <p className="documents-results-note">
            Each document is processed independently. A failed document
            does not invalidate other successful documents.
          </p>
        </section>
      )}
    </div>
  );
}

export default DocumentsWorkspace;
