import type {
    ContextAccountingResponse,
    EvidenceResponse,
    ExcludedEvidenceResponse,
    RAGQueryResponse
  } from "../../features/rag/types/rag";

  import PulseIndicator from "../loading/PulseIndicator";
  import Skeleton from "../loading/Skeleton";

  import "./ResultPanel.css";

  interface ResultPanelProps {
    result: RAGQueryResponse | null;
    isLoading?: boolean;
    error?: string | null;
    onRetry?: () => void;
  }

  const STATUS_LABELS: Record<RAGQueryResponse["status"], string> = {
    completed: "Completed",
    incomplete: "Incomplete",
    no_evidence: "No evidence",
    failed: "Failed"
  };

  function formatDuration(durationMs: number): string {
    if (!Number.isFinite(durationMs) || durationMs < 0) {
      return "—";
    }

    if (durationMs < 1_000) {
      return `${Math.round(durationMs)} ms`;
    }

    return `${(durationMs / 1_000).toFixed(2)} s`;
  }

  function formatScore(score: number): string {
    return Number.isFinite(score) ? score.toFixed(4) : "—";
  }

  function formatMetadataValue(value: unknown): string {
    if (typeof value === "string") {
      return value;
    }

    if (value === null || typeof value !== "object") {
      return String(value);
    }

    try {
      return JSON.stringify(value) ?? String(value);
    } catch {
      return "[Unserializable value]";
    }
  }

  function getContextUsagePercent(
    context: ContextAccountingResponse
  ): number {
    const { token_count, max_tokens } = context;

    if (
      !Number.isFinite(token_count) ||
      !Number.isFinite(max_tokens) ||
      max_tokens <= 0
    ) {
      return 0;
    }

    return Math.min(
      100,
      Math.max(0, (token_count / max_tokens) * 100)
    );
  }

  function ContextSummary({
    context
  }: {
    context: ContextAccountingResponse;
  }) {
    const usagePercent = getContextUsagePercent(context);

    return (
      <section
        className="result-section"
        aria-labelledby="context-title"
      >
        <div className="result-section-heading">
          <div>
            <p className="result-eyebrow">RETRIEVAL ACCOUNTING</p>
            <h3 id="context-title">Context usage</h3>
          </div>

          <span className="result-count">
            {context.token_count.toLocaleString()} /{" "}
            {context.max_tokens.toLocaleString()} tokens
          </span>
        </div>

        <div
          className="context-progress-track"
          role="progressbar"
          aria-label="Context token utilization"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={usagePercent}
          aria-valuetext={`${usagePercent.toFixed(1)}% of context capacity used`}
        >
          <div
            className="context-progress-fill"
            style={{
              width: `${usagePercent}%`
            }}
          />
        </div>

        <dl className="context-stats">
          <div>
            <dt>Retrieved</dt>
            <dd>{context.retrieved_count}</dd>
          </div>

          <div>
            <dt>Selected</dt>
            <dd>{context.selected_count}</dd>
          </div>

          <div>
            <dt>Excluded</dt>
            <dd>{context.excluded_count}</dd>
          </div>
        </dl>

        <p className="context-counter">
          Token counter: {context.counter_id}
          {context.is_exact ? " · Exact" : " · Estimated"}
        </p>
      </section>
    );
  }

  function EvidenceCard({
    evidence,
    index
  }: {
    evidence: EvidenceResponse;
    index: number;
  }) {
    const metadataEntries = Object.entries(evidence.metadata ?? {});

    return (
      <article className="evidence-card">
        <div className="evidence-card-header">
          <div className="evidence-card-title">
            <span className="evidence-index" aria-hidden="true">
              {index + 1}
            </span>

            <div>
              <h4>{evidence.source || "Unnamed source"}</h4>

              <p>
                Chunk {evidence.chunk_index}
                {" · "}
                Retrieval position {evidence.retrieval_position}
              </p>
            </div>
          </div>

          <span
            className="evidence-score"
            title="Raw retrieval score"
            aria-label={`Retrieval score ${formatScore(evidence.score)}`}
          >
            {formatScore(evidence.score)}
          </span>
        </div>

        <p className="evidence-content">
          {evidence.content}
        </p>

        <div className="evidence-location">
          <span>
            Characters {evidence.start_char}–{evidence.end_char}
          </span>

          <span
            className="evidence-id"
            title={evidence.document_id}
          >
            Document: {evidence.document_id}
          </span>
        </div>

        {metadataEntries.length > 0 && (
          <details className="evidence-metadata">
            <summary>
              Metadata ({metadataEntries.length})
            </summary>

            <dl>
              {metadataEntries.map(([key, value]) => (
                <div key={key}>
                  <dt>{key}</dt>
                  <dd>{formatMetadataValue(value)}</dd>
                </div>
              ))}
            </dl>
          </details>
        )}
      </article>
    );
  }

  function ExcludedEvidence({
    items
  }: {
    items: ExcludedEvidenceResponse[];
  }) {
    if (items.length === 0) {
      return null;
    }

    return (
      <section
        className="result-section"
        aria-labelledby="excluded-evidence-title"
      >
        <div className="result-section-heading">
          <div>
            <p className="result-eyebrow">CONTEXT LIMIT</p>

            <h3 id="excluded-evidence-title">
              Excluded evidence
            </h3>
          </div>

          <span className="result-count">
            {items.length}
          </span>
        </div>

        <ul className="excluded-list">
          {items.map((item) => (
            <li
              key={`${item.chunk_id}-${item.retrieval_position}`}
            >
              <div>
                <strong>Chunk {item.chunk_id}</strong>

                <span>
                  Retrieval position {item.retrieval_position}
                </span>
              </div>

              <span className="excluded-token-count">
                {item.token_count.toLocaleString()} tokens
              </span>
            </li>
          ))}
        </ul>

        <p className="result-muted">
          These chunks were retrieved but could not fit within
          the context budget.
        </p>
      </section>
    );
  }

  function GenerationSummary({
    generation
  }: {
    generation: NonNullable<RAGQueryResponse["generation"]>;
  }) {
    return (
      <section
        className="result-section"
        aria-labelledby="generation-title"
      >
        <div className="result-section-heading">
          <div>
            <p className="result-eyebrow">MODEL EXECUTION</p>
            <h3 id="generation-title">Generation details</h3>
          </div>

          <span
            className={`generation-status generation-status--${generation.status}`}
          >
            {generation.status}
          </span>
        </div>

        <dl className="generation-stats">
          <div>
            <dt>Model</dt>
            <dd>{generation.model_name ?? "Not reported"}</dd>
          </div>

          <div>
            <dt>Duration</dt>
            <dd>{formatDuration(generation.duration_ms)}</dd>
          </div>

          <div>
            <dt>Completion</dt>
            <dd>{generation.completion_status ?? "Not reported"}</dd>
          </div>

          <div>
            <dt>Finish reason</dt>
            <dd>{generation.finish_reason ?? "Not reported"}</dd>
          </div>

          {generation.usage && (
            <>
              <div>
                <dt>Input tokens</dt>
                <dd>{generation.usage.input_tokens ?? "—"}</dd>
              </div>

              <div>
                <dt>Output tokens</dt>
                <dd>{generation.usage.output_tokens ?? "—"}</dd>
              </div>
            </>
          )}
        </dl>
      </section>
    );
  }

  function LoadingState() {
    return (
      <section
        className="result-loading"
        aria-label="Processing your query"
        aria-busy="true"
        role="status"
      >
        <div className="result-loading-heading">
          <PulseIndicator label="Retrieving and generating an answer" />

          <div>
            <h3>Working on your answer</h3>

            <p>
              Retrieving relevant evidence and preparing a
              grounded response.
            </p>
          </div>
        </div>

        <div className="result-loading-skeleton" aria-hidden="true">
          <Skeleton width="42%" height="0.8rem" />
          <Skeleton count={3} height="0.75rem" />
          <Skeleton width="68%" height="0.75rem" />
        </div>
      </section>
    );
  }

  function EmptyState() {
    return (
      <section className="result-empty">
        <span
          className="result-empty-mark"
          aria-hidden="true"
        >
          ◇
        </span>

        <h3>Your answer will appear here</h3>

        <p>
          Ask a question to retrieve relevant document evidence
          and generate a grounded response.
        </p>
      </section>
    );
  }

  function RequestError({
    error,
    onRetry
  }: {
    error: string;
    onRetry?: () => void;
  }) {
    return (
      <section
        className="result-message result-message--error"
        role="alert"
      >
        <p className="result-eyebrow">REQUEST ERROR</p>

        <h3>We couldn't process that query</h3>

        <p>{error}</p>

        {onRetry && (
          <button
            className="result-retry-button"
            type="button"
            onClick={onRetry}
          >
            Try again
          </button>
        )}
      </section>
    );
  }

  function ResultPanel({
    result,
    isLoading = false,
    error = null,
    onRetry
  }: ResultPanelProps) {
    // Loading takes priority over previous results and errors.
    if (isLoading) {
      return <LoadingState />;
    }

    if (error) {
      return (
        <RequestError
          error={error}
          onRetry={onRetry}
        />
      );
    }

    if (!result) {
      return <EmptyState />;
    }

    const hasAnswer =
      typeof result.answer === "string" &&
      result.answer.trim().length > 0;

    return (
      <section
        className="result-panel"
        aria-label="Query result"
      >
        <header className="result-header">
          <div>
            <p className="result-eyebrow">QUERY RESULT</p>
            <h2>Response</h2>
          </div>

          <span
            className={`result-status result-status--${result.status}`}
            role="status"
            aria-live="polite"
          >
            {STATUS_LABELS[result.status]}
          </span>
        </header>

        {hasAnswer ? (
          <section
            className="answer-section"
            aria-labelledby="answer-title"
          >
            <h3 id="answer-title">Generated answer</h3>

            <div className="answer-content">
              {result.answer}
            </div>
          </section>
        ) : (
          <div
            className={`result-message result-message--${result.status}`}
          >
            <h3>
              {result.status === "no_evidence"
                ? "No supporting evidence found"
                : result.status === "failed"
                  ? "Query execution failed"
                  : "No answer was generated"}
            </h3>

            <p>
              {result.status === "no_evidence"
                ? "The retrieval process did not find evidence to support an answer."
                : result.failure?.message ??
                  "The query completed without a usable answer."}
            </p>
          </div>
        )}

        {result.failure && result.status !== "failed" && (
          <div
            className="result-message result-message--warning"
            role="status"
          >
            <strong>Execution warning</strong>

            <p>{result.failure.message}</p>

            <span>Stage: {result.failure.stage}</span>
          </div>
        )}

        <div className="result-overview">
          <span>
            Total execution: {formatDuration(result.duration_ms)}
          </span>

          <span>
            {result.evidence.length} evidence chunks
          </span>
        </div>

        {result.context && (
          <ContextSummary context={result.context} />
        )}

        {result.generation && (
          <GenerationSummary generation={result.generation} />
        )}

        <section
          className="result-section"
          aria-labelledby="evidence-title"
        >
          <div className="result-section-heading">
            <div>
              <p className="result-eyebrow">SOURCE MATERIAL</p>
              <h3 id="evidence-title">Retrieved evidence</h3>
            </div>

            <span className="result-count">
              {result.evidence.length}
            </span>
          </div>

          {result.evidence.length > 0 ? (
            <div className="evidence-list">
              {result.evidence.map((evidence, index) => (
                <EvidenceCard
                  key={`${evidence.chunk_id}-${evidence.retrieval_position}`}
                  evidence={evidence}
                  index={index}
                />
              ))}
            </div>
          ) : (
            <p className="result-muted">
              No evidence chunks were returned for this query.
            </p>
          )}
        </section>

        <ExcludedEvidence items={result.excluded_evidence} />
      </section>
    );
  }

  export default ResultPanel;
