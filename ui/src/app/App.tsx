import { useState } from "react";

import QueryInput from "../components/query/QueryInput";
import ResultPanel from "../components/results/ResultPanel";
import DocumentsWorkspace from "../features/documents/components/DocumentsWorkspace";
import { useRAGQuery } from "../features/rag/hooks/useRAGQuery";

import "./App.css";
import "./AppWorkspace.css";

type WorkspaceSection = "ask" | "documents";

function App() {
  const [workspaceOpen, setWorkspaceOpen] = useState(false);
  const [activeSection, setActiveSection] =
    useState<WorkspaceSection>("ask");

  const [lastQuery, setLastQuery] = useState("");
  const [queryKey, setQueryKey] = useState(0);

  const {
    result,
    error,
    isLoading,
    submitQuery,
    cancel,
    reset
  } = useRAGQuery();

  function openWorkspace() {
    setWorkspaceOpen(true);
    setActiveSection("ask");
  }

  function closeWorkspace() {
    if (isLoading) {
      cancel();
    }

    reset();
    setLastQuery("");
    setQueryKey((current) => current + 1);
    setActiveSection("ask");
    setWorkspaceOpen(false);
  }

  function handleQuerySubmit(query: string) {
    setLastQuery(query);
    void submitQuery({ query });
  }

  function handleRetry() {
    if (!lastQuery.trim() || isLoading) {
      return;
    }

    void submitQuery({ query: lastQuery });
  }

  function handleNewQuery() {
    reset();
    setLastQuery("");
    setQueryKey((current) => current + 1);
  }

  const sectionTitle =
    activeSection === "ask" ? "Ask" : "Documents";

  return (
    <main className="app-shell">
      {!workspaceOpen ? (
        <>
          <header className="app-topbar">
            <a
              className="app-brand"
              href="#home"
              aria-label="PlugRAG home"
            >
              <img
                className="app-brand-logo"
                src="/brand/plugrag-pr-logo.png"
                alt="PlugRAG"
              />
            </a>

            <span className="app-local-indicator">
              <span aria-hidden="true" />
              Local-first workspace
            </span>
          </header>

          <section
            className="app-hero"
            id="home"
            aria-labelledby="app-title"
          >
            <img
              className="app-hero-wordmark"
              src="/brand/plugrag-wordmark.png"
              alt="PlugRAG"
            />

            <p className="app-eyebrow">
              LOCAL-FIRST INTELLIGENCE
            </p>

            <h1 id="app-title">
              Your knowledge.
              <br />
              <span>Connected.</span>
            </h1>

            <p className="app-description">
              Explore your documents through retrieval-augmented generation.
              Ask questions and inspect the evidence behind every response.
            </p>

            <button
              className="app-primary-action"
              type="button"
              onClick={openWorkspace}
            >
              <span className="app-action-icon" aria-hidden="true">
                ↗
              </span>
              <span>Open query workspace</span>
              <span aria-hidden="true">→</span>
            </button>

            <div
              className="app-capabilities"
              aria-label="Workspace capabilities"
            >
              <div className="app-capability">
                <span className="app-capability-icon" aria-hidden="true">
                  ◈
                </span>
                <span>Document retrieval</span>
              </div>

              <div className="app-capability">
                <span className="app-capability-icon" aria-hidden="true">
                  ✓
                </span>
                <span>Grounded answers</span>
              </div>

              <div className="app-capability">
                <span className="app-capability-icon" aria-hidden="true">
                  ◎
                </span>
                <span>Evidence inspection</span>
              </div>
            </div>
          </section>

          <footer className="app-footer">
            <div className="app-footer-brand">
              <img
                className="app-footer-logo"
                src="/brand/plugrag-pr-logo.png"
                alt=""
                aria-hidden="true"
              />
              <span>PlugRAG</span>
            </div>

            <span className="app-footer-tagline">
              Retrieval you can inspect.
            </span>

            <span className="app-footer-status">
              <span aria-hidden="true" />
              Local-first workspace
            </span>
          </footer>
        </>
      ) : (
        <div className="workspace-shell">
          <aside
            className="workspace-sidebar"
            aria-label="Workspace navigation"
          >
            <a
              className="workspace-brand"
              href="#workspace"
              aria-label="PlugRAG workspace"
            >
              <img
                src="/brand/plugrag-pr-logo.png"
                alt=""
                className="workspace-brand-logo"
              />
              <span>PlugRAG</span>
            </a>

            <nav
              className="workspace-nav-group"
              aria-label="Workspace sections"
            >
              <p className="workspace-nav-label">WORKSPACE</p>

              <button
                className={[
                  "workspace-nav-item",
                  "workspace-nav-button",
                  activeSection === "ask"
                    ? "workspace-nav-item--active"
                    : ""
                ].filter(Boolean).join(" ")}
                type="button"
                onClick={() => setActiveSection("ask")}
                aria-current={
                  activeSection === "ask" ? "page" : undefined
                }
              >
                <span className="workspace-nav-icon" aria-hidden="true">
                  ⌕
                </span>
                <span>Ask</span>
                <span className="workspace-nav-number">01</span>
              </button>

              <button
                className={[
                  "workspace-nav-item",
                  "workspace-nav-button",
                  activeSection === "documents"
                    ? "workspace-nav-item--active"
                    : ""
                ].filter(Boolean).join(" ")}
                type="button"
                onClick={() => setActiveSection("documents")}
                aria-current={
                  activeSection === "documents" ? "page" : undefined
                }
              >
                <span className="workspace-nav-icon" aria-hidden="true">
                  ▤
                </span>
                <span>Documents</span>
                <span className="workspace-nav-number">02</span>
              </button>
            </nav>

            <div className="workspace-sidebar-note">
              <span className="workspace-note-mark" aria-hidden="true">
                ✳
              </span>
              <p>Private by design.</p>
              <span>
                Your knowledge stays in your environment.
              </span>
            </div>

            <div className="workspace-sidebar-footer">
              <span
                className="workspace-status-dot"
                aria-hidden="true"
              />
              <span>Local-first environment</span>
            </div>
          </aside>

          <section className="workspace-main">
            <header className="workspace-topbar">
              <div className="workspace-breadcrumb" aria-label="Breadcrumb">
                <span>Workspace</span>
                <span aria-hidden="true">/</span>
                <strong>{sectionTitle}</strong>
              </div>

              <div className="workspace-topbar-meta">
                <span className="workspace-environment">
                  <span aria-hidden="true" />
                  LOCAL ENVIRONMENT
                </span>

                <span className="workspace-topbar-divider" />

                <button
                  className="workspace-back-button"
                  type="button"
                  onClick={closeWorkspace}
                  disabled={isLoading}
                >
                  <span aria-hidden="true">←</span>
                  Back to home
                </button>
              </div>
            </header>

            <div className="workspace-content" id="workspace">
              {activeSection === "documents" ? (
                <DocumentsWorkspace />
              ) : (
                <div className="workspace-content-inner" id="ask">
                  <div className="workspace-page-heading">
                    <div>
                      <p className="workspace-eyebrow">
                        RETRIEVAL WORKSPACE
                      </p>

                      <h1>Ask your knowledge.</h1>

                      <p className="workspace-description">
                        Explore your indexed documents with grounded answers.
                        Every response is paired with evidence you can inspect.
                      </p>
                    </div>

                    <div
                      className="workspace-heading-mark"
                      aria-hidden="true"
                    >
                      <img
                        src="/brand/plugrag-pr-logo.png"
                        alt=""
                      />
                    </div>
                  </div>

                  <section
                    className="workspace-query-section"
                    aria-labelledby="workspace-query-title"
                  >
                    <div className="workspace-section-heading">
                      <div>
                        <span className="workspace-section-index">
                          01
                        </span>

                        <h2 id="workspace-query-title">
                          Start with a question
                        </h2>
                      </div>

                      <span className="workspace-section-caption">
                        GROUNDED GENERATION
                      </span>
                    </div>

                    <div className="workspace-query-card">
                      <QueryInput
                        key={queryKey}
                        onSubmit={handleQuerySubmit}
                        isLoading={isLoading}
                      />

                      {isLoading && (
                        <div className="workspace-query-status">
                          <span>
                            Your request is being processed.
                          </span>

                          <button
                            className="workspace-cancel-button"
                            type="button"
                            onClick={cancel}
                          >
                            Cancel request
                          </button>
                        </div>
                      )}
                    </div>
                  </section>

                  <section
                    className="workspace-result-section"
                    aria-labelledby="workspace-result-title"
                  >
                    <div className="workspace-section-heading workspace-result-heading">
                      <div>
                        <span className="workspace-section-index">
                          02
                        </span>

                        <h2 id="workspace-result-title">
                          Response &amp; evidence
                        </h2>
                      </div>

                      <button
                        className="workspace-new-query"
                        type="button"
                        onClick={handleNewQuery}
                        disabled={isLoading}
                      >
                        <span aria-hidden="true">＋</span>
                        New query
                      </button>
                    </div>

                    <div className="workspace-result-area">
                      <ResultPanel
                        result={result}
                        isLoading={isLoading}
                        error={error}
                        onRetry={handleRetry}
                      />
                    </div>
                  </section>

                  <footer className="workspace-content-footer">
                    <span>PlugRAG</span>
                    <span>Retrieval you can inspect.</span>
                    <span>LOCAL-FIRST · EVIDENCE-LED</span>
                  </footer>
                </div>
              )}
            </div>
          </section>
        </div>
      )}
    </main>
  );
}

export default App;