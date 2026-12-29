import {
    useRef,
    useState,
    type FormEvent,
    type KeyboardEvent
  } from "react";

  import PulseIndicator from "../loading/PulseIndicator";

  import "./QueryInput.css";

  interface QueryInputProps {
    onSubmit: (query: string) => void;
    disabled?: boolean;
    isLoading?: boolean;
  }

  function QueryInput({
    onSubmit,
    disabled = false,
    isLoading = false
  }: QueryInputProps) {
    const [query, setQuery] = useState("");
    const textareaRef = useRef<HTMLTextAreaElement>(null);

    const trimmedQuery = query.trim();
    const isDisabled = disabled || isLoading;

    function submitQuery() {
      if (!trimmedQuery || isDisabled) {
        return;
      }

      onSubmit(trimmedQuery);
    }

    function handleSubmit(event: FormEvent<HTMLFormElement>) {
      event.preventDefault();
      submitQuery();
    }

    function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
      if (event.key !== "Enter" || event.shiftKey) {
        return;
      }

      const nativeEvent = event.nativeEvent;

      if (
        nativeEvent.isComposing ||
        nativeEvent.keyCode === 229 ||
        isDisabled ||
        !trimmedQuery
      ) {
        return;
      }

      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }

    return (
      <form className="query-form" onSubmit={handleSubmit}>
        <label className="query-label" htmlFor="rag-query">
          Your question
        </label>

        <div className="query-field">
          <textarea
            ref={textareaRef}
            id="rag-query"
            className="query-textarea"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask anything about your indexed knowledge..."
            rows={5}
            disabled={isDisabled}
            aria-describedby="query-hint query-shortcut"
          />

          <div className="query-footer">
            <div className="query-footer-info">
              <p className="query-hint" id="query-hint">
                Responses are grounded in retrieved document evidence.
              </p>

              <span className="query-shortcut" id="query-shortcut">
                <kbd>Enter</kbd>
                <span>to send</span>
                <span className="query-shortcut-separator">·</span>
                <kbd>Shift</kbd>
                <span>+</span>
                <kbd>Enter</kbd>
                <span>for a new line</span>
              </span>
            </div>

            <button
              className="query-submit"
              type="submit"
              disabled={!trimmedQuery || isDisabled}
            >
              {isLoading ? (
                <>
                  <PulseIndicator
                    label="Processing query"
                    className="query-submit-indicator"
                  />
                  <span>Searching</span>
                </>
              ) : (
                <>
                  <span>Ask PlugRAG</span>
                  <span className="query-submit-arrow" aria-hidden="true">
                    →
                  </span>
                </>
              )}
            </button>
          </div>
        </div>
      </form>
    );
  }

  export default QueryInput;
