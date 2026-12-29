import { describe, expect, it, vi } from "vitest";
import {
  fireEvent,
  render,
  screen,
  within
} from "@testing-library/react";

import ResultPanel from "./ResultPanel";

import {
  completedResponse,
  failedResponse,
  incompleteResponse,
  noEvidenceResponse
} from "../../test/fixtures/ragResponses";

describe("ResultPanel", () => {
  describe("empty and loading states", () => {
    it("renders the empty state when no result is available", () => {
      render(<ResultPanel result={null} />);

      expect(
        screen.getByRole("heading", {
          name: "Your answer will appear here"
        })
      ).toBeInTheDocument();
    });

    it("renders loading instead of stale results", () => {
      render(
        <ResultPanel
          result={completedResponse}
          isLoading
        />
      );

      expect(
        screen.getByRole("status", {
          name: "Processing your query"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByRole("heading", {
          name: "Working on your answer"
        })
      ).toBeInTheDocument();

      expect(
        screen.queryByText(completedResponse.answer!)
      ).not.toBeInTheDocument();
    });
  });

  describe("request errors", () => {
    it("renders the error and invokes the retry callback", () => {
      const onRetry = vi.fn();

      render(
        <ResultPanel
          result={null}
          error="The API is temporarily unavailable."
          onRetry={onRetry}
        />
      );

      expect(screen.getByRole("alert")).toHaveTextContent(
        "The API is temporarily unavailable."
      );

      fireEvent.click(
        screen.getByRole("button", {
          name: "Try again"
        })
      );

      expect(onRetry).toHaveBeenCalledOnce();
    });

    it("does not render retry when no callback is supplied", () => {
      render(
        <ResultPanel
          result={null}
          error="Request timed out."
        />
      );

      expect(
        screen.queryByRole("button", {
          name: "Try again"
        })
      ).not.toBeInTheDocument();
    });
  });

  describe("completed responses", () => {
    it("renders the response status, answer and evidence", () => {
      render(<ResultPanel result={completedResponse} />);

      const resultHeader = screen.getByRole("banner");

      expect(
        within(resultHeader).getByRole("status")
      ).toHaveTextContent("Completed");

      expect(
        screen.getByRole("heading", {
          name: "Generated answer"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByText(completedResponse.answer!)
      ).toBeInTheDocument();

      expect(
        screen.getByRole("heading", {
          name: "architecture.md"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByText(
          "PlugRAG uses a modular retrieval pipeline."
        )
      ).toBeInTheDocument();

      expect(
        screen.getByLabelText("Retrieval score 0.9234")
      ).toBeInTheDocument();
    });

    it("renders context accounting and generation details", () => {
      render(<ResultPanel result={completedResponse} />);

      expect(
        screen.getByRole("heading", {
          name: "Context usage"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByText((_, element) => {
          return (
            element?.classList.contains("result-count") === true &&
            /1,000\s*\/\s*4,000\s*tokens/.test(
              element.textContent ?? ""
            )
          );
        })
      ).toBeInTheDocument();

      const progress = screen.getByRole("progressbar", {
        name: "Context token utilization"
      });

      expect(progress).toHaveAttribute("aria-valuemin", "0");
      expect(progress).toHaveAttribute("aria-valuemax", "100");
      expect(progress).toHaveAttribute("aria-valuenow", "25");

      expect(
        screen.getByText("qwen-tokenizer", {
          exact: false
        })
      ).toBeInTheDocument();

      expect(
        screen.getByRole("heading", {
          name: "Generation details"
        })
      ).toBeInTheDocument();

      expect(screen.getByText("qwen2.5:0.5b")).toBeInTheDocument();
      expect(screen.getByText("420")).toBeInTheDocument();
      expect(screen.getByText("68")).toBeInTheDocument();
    });

    it("renders excluded evidence and its token count", () => {
      render(<ResultPanel result={completedResponse} />);

      const excludedSection = screen.getByRole("region", {
        name: "Excluded evidence"
      });

      expect(
        within(excludedSection).getByText("Chunk chunk-002")
      ).toBeInTheDocument();

      expect(
        within(excludedSection).getByText(/850\s*tokens/)
      ).toBeInTheDocument();
    });

    it("renders metadata when its disclosure is expanded", () => {
      render(<ResultPanel result={completedResponse} />);

      const metadataSummary = screen.getByText("Metadata (3)");

      expect(metadataSummary).toBeInTheDocument();

      fireEvent.click(metadataSummary);

      const metadataDetails = metadataSummary.closest("details");

      expect(metadataDetails).not.toBeNull();

      const metadata = within(metadataDetails!);

      expect(metadata.getByText("document_type")).toBeInTheDocument();
      expect(metadata.getByText("technical")).toBeInTheDocument();

      expect(metadata.getByText("verified")).toBeInTheDocument();
      expect(metadata.getByText("true")).toBeInTheDocument();

      expect(metadata.getByText("revision")).toBeInTheDocument();
      expect(metadata.getByText("3")).toBeInTheDocument();
    });
  });

  describe("non-completed responses", () => {
    it("renders incomplete results and the execution warning", () => {
      render(<ResultPanel result={incompleteResponse} />);

      // Scope the result status to the header. The warning also has role=status.
      const resultHeader = screen.getByRole("banner");

      expect(
        within(resultHeader).getByRole("status")
      ).toHaveTextContent("Incomplete");

      expect(
        screen.getByText(incompleteResponse.answer!)
      ).toBeInTheDocument();

      expect(
        screen.getByText("Execution warning")
      ).toBeInTheDocument();

      expect(
        screen.getByText(
          "Generation did not finish within the available output budget."
        )
      ).toBeInTheDocument();

      expect(
        screen.getByText("Stage: generation")
      ).toBeInTheDocument();
    });

    it("renders the no-evidence state", () => {
      render(<ResultPanel result={noEvidenceResponse} />);

      expect(
        screen.getByRole("heading", {
          name: "No supporting evidence found"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByText(
          "The retrieval process did not find evidence to support an answer."
        )
      ).toBeInTheDocument();

      expect(
        screen.getByText(
          "No evidence chunks were returned for this query."
        )
      ).toBeInTheDocument();
    });

    it("renders failed responses without an answer", () => {
      render(<ResultPanel result={failedResponse} />);

      const resultHeader = screen.getByRole("banner");

      expect(
        within(resultHeader).getByRole("status")
      ).toHaveTextContent("Failed");

      expect(
        screen.getByRole("heading", {
          name: "Query execution failed"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByText(
          "The retrieval operation could not be completed."
        )
      ).toBeInTheDocument();
    });
  });

  describe("state priority", () => {
    it("gives loading priority over errors and previous results", () => {
      render(
        <ResultPanel
          result={completedResponse}
          isLoading
          error="A previous request failed."
        />
      );

      expect(
        screen.getByRole("status", {
          name: "Processing your query"
        })
      ).toBeInTheDocument();

      expect(
        screen.queryByRole("alert")
      ).not.toBeInTheDocument();

      expect(
        screen.queryByText(completedResponse.answer!)
      ).not.toBeInTheDocument();
    });
  });
});
