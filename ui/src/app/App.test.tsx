import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  render,
  screen,
  within
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import App from "./App";
import { useRAGQuery } from "../features/rag/hooks/useRAGQuery";

import {
  completedResponse,
  failedResponse,
  incompleteResponse,
  noEvidenceResponse
} from "../test/fixtures/ragResponses";

vi.mock("../features/rag/hooks/useRAGQuery", () => ({
  useRAGQuery: vi.fn()
}));

const mockedUseRAGQuery = vi.mocked(useRAGQuery);

type HookState = ReturnType<typeof useRAGQuery>;

function createHookState(
  overrides: Partial<HookState> = {}
): HookState {
  return {
    state: "idle",
    result: null,
    error: null,
    isLoading: false,
    submitQuery: vi.fn<HookState["submitQuery"]>(),
    cancel: vi.fn<HookState["cancel"]>(),
    reset: vi.fn<HookState["reset"]>(),
    ...overrides
  };
}

describe("App", () => {
  let hookState: HookState;

  beforeEach(() => {
    hookState = createHookState();
    mockedUseRAGQuery.mockReturnValue(hookState);
  });

  async function openWorkspace() {
    const user = userEvent.setup();

    render(<App />);

    await user.click(
      screen.getByRole("button", {
        name: /open query workspace/i
      })
    );

    return user;
  }

  describe("landing page", () => {
    it("renders the original product message and capabilities", () => {
      render(<App />);

      expect(
        screen.getByRole("heading", {
          name: /your knowledge\.\s*connected\./i
        })
      ).toBeInTheDocument();

      expect(
        screen.getByText("Document retrieval")
      ).toBeInTheDocument();

      expect(
        screen.getByText("Grounded answers")
      ).toBeInTheDocument();

      expect(
        screen.getByText("Evidence inspection")
      ).toBeInTheDocument();

      expect(
        screen.getByText("Retrieval you can inspect.")
      ).toBeInTheDocument();

      expect(
        screen.getByRole("button", {
          name: /open query workspace/i
        })
      ).toBeInTheDocument();
    });

    it("does not render the workspace before the user opens it", () => {
      render(<App />);

      expect(
        screen.queryByRole("complementary", {
          name: "Workspace navigation"
        })
      ).not.toBeInTheDocument();

      expect(
        screen.queryByRole("heading", {
          name: "Ask your knowledge."
        })
      ).not.toBeInTheDocument();
    });
  });

  describe("full-screen workspace", () => {
    it("opens a permanent workspace instead of a modal", async () => {
      await openWorkspace();

      expect(
        screen.getByRole("complementary", {
          name: "Workspace navigation"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByRole("heading", {
          name: "Ask your knowledge."
        })
      ).toBeInTheDocument();

      expect(
        screen.getByRole("heading", {
          name: "Start with a question"
        })
      ).toBeInTheDocument();

      expect(
        screen.getByRole("heading", {
          name: "Response & evidence"
        })
      ).toBeInTheDocument();

      expect(
        screen.queryByRole("dialog")
      ).not.toBeInTheDocument();

      expect(
        screen.getByRole("button", {
          name: "Back to home"
        })
      ).toBeInTheDocument();
    });

    it("shows Ask as active and opens the Documents workspace", async () => {
      const user = await openWorkspace();

      const navigation = within(
        screen.getByRole("navigation", {
          name: "Workspace sections"
        })
      );

      const askButton = navigation.getByRole("button", {
        name: /Ask/
      });

      const documentsButton = navigation.getByRole("button", {
        name: /Documents/
      });

      expect(askButton).toHaveAttribute(
        "aria-current",
        "page"
      );

      expect(documentsButton).not.toHaveAttribute(
        "aria-current",
        "page"
      );

      await user.click(documentsButton);

      expect(documentsButton).toHaveAttribute(
        "aria-current",
        "page"
      );

      expect(askButton).not.toHaveAttribute(
        "aria-current",
        "page"
      );

      expect(
        screen.queryByRole("heading", {
          name: "Ask your knowledge."
        })
      ).not.toBeInTheDocument();

      expect(
        screen.getByRole("heading", {
          name: "Manage your documents."
        })
      ).toBeInTheDocument();
    });

    it("returns to the original landing page and resets the session", async () => {
      const user = await openWorkspace();

      await user.click(
        screen.getByRole("button", {
          name: "Back to home"
        })
      );

      expect(hookState.reset).toHaveBeenCalledOnce();

      expect(
        screen.getByRole("heading", {
          name: /your knowledge\.\s*connected\./i
        })
      ).toBeInTheDocument();

      expect(
        screen.queryByRole("complementary", {
          name: "Workspace navigation"
        })
      ).not.toBeInTheDocument();
    });
  });

  describe("query submission", () => {
    it("submits a trimmed query using the submit button", async () => {
      const user = await openWorkspace();

      await user.type(
        screen.getByLabelText("Your question"),
        "   Explain the retrieval pipeline   "
      );

      await user.click(
        screen.getByRole("button", {
          name: "Ask PlugRAG"
        })
      );

      expect(hookState.submitQuery).toHaveBeenCalledOnce();

      expect(hookState.submitQuery).toHaveBeenCalledWith({
        query: "Explain the retrieval pipeline"
      });
    });

    it("submits when Enter is pressed", async () => {
      const user = await openWorkspace();

      const textarea = screen.getByLabelText("Your question");

      await user.type(
        textarea,
        "Explain vector retrieval"
      );

      await user.keyboard("{Enter}");

      expect(hookState.submitQuery).toHaveBeenCalledOnce();

      expect(hookState.submitQuery).toHaveBeenCalledWith({
        query: "Explain vector retrieval"
      });
    });

    it("submits when Ctrl+Enter is pressed", async () => {
      const user = await openWorkspace();

      const textarea = screen.getByLabelText("Your question");

      await user.type(
        textarea,
        "Explain semantic search"
      );

      await user.keyboard("{Control>}{Enter}{/Control}");

      expect(hookState.submitQuery).toHaveBeenCalledOnce();

      expect(hookState.submitQuery).toHaveBeenCalledWith({
        query: "Explain semantic search"
      });
    });

    it("inserts a new line when Shift+Enter is pressed", async () => {
      const user = await openWorkspace();

      const textarea = screen.getByLabelText("Your question");

      await user.type(
        textarea,
        "First line"
      );

      await user.keyboard("{Shift>}{Enter}{/Shift}");

      await user.type(
        textarea,
        "Second line"
      );

      expect(textarea).toHaveValue(
        "First line\nSecond line"
      );

      expect(hookState.submitQuery).not.toHaveBeenCalled();
    });

    it("does not submit an empty or whitespace-only query", async () => {
      const user = await openWorkspace();

      const textarea = screen.getByLabelText("Your question");

      const submitButton = screen.getByRole("button", {
        name: "Ask PlugRAG"
      });

      expect(submitButton).toBeDisabled();

      await user.type(textarea, "   ");

      expect(submitButton).toBeDisabled();

      await user.keyboard("{Enter}");

      expect(hookState.submitQuery).not.toHaveBeenCalled();
    });

    it("does not submit during IME composition", async () => {
      const user = await openWorkspace();

      const textarea = screen.getByLabelText("Your question");

      await user.type(textarea, "Composed text");

      textarea.focus();

      const { fireEvent } = await import("@testing-library/react");

      fireEvent.keyDown(textarea, {
        key: "Enter",
        code: "Enter",
        isComposing: true,
        keyCode: 229
      });

      expect(hookState.submitQuery).not.toHaveBeenCalled();
    });
  });

  describe("request lifecycle", () => {
    it("shows loading state and allows cancellation", async () => {
      hookState = createHookState({
        state: "loading",
        isLoading: true
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      const user = await openWorkspace();

      expect(
        screen.getByRole("button", {
          name: /Searching/
        })
      ).toBeDisabled();

      expect(
        screen.getByLabelText("Your question")
      ).toBeDisabled();

      expect(
        screen.getByRole("button", {
          name: "Cancel request"
        })
      ).toBeInTheDocument();

      await user.click(
        screen.getByRole("button", {
          name: "Cancel request"
        })
      );

      expect(hookState.cancel).toHaveBeenCalledOnce();

      expect(
        screen.getByRole("button", {
          name: "New query"
        })
      ).toBeDisabled();
    });

    it("starts a clean query session when New query is selected", async () => {
      hookState = createHookState({
        state: "success",
        result: completedResponse
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      const user = await openWorkspace();

      const textarea = screen.getByLabelText("Your question");

      await user.type(textarea, "A previous question");

      await user.click(
        screen.getByRole("button", {
          name: "New query"
        })
      );

      expect(hookState.reset).toHaveBeenCalledOnce();

      expect(
        screen.getByLabelText("Your question")
      ).toHaveValue("");
    });

    it("does not allow navigating away while a request is loading", async () => {
      hookState = createHookState({
        state: "loading",
        isLoading: true
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      await openWorkspace();

      expect(
        screen.getByRole("button", {
          name: "Back to home"
        })
      ).toBeDisabled();
    });
  });

  describe("result integration", () => {
    it("renders completed results and evidence", async () => {
      hookState = createHookState({
        state: "success",
        result: completedResponse
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      await openWorkspace();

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
    });

    it("renders incomplete results", async () => {
      hookState = createHookState({
        state: "success",
        result: incompleteResponse
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      await openWorkspace();

      expect(
        screen.getByText(incompleteResponse.answer!)
      ).toBeInTheDocument();

      expect(
        screen.getByText("Execution warning")
      ).toBeInTheDocument();
    });

    it("renders the no-evidence state", async () => {
      hookState = createHookState({
        state: "success",
        result: noEvidenceResponse
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      await openWorkspace();

      expect(
        screen.getByRole("heading", {
          name: "No supporting evidence found"
        })
      ).toBeInTheDocument();
    });

    it("renders failed RAG execution details", async () => {
      hookState = createHookState({
        state: "success",
        result: failedResponse
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      await openWorkspace();

      const resultRegion = screen.getByRole("region", {
        name: "Query result"
      });

      expect(
        within(resultRegion).getByRole("status")
      ).toHaveTextContent("Failed");

      expect(
        screen.getByText(
          "The retrieval operation could not be completed."
        )
      ).toBeInTheDocument();
    });
  });

  describe("request errors and retry", () => {
    it("renders an API error and retries the last submitted query", async () => {
      hookState = createHookState({
        state: "error",
        error: "The API is temporarily unavailable."
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      const user = await openWorkspace();

      await user.type(
        screen.getByLabelText("Your question"),
        "Explain Qdrant retrieval"
      );

      await user.click(
        screen.getByRole("button", {
          name: "Ask PlugRAG"
        })
      );

      expect(hookState.submitQuery).toHaveBeenCalledWith({
        query: "Explain Qdrant retrieval"
      });

      expect(
        screen.getByText(
          "The API is temporarily unavailable."
        )
      ).toBeInTheDocument();

      await user.click(
        screen.getByRole("button", {
          name: "Try again"
        })
      );

      expect(hookState.submitQuery).toHaveBeenCalledTimes(2);

      expect(hookState.submitQuery).toHaveBeenLastCalledWith({
        query: "Explain Qdrant retrieval"
      });
    });

    it("does not retry when no query has been submitted", async () => {
      hookState = createHookState({
        state: "error",
        error: "The API is temporarily unavailable."
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      const user = await openWorkspace();

      await user.click(
        screen.getByRole("button", {
          name: "Try again"
        })
      );

      expect(hookState.submitQuery).not.toHaveBeenCalled();
    });

    it("clears the previous retry target when starting a new query", async () => {
      hookState = createHookState({
        state: "error",
        error: "The API is temporarily unavailable."
      });

      mockedUseRAGQuery.mockReturnValue(hookState);

      const user = await openWorkspace();

      await user.type(
        screen.getByLabelText("Your question"),
        "Previous query"
      );

      await user.click(
        screen.getByRole("button", {
          name: "Ask PlugRAG"
        })
      );

      await user.click(
        screen.getByRole("button", {
          name: "New query"
        })
      );

      await user.click(
        screen.getByRole("button", {
          name: "Try again"
        })
      );

      expect(hookState.reset).toHaveBeenCalledOnce();

      expect(hookState.submitQuery).toHaveBeenCalledOnce();
    });
  });
});
