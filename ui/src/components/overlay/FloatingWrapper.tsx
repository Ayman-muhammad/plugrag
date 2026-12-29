import {
    useEffect,
    useId,
    useRef,
    type ReactNode
  } from "react";

  import "./FloatingWrapper.css";

  interface FloatingWrapperProps {
    open: boolean;
    onClose: () => void;
    title: string;
    description?: string;
    closeLabel?: string;
    children: ReactNode;
  }

  const FOCUSABLE_SELECTOR = [
    "a[href]",
    "button:not([disabled])",
    "input:not([disabled])",
    "select:not([disabled])",
    "textarea:not([disabled])",
    "[tabindex]:not([tabindex='-1'])"
  ].join(",");

  function FloatingWrapper({
    open,
    onClose,
    title,
    description,
    closeLabel = "Close dialog",
    children
  }: FloatingWrapperProps) {
    const dialogRef = useRef<HTMLDivElement>(null);
    const onCloseRef = useRef(onClose);

    const titleId = useId();
    const descriptionId = useId();

    onCloseRef.current = onClose;

    useEffect(() => {
      if (!open) {
        return;
      }

      const dialog = dialogRef.current;

      if (!dialog) {
        return;
      }

      const previousActiveElement =
        document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null;

      const previousBodyOverflow = document.body.style.overflow;

      document.body.style.overflow = "hidden";

      const focusableElements = () =>
        Array.from(
          dialog.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
        ).filter(
          (element) =>
            !element.hasAttribute("hidden") &&
            element.getAttribute("aria-hidden") !== "true"
        );

      const initialFocusable = focusableElements()[0];

      if (initialFocusable) {
        initialFocusable.focus();
      } else {
        dialog.focus();
      }

      function handleKeyDown(event: KeyboardEvent) {
        if (event.key === "Escape") {
          event.preventDefault();
          onCloseRef.current();
          return;
        }

        if (event.key !== "Tab") {
          return;
        }

        const elements = focusableElements();

        if (elements.length === 0) {
          event.preventDefault();
          dialogRef.current?.focus();
          return;
        }

        const firstElement = elements[0];
        const lastElement = elements[elements.length - 1];

        if (!firstElement || !lastElement) {
          return;
        }

        if (event.shiftKey && document.activeElement === firstElement) {
          event.preventDefault();
          lastElement.focus();
        } else if (
          !event.shiftKey &&
          document.activeElement === lastElement
        ) {
          event.preventDefault();
          firstElement.focus();
        }
      }

      document.addEventListener("keydown", handleKeyDown);

      return () => {
        document.removeEventListener("keydown", handleKeyDown);

        document.body.style.overflow = previousBodyOverflow;

        if (previousActiveElement?.isConnected) {
          previousActiveElement.focus();
        }
      };
    }, [open]);

    if (!open) {
      return null;
    }

    return (
      <div
        className="floating-overlay"
        onClick={(event) => {
          if (event.target === event.currentTarget) {
            onClose();
          }
        }}
      >
        <section
          ref={dialogRef}
          className="floating-panel"
          role="dialog"
          aria-modal="true"
          aria-labelledby={titleId}
          aria-describedby={description ? descriptionId : undefined}
          tabIndex={-1}
        >
          <div className="floating-drag-handle" aria-hidden="true">
            <span />
          </div>

          <header className="floating-header">
            <div className="floating-header-content">
              <h2 id={titleId}>{title}</h2>

              {description && (
                <p id={descriptionId}>{description}</p>
              )}
            </div>

            <button
              className="floating-close-button"
              type="button"
              aria-label={closeLabel}
              onClick={onClose}
            >
              <span aria-hidden="true">×</span>
            </button>
          </header>

          <div className="floating-content">
            {children}
          </div>
        </section>
      </div>
    );
  }

  export default FloatingWrapper;
