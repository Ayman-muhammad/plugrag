import type { CSSProperties } from "react";

import "./Skeleton.css";

type SkeletonVariant = "text" | "circular" | "rectangular";

interface SkeletonProps {
  variant?: SkeletonVariant;
  width?: CSSProperties["width"];
  height?: CSSProperties["height"];
  radius?: CSSProperties["borderRadius"];
  count?: number;
  lastLineWidth?: CSSProperties["width"];
  className?: string;
}

function Skeleton({
  variant = "text",
  width = "100%",
  height,
  radius,
  count = 1,
  lastLineWidth = "72%",
  className = ""
}: SkeletonProps) {
  const itemCount = Math.max(0, Math.floor(count));

  const defaultHeight =
    variant === "text"
      ? "0.75rem"
      : variant === "circular"
        ? "2.5rem"
        : "6rem";

  const defaultWidth =
    variant === "circular" ? "2.5rem" : width;

  return (
    <>
      {Array.from({ length: itemCount }, (_, index) => {
        const isLastLine = index === itemCount - 1;

        const itemWidth =
          variant === "text" && itemCount > 1 && isLastLine
            ? lastLineWidth
            : defaultWidth;

        const style: CSSProperties = {
          width: itemWidth,
          height: height ?? defaultHeight,
          borderRadius:
            radius ??
            (variant === "text"
              ? "0.375rem"
              : variant === "circular"
                ? "50%"
                : "0.625rem")
        };

        return (
          <span
            key={index}
            className={[
              "skeleton",
              `skeleton--${variant}`,
              itemCount > 1 ? "skeleton--stacked" : "",
              className
            ]
              .filter(Boolean)
              .join(" ")}
            style={style}
            aria-hidden="true"
          />
        );
      })}
    </>
  );
}

export default Skeleton;
