interface PulseIndicatorProps {
    label?: string;
    className?: string;
  }

  function PulseIndicator({
    label = "Loading",
    className = ""
  }: PulseIndicatorProps) {
    return (
      <span
        className={`pulse-indicator ${className}`.trim()}
        role="status"
        aria-label={label}
      >
        <span className="pulse-indicator__ring">
          <span className="pulse-indicator__arc" />
          <span className="pulse-indicator__center" />
        </span>
      </span>
    );
  }

  export default PulseIndicator;
