
# ADR-001: Adopt a Modular Monolith Architecture

- Status: Accepted
- Date: 2026-12-18

## Context

PlugRAG must support multiple document loaders, embedding
providers, vector databases and LLM providers.

The system must remain understandable, testable and
extensible without introducing unnecessary infrastructure
complexity.

## Decision

Adopt a modular monolith with four primary boundaries:

1. Domain
2. Application
3. Infrastructure
4. External Interfaces

The application will initially run as one deployable
Python application.

## Consequences

### Positive

- Clear separation of responsibilities.
- Easier unit and integration testing.
- Provider implementations can be replaced.
- No mandatory microservices infrastructure.
- Easier local development and debugging.

### Trade-offs

- Modules share one deployment lifecycle.
- Boundaries must be enforced through code review and tests.
- Scaling individual components independently is not
  initially available.

## Future considerations

Consider extracting services only when measurable
operational requirements justify doing so.
