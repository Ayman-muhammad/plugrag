"""
PlugRAG application bootstrap and composition root.

This package is responsible for assembling application services
and infrastructure adapters into a runnable application.

Dependency direction:

    bootstrap
        ├── api
        ├── application
        ├── config
        └── infrastructure

The bootstrap layer is the application's composition boundary.
Concrete infrastructure dependencies must be constructed here,
not inside domain or application services.
"""