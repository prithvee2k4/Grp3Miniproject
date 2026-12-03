"""Compatibility entry point for running the ETL pipeline."""

from ceew_energy.pipeline import (
    extract,
    generate_reports,
    load,
    main,
    run_etl_pipeline,
    transform,
)

__all__ = (
    "extract",
    "generate_reports",
    "load",
    "main",
    "run_etl_pipeline",
    "transform",
)


if __name__ == "__main__":
    main()
