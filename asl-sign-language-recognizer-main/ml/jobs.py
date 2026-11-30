"""Stable entry point for persistent experiment jobs."""

from ml.offline.jobs import start_training, status, worker

__all__ = ["start_training", "status", "worker"]

if __name__ == "__main__":
    import sys

    worker(*sys.argv[1:])
