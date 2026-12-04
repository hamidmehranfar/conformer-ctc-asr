"""Backward-compatible entry point; now writes Lhotse manifests, not TSV-only manifests."""
from prepare_commonvoice import main

if __name__ == "__main__":
    main()
