"""Compatibility entry point for the old filename.

The old Accelerate + custom torchaudio Conformer trainer has been replaced by
an icefall/Lhotse recipe. See README.md for the new command line.
"""

from train import main

if __name__ == "__main__":
    main()
