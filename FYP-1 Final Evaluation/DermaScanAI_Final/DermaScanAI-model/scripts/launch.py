"""Entry point for the packaged .exe (PyInstaller needs a script, not a module).

    DermaScanAI.exe                     open the app
    DermaScanAI.exe selftest out.json   end-to-end check, used by the release pipeline
"""

import sys

from dermascan.cli import main

if __name__ == "__main__":
    sys.exit(main())
