#!/usr/bin/env python3
"""
QuantTerminal — Bloomberg-style Financial Terminal
Entry point
"""
from ui.terminal import QuantTerminal

if __name__ == "__main__":
    app = QuantTerminal()
    app.run()
