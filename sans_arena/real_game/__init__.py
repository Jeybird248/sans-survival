"""Headless bridge to the real Construct 2 "Bad Time Simulator" export (rev a1732fc).

The third-party game runs only inside a headless Chromium page served from a loopback
HTTP server; every non-loopback request is aborted. See session.py / bridge.js.
"""
