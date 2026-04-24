from __future__ import annotations

import ssl


def ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context()

