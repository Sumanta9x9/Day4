"""Entry point:  python server.py   (binds 127.0.0.1 only; see README)."""
import uvicorn

from ragmed.api.app import create_app
from ragmed.config import load_settings

HOST = "127.0.0.1"
app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=load_settings().server.port, log_level="info")
