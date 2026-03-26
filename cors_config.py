from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI


def add_cors_middleware(app: FastAPI):
    """
    Adds CORS middleware to the FastAPI app.
    Allows requests from all origins (for local dev & web frontends like chat.js).
    You can later restrict origins for production if needed.
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[ "*"
            # "http://localhost:5173",
                    #    "http://192.168.1.31:5173"
        ],  # Or replace with specific origins like ["http://localhost:3000"]
        allow_credentials=True,
        allow_methods=["*"],  # Allow all HTTP methods
        allow_headers=["*"],  # Allow all headers
    )
