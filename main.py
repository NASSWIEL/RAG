"""Entry point for the RAG interactive question-answering application."""

import sys

import requests

from rag_engine import RAGEngine


def main():
    """Run the interactive RAG-based question-answering loop."""
    pdf_url = "https://arxiv.org/pdf/2005.11401.pdf"

    try:
        rag = RAGEngine(pdf_url)
    except requests.RequestException as exc:
        # A 4xx/5xx Response is falsy, so compare to None rather than testing truthiness.
        response = getattr(exc, "response", None)
        status = response.status_code if response is not None else None
        detail = f"HTTP {status}" if status is not None else type(exc).__name__
        print(f"Could not download PDF from {pdf_url} ({detail}).", file=sys.stderr)
        raise SystemExit(1) from None


    print("\n\nInteractive mode - Enter your questions (type 'q' to exit):")
    while True:
        user_query = input("\nYour question: ")
        if user_query.lower() in ['q']:
            break
        answer = rag.query(user_query)
        print(f"\nAnswer: {answer}")

if __name__ == "__main__":
    main()
