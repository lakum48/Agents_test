from __future__ import annotations

import argparse

from app.config import Settings, resolve_project_path
from app.rag.loader import load_companies
from app.rag.vector_store import LocalTfidfVectorStore


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Seed local vector store from company knowledge base.")
    parser.add_argument("--data", default=str(settings.knowledge_base_path), help="Path to companies JSON.")
    parser.add_argument("--out", default=str(settings.vector_store_path), help="Path to vector store JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = resolve_project_path(args.data)
    output_path = resolve_project_path(args.out)

    documents = load_companies(data_path)
    store = LocalTfidfVectorStore(documents)
    store.save(output_path)
    print(f"Seeded {len(documents)} company documents into {output_path}")


if __name__ == "__main__":
    main()

