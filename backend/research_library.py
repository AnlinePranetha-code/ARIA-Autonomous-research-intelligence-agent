import json
from datetime import datetime
from pathlib import Path


LIBRARY_PATH = Path("data/research_library.json")
LIBRARY_PATH.parent.mkdir(parents=True, exist_ok=True)


class ResearchLibrary:

    def __init__(self):
        self.documents = self._load_library()

    def _load_library(self):

        if not LIBRARY_PATH.exists():
            return []

        try:
            with open(
                LIBRARY_PATH,
                "r",
                encoding="utf-8"
            ) as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):
            raise ValueError(
                "Research library file is invalid or unavailable."
            )

    def _save_library(self):

        with open(
            LIBRARY_PATH,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.documents,
                file,
                indent=4,
                ensure_ascii=False
            )

    def add_document(self, document):

        if not isinstance(document, dict):
            raise ValueError("Invalid document.")

        document_id = document.get("document_id")

        if not document_id:
            raise ValueError("Document ID is required.")

        # Prevent duplicate registration
        for existing in self.documents:
            if existing["document_id"] == document_id:
                return {
                    "status": "already_exists",
                    "document": existing
                }

        library_entry = {
            "document_id": document_id,
            "document_name": document.get(
                "document_name", "Unknown"
            ),
            "document_title": document.get(
                "document_title", "Unknown"
            ),
            "document_author": document.get(
                "document_author", "Unknown"
            ),
            "total_pages": document.get(
                "total_pages", 0
            ),
            "total_characters": document.get(
                "total_characters", 0
            ),
            "added_at": datetime.now().isoformat(
                timespec="seconds"
            )
        }

        self.documents.append(library_entry)
        self._save_library()

        return {
            "status": "added",
            "document": library_entry
        }

    def list_documents(self):

        return self.documents.copy()

    def get_document(self, document_id):

        for document in self.documents:
            if document["document_id"] == document_id:
                return document

        return None

    def remove_document(self, document_id):

        for index, document in enumerate(self.documents):

            if document["document_id"] == document_id:

                removed_document = self.documents.pop(index)
                self._save_library()

                return {
                    "status": "removed",
                    "document": removed_document
                }

        return {
            "status": "not_found",
            "document": None
        }