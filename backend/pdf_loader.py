
import hashlib
from pathlib import Path

import pymupdf  # PyMuPDF


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be processed."""
    pass


def load_pdf(pdf_path):
    """
    Extract text from a PDF while preserving page-level metadata.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Dictionary containing document metadata and extracted pages.
    """

    pdf_path = Path(pdf_path)

    # Validate file existence
    if not pdf_path.exists():
        raise PDFProcessingError(
            f"PDF file not found: {pdf_path}"
        )

    # Validate file extension
    if pdf_path.suffix.lower() != ".pdf":
        raise PDFProcessingError(
            "Only PDF files are supported."
        )

    if pdf_path.stat().st_size == 0:
        raise PDFProcessingError(
            "The uploaded PDF is empty."
        )

    # Generate a unique document ID using file content
    file_hash = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()

    document_id = file_hash[:16]

    pages = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            # Check for password-protected PDFs
            if pdf.is_encrypted:
                raise PDFProcessingError(
                    "Password-protected PDFs are not supported."
                )

            total_pages = len(pdf)

            if total_pages == 0:
                raise PDFProcessingError(
                    "The PDF contains no pages."
                )

            # Extract document metadata
            metadata = pdf.metadata or {}

            document_title = (
                metadata.get("title")
                or pdf_path.stem
            )

            document_author = (
                metadata.get("author")
                or "Unknown"
            )

            # Extract text page by page
            for page_index, page in enumerate(pdf):

                page_text = page.get_text(
                    "text",
                    sort=True
                ).strip()

                # Preserve actual PDF page number
                page_number = page_index + 1

                # Skip pages without extractable text
                if not page_text:
                    continue

                pages.append({
                    "page_number": page_number,
                    "text": page_text,
                    "character_count": len(page_text)
                })

    except PDFProcessingError:
        raise

    except Exception as error:
        raise PDFProcessingError(
            f"Unable to process PDF: {str(error)}"
        ) from error

    if not pages:
        raise PDFProcessingError(
            "No extractable text found. "
            "The PDF may contain scanned images. "
            "OCR support can be added later."
        )

    # Calculate extraction statistics
    total_characters = sum(
        page["character_count"]
        for page in pages
    )

    # Final document structure
    document = {
        "document_id": document_id,
        "document_name": pdf_path.name,
        "document_title": document_title,
        "document_author": document_author,
        "total_pages": total_pages,
        "extracted_pages": len(pages),
        "total_characters": total_characters,
        "pages": pages
    }

    return document
