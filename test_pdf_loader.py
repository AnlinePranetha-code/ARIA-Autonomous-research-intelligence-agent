
from backend.pdf_loader import load_pdf, PDFProcessingError


# Replace this with the name of an actual research paper
PDF_PATH = "data/uploads/P01.pdf"


try:
    document = load_pdf(PDF_PATH)

    print("\nARIA PDF LOADER - SUCCESS")
    print("-" * 40)

    print("Document ID:", document["document_id"])
    print("Document:", document["document_name"])
    print("Title:", document["document_title"])
    print("Author:", document["document_author"])

    print("Total pages:", document["total_pages"])
    print("Extracted pages:", document["extracted_pages"])
    print("Total characters:", document["total_characters"])

    print("\nFIRST PAGE PREVIEW")
    print("-" * 40)

    first_page = document["pages"][0]

    print("Page number:", first_page["page_number"])
    print("Text:", first_page["text"][:500])

except PDFProcessingError as error:
    print("PDF processing failed:", error)
