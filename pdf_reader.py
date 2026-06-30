from pypdf import PdfReader

def extract_text_from_pdf(pdf_path):
    """
    Reads a PDF file and returns all the extracted text as a single string.
    """
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:  # Avoid None values
            text += page_text + "\n"

    return text