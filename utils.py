import pdfplumber
from docx import Document

# -----------------------------
# Read PDF
# -----------------------------
def extract_pdf_text(uploaded_file):
    text = ""

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"

    return text

# -----------------------------
# Read DOCX
# -----------------------------
def extract_docx_text(uploaded_file):

    document = Document(uploaded_file)

    text = []

    for paragraph in document.paragraphs:
        text.append(paragraph.text)

    return "\n".join(text)