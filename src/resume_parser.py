
from pypdf import PdfReader
from docx import Document
import os


def extract_pdf_text(file_path):

    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def extract_docx_text(file_path):

    document = Document(file_path)

    text = ""

    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"

    # Extract text from tables too
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                text += cell.text + " "

    return text


def extract_resume_text(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError("Resume file not found.")

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        return extract_pdf_text(file_path)

    elif extension == ".docx":
        return extract_docx_text(file_path)

    else:
        raise ValueError("Only PDF and DOCX files are supported.")


if __name__ == "__main__":

    file_path = input("Enter resume file path: ").strip().strip('"')

    try:
        resume_text = extract_resume_text(file_path)

        if resume_text.strip():
            print("\nResume text extracted successfully!")
            print("\n========== EXTRACTED RESUME TEXT ==========")
            print(resume_text[:2000])
        else:
            print("No text found. The PDF may be scanned or image-based.")

    except Exception as error:
        print("Error:", error)
