from pypdf import PdfReader
import docx

def extract_text_from_file(file):
    """
    Extracts text from uploaded file based on type.
    Supports PDF, DOCX, TXT.
    """
    filename = file.name.lower()
    if filename.endswith('.pdf'):
        pdf = PdfReader(file)
        text = ''
        for page in pdf.pages:
            text += page.extract_text() + '\n'
    elif filename.endswith('.docx'):
        doc = docx.Document(file)
        text = '\n'.join([paragraph.text for paragraph in doc.paragraphs])
    elif filename.endswith('.txt'):
        text = str(file.read(), 'utf-8')
    else:
        text = ''
    return text