# FEATURE 1 + 2: Load research papers and keep document name, page and section metadata.

import re  # "re" = regular expressions, used to recognise section headings
from pathlib import Path  # Path makes working with file names easy and cross-platform

from pypdf import PdfReader  # pypdf reads text out of PDF files


# Section names that appear in almost every research paper.
KNOWN_SECTIONS = [
    "abstract", "introduction", "related work", "background",  # usual opening sections
    "method", "methods", "methodology", "approach",  # how the work was done
    "experiments", "experimental setup", "evaluation",  # how it was tested
    "results", "discussion", "limitations",  # what was found
    "conclusion", "conclusions", "future work",  # how the paper ends
    "references", "acknowledgements", "acknowledgments", "appendix",  # back matter
]

# Pattern for numbered headings such as "1 Introduction", "3.2 Training Setup" or "4. Results".
NUMBERED_HEADING = re.compile(
    r"^(\d+(\.\d+)*)\.?\s+"  # a number like 1, 3.2 or 4. followed by spaces
    r"[A-Z][A-Za-z0-9\-:,&()' ]{2,70}$"  # then a short title that starts with a capital letter
)

# Pattern for Roman-numeral headings such as "II. RELATED WORK" (used by IEEE papers).
ROMAN_HEADING = re.compile(
    r"^(I|II|III|IV|V|VI|VII|VIII|IX|X)\.\s+"  # a Roman numeral, a dot and spaces
    r"[A-Z][A-Za-z0-9\-:,&()' ]{2,70}$"  # then a short title that starts with a capital letter
)


class PDFLoader:  # A class that turns one PDF into a list of text blocks with metadata

    def detect_heading(self, line: str):  # Returns the heading text if this line is a heading, else None
        clean = line.strip()  # Remove spaces and line breaks around the line

        if not clean or len(clean) > 80:  # Empty lines and long lines are never headings
            return None  # Not a heading

        if clean.endswith("."):  # Headings rarely end with a full stop, sentences do
            return None  # Not a heading

        if clean.lower().rstrip(":") in KNOWN_SECTIONS:  # e.g. "Abstract" or "REFERENCES:"
            return clean.rstrip(":").title()  # Return it in "Title Case" so names look consistent

        if len(clean.split()) > 10:  # A heading has few words; long lines are normal text
            return None  # Not a heading

        if NUMBERED_HEADING.match(clean):  # e.g. "3.2 Training Setup"
            return clean  # Keep the number, it helps the reader find the section

        if ROMAN_HEADING.match(clean):  # e.g. "II. RELATED WORK"
            return clean  # Keep it as written

        return None  # Nothing matched, so this is ordinary text

    def load(self, file_path) -> list[dict]:  # Reads a PDF and returns its text split by page and section
        path = Path(file_path)  # Turn the string into a Path object
        reader = PdfReader(path)  # Open the PDF
        document_name = path.name  # The file name, e.g. "attention.pdf", is stored with every block

        blocks = []  # The final list of text blocks we return
        current_section = "Front Matter"  # Text before the first heading (title, authors) gets this name

        for page_number, page in enumerate(reader.pages, start=1):  # Go through pages, counting from 1
            page_text = page.extract_text() or ""  # Get the page text ("" if the page has none)
            lines = []  # Lines collected for the section we are currently in

            for line in page_text.splitlines():  # Look at the page one line at a time
                heading = self.detect_heading(line)  # Is this line a section heading?

                if heading:  # A new section starts here
                    self._save_block(blocks, document_name, page_number, current_section, lines)  # Save the text collected so far
                    current_section = heading  # From now on, text belongs to the new section
                    lines = [line]  # Start the new block with the heading line itself
                else:  # Ordinary text line
                    lines.append(line)  # Add it to the current block

            self._save_block(blocks, document_name, page_number, current_section, lines)  # Save what is left at the end of the page
            # Note: current_section is NOT reset, because a section often continues onto the next page.

        return blocks  # Each block = {document, page, section, text}

    def _save_block(self, blocks, document_name, page, section, lines):  # Helper that stores one block
        text = "\n".join(lines).strip()  # Join the lines back into one piece of text

        if text:  # Skip empty blocks (for example, a heading at the very end of a page)
            blocks.append({  # Add the block with all its metadata
                "document": document_name,  # Which paper this text came from
                "page": page,  # Which page (1-based, like a PDF viewer)
                "section": section,  # Which section heading it sits under
                "text": text,  # The actual text
            })

# Note: section detection is a heuristic (a smart guess based on how headings look).
# It works for most papers, but unusual layouts can cause a missed or wrong heading.
# Scanned PDFs (images of text) have no extractable text and would need OCR.
