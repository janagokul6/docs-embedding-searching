"""
PDF text extraction and chunking module.
"""
from typing import List, Dict
import pypdf


def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, any]]:
    """
    Extract text from PDF and return list of pages with text.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of dictionaries with 'page_number' and 'text' keys
    """
    pages = []
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = pypdf.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages, start=1):
                text = page.extract_text()
                if text.strip():  # Only add non-empty pages
                    pages.append({
                        'page_number': page_num,
                        'text': text
                    })
    except Exception as e:
        raise Exception(f"Error reading PDF: {str(e)}")
    
    return pages


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Split text into chunks with overlap.
    
    Args:
        text: Text to chunk
        chunk_size: Maximum size of each chunk
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at word boundary
        if end < len(text):
            # Look for the last space before the end
            last_space = text.rfind(' ', start, end)
            if last_space > start:
                end = last_space
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start position with overlap
        start = end - overlap if end < len(text) else len(text)
    
    return chunks


def process_pdf_to_chunks(pdf_path: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, any]]:
    """
    Process PDF and return chunks with metadata.
    
    Args:
        pdf_path: Path to the PDF file
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of dictionaries with chunk information:
        - chunk_text: The text content
        - chunk_index: Index of chunk within the page
        - page_number: Page number from PDF
        - metadata: Additional metadata (can be extended)
    """
    pages = extract_text_from_pdf(pdf_path)
    all_chunks = []
    
    for page in pages:
        page_text = page['text']
        page_number = page['page_number']
        
        # Chunk the page text
        chunks = chunk_text(page_text, chunk_size, overlap)
        
        for chunk_index, chunk_text_content in enumerate(chunks):
            all_chunks.append({
                'chunk_text': chunk_text_content,
                'chunk_index': chunk_index,
                'page_number': page_number,
                'metadata': {
                    'source': pdf_path,
                    'total_chunks_in_page': len(chunks)
                }
            })
    
    return all_chunks
