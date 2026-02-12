"""
Main orchestration script for PDF processing, embedding generation, and search.
"""
import os
import sys
import argparse
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from pdf_processor import process_pdf_to_chunks
from embeddings import EmbeddingGenerator
from database import Database
from search import VectorSearch


def process_pdf(pdf_path: str, chunk_size: int = 1000, overlap: int = 200):
    """
    Process PDF: extract text, chunk, generate embeddings, and store in database.
    
    Args:
        pdf_path: Path to PDF file
        chunk_size: Size of text chunks
        overlap: Overlap between chunks
    """
    print(f"Processing PDF: {pdf_path}")
    
    # Initialize components
    print("Initializing database...")
    db = Database()
    
    print("Initializing embedding generator...")
    embedding_generator = EmbeddingGenerator()
    print(f"Using model: {embedding_generator.model_name} (dimension: {embedding_generator.get_dimension()})")
    
    # Process PDF
    print("Extracting and chunking text from PDF...")
    chunks = process_pdf_to_chunks(pdf_path, chunk_size=chunk_size, overlap=overlap)
    print(f"Created {len(chunks)} chunks")
    
    # Generate embeddings
    print("Generating embeddings...")
    texts = [chunk['chunk_text'] for chunk in chunks]
    embeddings = embedding_generator.generate_embeddings_batch(texts)
    print(f"Generated {len(embeddings)} embeddings")
    
    # Store in database
    print("Storing chunks and embeddings in database...")
    db.insert_chunks(chunks, embeddings)
    print("Successfully stored all chunks and embeddings!")
    
    db.close()


def search_documents(query: str, top_k: int = 5):
    """
    Search documents using semantic similarity.
    
    Args:
        query: Search query text
        top_k: Number of results to return
    """
    print(f"Searching for: '{query}'")
    
    # Initialize components
    db = Database()
    embedding_generator = EmbeddingGenerator()
    search = VectorSearch(db, embedding_generator)
    
    # Perform search
    results = search.search_similar(query, top_k=top_k)
    
    if not results:
        print("No results found.")
    else:
        print(f"\nFound {len(results)} results:\n")
        for i, result in enumerate(results, 1):
            print(f"Result {i} (Similarity: {result['similarity']:.4f})")
            print(f"Page: {result['page_number']}, Chunk: {result['chunk_index']}")
            print(f"Text: {result['chunk_text'][:200]}...")
            print("-" * 80)
    
    db.close()


def view_chunks(limit: int = 10):
    """
    View stored chunks.
    
    Args:
        limit: Number of chunks to display
    """
    db = Database()
    cursor = db.conn.cursor()
    
    try:
        cursor.execute("""
            SELECT id, chunk_text, page_number, chunk_index, created_at
            FROM document_chunks
            ORDER BY id
            LIMIT %s
        """, (limit,))
        
        chunks = cursor.fetchall()
        
        if not chunks:
            print("No chunks stored in database.")
        else:
            print(f"Showing {len(chunks)} chunks:\n")
            for chunk in chunks:
                chunk_id, text, page, chunk_idx, created_at = chunk
                print(f"ID: {chunk_id}, Page: {page}, Chunk Index: {chunk_idx}")
                print(f"Created: {created_at}")
                print(f"Text: {text[:150]}...")
                print("-" * 80)
    finally:
        cursor.close()
        db.close()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='PDF Vector Embedding and Search System')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Process PDF command
    process_parser = subparsers.add_parser('process-pdf', help='Process PDF and store embeddings')
    process_parser.add_argument('pdf_path', help='Path to PDF file')
    process_parser.add_argument('--chunk-size', type=int, default=1000, help='Chunk size in characters (default: 1000)')
    process_parser.add_argument('--overlap', type=int, default=200, help='Overlap between chunks (default: 200)')
    
    # Search command
    search_parser = subparsers.add_parser('search', help='Search documents')
    search_parser.add_argument('query', help='Search query')
    search_parser.add_argument('--top-k', type=int, default=5, help='Number of results (default: 5)')
    
    # View chunks command
    view_parser = subparsers.add_parser('view-chunks', help='View stored chunks')
    view_parser.add_argument('--limit', type=int, default=10, help='Number of chunks to display (default: 10)')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        if args.command == 'process-pdf':
            process_pdf(args.pdf_path, chunk_size=args.chunk_size, overlap=args.overlap)
        elif args.command == 'search':
            search_documents(args.query, top_k=args.top_k)
        elif args.command == 'view-chunks':
            view_chunks(limit=args.limit)
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
