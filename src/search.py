"""
Vector similarity search module.
"""
from typing import List, Dict
import numpy as np
import sys
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from embeddings import EmbeddingGenerator
from database import Database


class VectorSearch:
    """Vector similarity search functionality."""
    
    def __init__(self, db: Database, embedding_generator: EmbeddingGenerator):
        """
        Initialize vector search.
        
        Args:
            db: Database instance
            embedding_generator: EmbeddingGenerator instance
        """
        self.db = db
        self.embedding_generator = embedding_generator
    
    def search_similar(self, query_text: str, top_k: int = 5) -> List[Dict]:
        """
        Search for similar chunks using semantic similarity.
        
        Args:
            query_text: Search query text
            top_k: Number of top results to return
            
        Returns:
            List of dictionaries with chunk information and similarity scores
        """
        # Generate embedding for query
        query_embedding = self.embedding_generator.generate_embedding(query_text)
        
        # Search in database
        results = self.db.search_similar(query_embedding, top_k=top_k)
        
        return results
    
    def search_similar_batch(self, query_texts: List[str], top_k: int = 5) -> List[List[Dict]]:
        """
        Search for similar chunks for multiple queries.
        
        Args:
            query_texts: List of search query texts
            top_k: Number of top results per query
            
        Returns:
            List of result lists (one per query)
        """
        # Generate embeddings for all queries
        query_embeddings = self.embedding_generator.generate_embeddings_batch(query_texts)
        
        # Search for each query
        all_results = []
        for query_embedding in query_embeddings:
            results = self.db.search_similar(query_embedding, top_k=top_k)
            all_results.append(results)
        
        return all_results
