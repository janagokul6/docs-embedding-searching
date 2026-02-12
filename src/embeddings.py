"""
HuggingFace embedding generation module.
"""
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """Generate embeddings using HuggingFace sentence-transformers."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the HuggingFace model to use
                       Options: 'all-MiniLM-L6-v2' (384 dims) or 'all-mpnet-base-v2' (768 dims)
        """
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        # Get embedding dimension
        self.dimension = self.model.get_sentence_embedding_dimension()
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Numpy array of embeddings
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing
            
        Returns:
            List of numpy arrays of embeddings
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True
        )
        return [emb for emb in embeddings]
    
    def get_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        return self.dimension
