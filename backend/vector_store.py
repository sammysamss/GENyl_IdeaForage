from langchain.vectorstores import FAISS
from langchain.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from typing import List, Dict, Any
import os
import pickle
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, embedding_model: str = "nomic-embed-text", persist_directory: str = "./vector_db"):
        """
        Initialize the vector store with Ollama embeddings and FAISS
        
        Args:
            embedding_model: Ollama embedding model name
            persist_directory: Directory to persist the vector store
        """
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize or load existing vector store
        self.vector_store = self._load_or_create_vector_store()
    
    def _load_or_create_vector_store(self) -> FAISS:
        """Load existing vector store or create a new one"""
        vector_store_path = os.path.join(self.persist_directory, "faiss_index")
        
        if os.path.exists(vector_store_path):
            try:
                logger.info("Loading existing vector store...")
                return FAISS.load_local(vector_store_path, self.embeddings)
            except Exception as e:
                logger.warning(f"Failed to load existing vector store: {e}")
                logger.info("Creating new vector store...")
        
        # Create new vector store with a dummy document
        initial_docs = [Document(page_content="Initial document", metadata={"source": "init"})]
        vector_store = FAISS.from_documents(initial_docs, self.embeddings)
        self._save_vector_store(vector_store)
        return vector_store
    
    def _save_vector_store(self, vector_store: FAISS = None):
        """Save the vector store to disk"""
        if vector_store is None:
            vector_store = self.vector_store
        
        vector_store_path = os.path.join(self.persist_directory, "faiss_index")
        vector_store.save_local(vector_store_path)
        logger.info(f"Vector store saved to {vector_store_path}")
    
    def add_document(self, text: str, metadata: Dict[str, Any] = None) -> None:
        """
        Add a single document to the vector store
        
        Args:
            text: Document text content
            metadata: Document metadata
        """
        if metadata is None:
            metadata = {}
        
        # Split text into chunks
        chunks = self.text_splitter.split_text(text)
        
        # Create documents from chunks
        documents = [
            Document(page_content=chunk, metadata={**metadata, "chunk_id": i})
            for i, chunk in enumerate(chunks)
        ]
        
        # Add documents to vector store
        self.vector_store.add_documents(documents)
        self._save_vector_store()
        
        logger.info(f"Added {len(documents)} document chunks to vector store")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add multiple documents to the vector store
        
        Args:
            documents: List of documents with 'text' and optional 'metadata' keys
        """
        all_docs = []
        
        for doc in documents:
            text = doc.get('text', '')
            metadata = doc.get('metadata', {})
            
            # Split text into chunks
            chunks = self.text_splitter.split_text(text)
            
            # Create documents from chunks
            doc_chunks = [
                Document(page_content=chunk, metadata={**metadata, "chunk_id": i})
                for i, chunk in enumerate(chunks)
            ]
            all_docs.extend(doc_chunks)
        
        # Add all documents to vector store
        self.vector_store.add_documents(all_docs)
        self._save_vector_store()
        
        logger.info(f"Added {len(all_docs)} document chunks to vector store")
    
    def similarity_search(self, query: str, k: int = 5, filter_metadata: Dict[str, Any] = None) -> List[Document]:
        """
        Perform similarity search on the vector store
        
        Args:
            query: Search query
            k: Number of results to return
            filter_metadata: Optional metadata filters
        
        Returns:
            List of relevant documents
        """
        try:
            if filter_metadata:
                # FAISS doesn't support metadata filtering directly, so we'll filter after retrieval
                results = self.vector_store.similarity_search(query, k=k*2)  # Get more to filter
                filtered_results = []
                
                for doc in results:
                    if all(doc.metadata.get(key) == value for key, value in filter_metadata.items()):
                        filtered_results.append(doc)
                        if len(filtered_results) >= k:
                            break
                
                return filtered_results
            else:
                return self.vector_store.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"Error performing similarity search: {e}")
            return []
    
    def similarity_search_with_score(self, query: str, k: int = 5) -> List[tuple]:
        """
        Perform similarity search with relevance scores
        
        Args:
            query: Search query
            k: Number of results to return
        
        Returns:
            List of tuples (document, score)
        """
        try:
            return self.vector_store.similarity_search_with_score(query, k=k)
        except Exception as e:
            logger.error(f"Error performing similarity search with score: {e}")
            return []
    
    def get_relevant_context(self, query: str, section_type: str = None, k: int = 3) -> List[str]:
        """
        Get relevant context for a query, optionally filtered by section type
        
        Args:
            query: Search query
            section_type: Optional section type filter
            k: Number of results to return
        
        Returns:
            List of relevant text chunks
        """
        filter_metadata = {"section": section_type} if section_type else None
        docs = self.similarity_search(query, k=k, filter_metadata=filter_metadata)
        
        return [doc.page_content for doc in docs]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        try:
            # Get total number of documents (this is an approximation)
            total_docs = len(self.vector_store.docstore._dict) if hasattr(self.vector_store, 'docstore') else 0
            
            return {
                "total_documents": total_docs,
                "embedding_model": self.embedding_model,
                "persist_directory": self.persist_directory,
                "text_splitter_chunk_size": self.text_splitter._chunk_size,
                "text_splitter_chunk_overlap": self.text_splitter._chunk_overlap
            }
        except Exception as e:
            logger.error(f"Error getting vector store stats: {e}")
            return {"error": str(e)}
    
    def clear_vector_store(self) -> None:
        """Clear all documents from the vector store"""
        # Create a new empty vector store
        initial_docs = [Document(page_content="Initial document", metadata={"source": "init"})]
        self.vector_store = FAISS.from_documents(initial_docs, self.embeddings)
        self._save_vector_store()
        logger.info("Vector store cleared")
    
    def delete_documents_by_metadata(self, metadata_filter: Dict[str, Any]) -> None:
        """
        Delete documents matching metadata filter
        Note: FAISS doesn't support direct deletion, so this recreates the vector store
        """
        try:
            # Get all documents
            all_docs = []
            for doc_id, doc in self.vector_store.docstore._dict.items():
                # Check if document matches filter
                if not all(doc.metadata.get(key) == value for key, value in metadata_filter.items()):
                    all_docs.append(doc)
            
            # Recreate vector store with filtered documents
            if all_docs:
                self.vector_store = FAISS.from_documents(all_docs, self.embeddings)
            else:
                # If no documents remain, create with dummy document
                initial_docs = [Document(page_content="Initial document", metadata={"source": "init"})]
                self.vector_store = FAISS.from_documents(initial_docs, self.embeddings)
            
            self._save_vector_store()
            logger.info(f"Deleted documents matching filter: {metadata_filter}")
        except Exception as e:
            logger.error(f"Error deleting documents: {e}")
    
    def get_documents_by_metadata(self, metadata_filter: Dict[str, Any]) -> List[Document]:
        """Get all documents matching metadata filter"""
        try:
            matching_docs = []
            for doc_id, doc in self.vector_store.docstore._dict.items():
                if all(doc.metadata.get(key) == value for key, value in metadata_filter.items()):
                    matching_docs.append(doc)
            return matching_docs
        except Exception as e:
            logger.error(f"Error getting documents by metadata: {e}")
            return []