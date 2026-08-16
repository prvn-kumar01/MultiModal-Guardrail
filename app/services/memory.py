import os
import chromadb
from app.core.config import settings
from app.utils.logger import get_logger

logger = get_logger("temporalshield.memory")

class TemporalMemory:
    def __init__(self):
        # Initialize embedding model locally
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        self.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        
        # Initialize ChromaDB persistent client
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        self.db = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection_name = "temporalshield_frames"
        
        # Get or create collection
        self.chroma_collection = self.db.get_or_create_collection(self.collection_name)
        
        # Queue to keep track of inserted frame IDs in order
        self.frame_history_keys = [] 
        
        # Reload state from existing DB if any
        existing_data = self.chroma_collection.get()
        if existing_data and existing_data["ids"]:
            self.frame_history_keys = existing_data["ids"]
            self._enforce_sliding_window()

    def add_frame(self, frame_id: str, text: str):
        """Adds a safe frame to the memory buffer and enforces the sliding window."""
        # Check for duplicate frame_id to prevent ChromaDB crash
        if frame_id in self.frame_history_keys:
            logger.warning(f"Frame {frame_id} already exists in memory. Skipping duplicate.")
            return
        
        # Generate embedding using HuggingFace model
        embedding = self.embed_model.get_text_embedding(text)
        
        # Add to ChromaDB
        self.chroma_collection.add(
            documents=[text],
            embeddings=[embedding],
            ids=[frame_id]
        )
        
        self.frame_history_keys.append(frame_id)
        self._enforce_sliding_window()
        logger.info(f"Frame {frame_id} added to temporal memory.")

    def _enforce_sliding_window(self):
        """Deletes older frames to maintain the max_window_size."""
        while len(self.frame_history_keys) > settings.max_window_size:
            oldest_frame_id = self.frame_history_keys.pop(0)
            try:
                self.chroma_collection.delete(ids=[oldest_frame_id])
                logger.info(f"Removed old frame from memory: {oldest_frame_id}")
            except Exception as e:
                logger.error(f"Error deleting old frame {oldest_frame_id} from ChromaDB: {e}")

    def get_recent_context(self) -> str:
        """Retrieves all recent frames from the memory window to form context."""
        if not self.frame_history_keys:
            return "No previous context available. This is the first frame."
            
        results = self.chroma_collection.get(ids=self.frame_history_keys, include=["documents"])
        if results and results["documents"]:
            # Format context nicely
            context_str = "Recent frames context (in chronological order):\n"
            # ChromaDB doesn't guarantee order, so we map it
            doc_map = {doc_id: doc for doc_id, doc in zip(results["ids"], results["documents"])}
            
            for f_id in self.frame_history_keys:
                if f_id in doc_map:
                    context_str += f"- Frame {f_id}: {doc_map[f_id]}\n"
            return context_str
            
        return "No previous context available."

# Singleton instance to be used across the app
memory_manager = TemporalMemory()
