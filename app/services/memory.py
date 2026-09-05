import os
import chromadb
from app.core.config import settings
from app.utils.logger import get_logger

logger = get_logger("multimodel_guardrail.memory")

class TemporalMemory:
    def __init__(self):
        # Initialize embedding model locally
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        self.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        
        # Initialize ChromaDB persistent client
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        self.db = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection_name = "multimodel_guardrail_frames"
        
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

    def _get_chronological_context(self) -> str:
        """Retrieves frames in chronological order from the current sliding window."""
        if not self.frame_history_keys:
            return ""
            
        results = self.chroma_collection.get(ids=self.frame_history_keys, include=["documents"])
        if results and results["documents"]:
            context_str = ""
            doc_map = {doc_id: doc for doc_id, doc in zip(results["ids"], results["documents"])}
            
            for f_id in self.frame_history_keys:
                if f_id in doc_map:
                    context_str += f"- Frame {f_id}: {doc_map[f_id]}\n"
            return context_str
            
        return ""

    def get_recent_context(self, current_text: str = None) -> str:
        """Retrieves hybrid context: chronological sliding window + semantic search.
        
        Args:
            current_text: If provided, also performs semantic similarity search
                         against the full history to find relevant past frames.
        """
        # Part 1: Chronological context (last N frames in order)
        chrono_context = self._get_chronological_context()
        
        if chrono_context:
            context = f"Recent frames context (in chronological order):\n{chrono_context}"
        else:
            return "No previous context available. This is the first frame."

        # Part 2: Semantic similarity search (find historically relevant frames)
        if current_text and self.chroma_collection.count() > 0:
            try:
                query_embedding = self.embed_model.get_text_embedding(current_text)
                results = self.chroma_collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(3, self.chroma_collection.count()),
                    include=["documents", "distances"]
                )
                if results and results["documents"] and results["documents"][0]:
                    # Filter out frames already in chronological context
                    semantic_frames = []
                    for doc, doc_id in zip(results["documents"][0], results["ids"][0]):
                        if doc_id not in self.frame_history_keys:
                            semantic_frames.append(f"- {doc_id}: {doc}")
                    
                    if semantic_frames:
                        context += f"\nSemantically similar past frames (outside current window):\n"
                        context += "\n".join(semantic_frames) + "\n"
            except Exception as e:
                logger.warning(f"Semantic search failed (non-critical): {e}")

        return context

    def clear_memory(self):
        """Resets the temporal memory and empties the ChromaDB collection."""
        try:
            if self.frame_history_keys:
                self.chroma_collection.delete(ids=self.frame_history_keys)
            self.frame_history_keys = []
            logger.info("Temporal memory successfully cleared.")
        except Exception as e:
            logger.error(f"Error clearing temporal memory: {e}")
            self.frame_history_keys = []

    def get_frame_count(self) -> int:
        """Returns the number of frames currently in memory."""
        return len(self.frame_history_keys)

    def get_stored_frames(self) -> list:
        """Returns a list of currently stored frame IDs and their descriptions."""
        if not self.frame_history_keys:
            return []
        try:
            results = self.chroma_collection.get(ids=self.frame_history_keys, include=["documents"])
            doc_map = {doc_id: doc for doc_id, doc in zip(results["ids"], results["documents"])} if results else {}
            return [{"frame_id": f_id, "text": doc_map.get(f_id, "")} for f_id in self.frame_history_keys]
        except Exception as e:
            logger.error(f"Error fetching stored frames: {e}")
            return []

# Singleton instance to be used across the app
memory_manager = TemporalMemory()
