import numpy as np
import time
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class ClientSession:
    def __init__(self, client_id: str, config: Any):
        self.client_id = client_id
        self.config = config
        self.audio_buffer = np.array([], dtype=np.float32)
        self.timestamp_offset = 0.0
        self.last_transcription_time = 0.0
        self.finalized_transcript: List[Dict[str, Any]] = []
        self.last_partial_text = ""
        self.same_output_count = 0
        
        # Audio settings
        self.sample_rate = config.audio.sample_rate
        self.max_buffer_size = int(config.audio.max_buffer_duration * self.sample_rate)

    def add_audio(self, audio_chunk: np.ndarray):
        """
        Add new audio chunk to the buffer.
        audio_chunk: numpy array of float32
        """
        self.audio_buffer = np.concatenate((self.audio_buffer, audio_chunk))
        
        # Prune buffer if it exceeds max size
        if len(self.audio_buffer) > self.max_buffer_size:
            # When pruning, we need to update the timestamp offset
            # However, in a live stream, we usually want to keep the context
            # for the current sentence. Pruning should be done carefully.
            # For now, just keep the last max_buffer_size samples.
            removed_samples = len(self.audio_buffer) - self.max_buffer_size
            self.audio_buffer = self.audio_buffer[-self.max_buffer_size:]
            self.timestamp_offset += removed_samples / self.sample_rate

    def clear_buffer(self):
        self.audio_buffer = np.array([], dtype=np.float32)
        self.timestamp_offset = 0.0

    def update_finalized(self, segments: List[Dict[str, Any]]):
        """
        Update the finalized transcript and move the timestamp offset.
        """
        if not segments:
            return
            
        # All segments except the last one are considered finalized
        # unless we have stability logic for the last one.
        finalized = segments[:-1]
        for seg in finalized:
            self.finalized_transcript.append(seg)
            # Update offset to the end of the last finalized segment
            self.timestamp_offset += seg["end"]
            
        # The last segment is partial
        return segments[-1] if segments else None
