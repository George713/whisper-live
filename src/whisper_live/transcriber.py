import torch
from faster_whisper import WhisperModel
import numpy as np
from typing import Optional, List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class Transcriber:
    def __init__(self, config: Any):
        self.config = config
        self.model_size = config.size
        self.device = config.device
        self.compute_type = config.compute_type
        self.model_path = config.model_path
        
        # Initialize model
        # If model_path is provided, use it, otherwise use model_size to download/load
        model_to_load = self.model_path if self.model_path else self.model_size
        
        logger.info(f"Loading Whisper model: {model_to_load} on {self.device} with {self.compute_type}")
        
        try:
            self.model = WhisperModel(
                model_to_load,
                device=self.device,
                compute_type=self.compute_type
            )
        except Exception as e:
            logger.error(f"Failed to initialize model on {self.device}: {e}")
            if self.device == "cuda":
                logger.info("Falling back to CPU with int8")
                self.device = "cpu"
                self.compute_type = "int8"
                self.model = WhisperModel(
                    model_to_load,
                    device="cpu",
                    compute_type="int8"
                )
            else:
                raise
        
    def transcribe(self, audio: np.ndarray, language: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Transcribe audio array.
        audio: numpy array of float32
        """
        try:
            segments, info = self.model.transcribe(
                audio,
                beam_size=self.config.beam_size,
                language=language or self.config.language,
                condition_on_previous_text=True
            )
        except Exception as e:
            if "cuDNN" in str(e) and self.device == "cuda":
                logger.error(f"Transcription failed on CUDA due to cuDNN error: {e}")
                logger.info("Falling back to CPU for this and future transcriptions")
                # Re-initialize model on CPU
                model_to_load = self.model_path if self.model_path else self.model_size
                self.device = "cpu"
                self.compute_type = "int8"
                self.model = WhisperModel(
                    model_to_load,
                    device="cpu",
                    compute_type="int8"
                )
                # Retry transcription
                segments, info = self.model.transcribe(
                    audio,
                    beam_size=self.config.beam_size,
                    language=language or self.config.language,
                    condition_on_previous_text=True
                )
            else:
                raise
        
        results = []
        for segment in segments:
            results.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                "no_speech_prob": segment.no_speech_prob
            })
            
        return results
