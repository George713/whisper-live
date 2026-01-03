import torch
import numpy as np
from typing import Any
import logging

logger = logging.getLogger(__name__)

class VAD:
    def __init__(self, config: Any):
        self.config = config
        try:
            import torchaudio
            logger.info(f"Torchaudio version: {torchaudio.__version__}")
        except ImportError:
            logger.error("Torchaudio not found. Please install it with 'pip install torchaudio' or 'uv add torchaudio'")
            raise

        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=True
        )
        (self.get_speech_timestamps, _, self.read_audio, _, _) = self.utils
        
    def is_speech(self, audio: np.ndarray, sample_rate: int = 16000) -> bool:
        """
        Check if the audio chunk contains speech.
        """
        if not self.config.enabled:
            return True
            
        # Convert to torch tensor
        audio_tensor = torch.from_numpy(audio)
        
        # Get speech timestamps
        speech_timestamps = self.get_speech_timestamps(
            audio_tensor, 
            self.model, 
            sampling_rate=sample_rate,
            threshold=self.config.threshold,
            min_speech_duration_ms=int(self.config.min_speech_duration * 1000),
            min_silence_duration_ms=int(self.config.min_silence_duration * 1000)
        )
        
        return len(speech_timestamps) > 0

    def get_speech_segments(self, audio: np.ndarray, sample_rate: int = 16000):
        """
        Get speech segments from audio.
        """
        audio_tensor = torch.from_numpy(audio)
        return self.get_speech_timestamps(
            audio_tensor, 
            self.model, 
            sampling_rate=sample_rate,
            threshold=self.config.threshold,
            min_speech_duration_ms=int(self.config.min_speech_duration * 1000),
            min_silence_duration_ms=int(self.config.min_silence_duration * 1000)
        )
