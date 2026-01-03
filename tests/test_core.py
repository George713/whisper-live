import pytest
import numpy as np
from whisper_live.config import Config, ModelConfig, VADConfig, AudioConfig, TranscriptionConfig
from whisper_live.client_session import ClientSession

def test_client_session_audio_buffer():
    config = Config(
        audio=AudioConfig(max_buffer_duration=1.0, sample_rate=16000)
    )
    session = ClientSession("test_client", config)
    
    # Add 0.5s of audio
    audio_chunk = np.zeros(8000, dtype=np.float32)
    session.add_audio(audio_chunk)
    assert len(session.audio_buffer) == 8000
    
    # Add another 1.0s of audio (total 1.5s, should prune to 1.0s)
    audio_chunk_2 = np.zeros(16000, dtype=np.float32)
    session.add_audio(audio_chunk_2)
    assert len(session.audio_buffer) == 16000
    assert session.timestamp_offset == 0.5

def test_config_loading():
    from whisper_live.config import load_config
    # This should return default config if file doesn't exist or is empty
    config = load_config("non_existent.yaml")
    assert isinstance(config, Config)
    assert config.model.size == "large-v3"
