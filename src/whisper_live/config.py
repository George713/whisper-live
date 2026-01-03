import yaml
import os
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = field(default_factory=lambda: ["*"])

@dataclass
class ModelConfig:
    size: str = "large-v3"
    model_path: Optional[str] = None
    device: str = "cuda"
    compute_type: str = "float16"
    beam_size: int = 5
    language: Optional[str] = None

@dataclass
class VADConfig:
    enabled: bool = True
    threshold: float = 0.5
    min_speech_duration: float = 0.1
    min_silence_duration: float = 0.5

@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 512
    max_buffer_duration: float = 60.0

@dataclass
class TranscriptionConfig:
    interval: float = 0.1
    same_output_threshold: int = 2
    enable_partial_results: bool = True

@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

def load_config(config_path: str = "config.yaml") -> Config:
    if not os.path.exists(config_path):
        return Config()
    
    with open(config_path, "r") as f:
        data = yaml.safe_load(f)
    
    return Config(
        server=ServerConfig(**data.get("server", {})),
        model=ModelConfig(**data.get("model", {})),
        vad=VADConfig(**data.get("vad", {})),
        audio=AudioConfig(**data.get("audio", {})),
        transcription=TranscriptionConfig(**data.get("transcription", {})),
        logging=LoggingConfig(**data.get("logging", {}))
    )
