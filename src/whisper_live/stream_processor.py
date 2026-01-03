import asyncio
import numpy as np
import logging
import time
from typing import Dict, Any, Optional, List
from .transcriber import Transcriber
from .vad import VAD
from .client_session import ClientSession

logger = logging.getLogger(__name__)

class StreamProcessor:
    def __init__(self, config: Any, transcriber: Transcriber, vad: VAD):
        self.config = config
        self.transcriber = transcriber
        self.vad = vad
        self.sessions: Dict[str, ClientSession] = {}

    def create_session(self, client_id: str) -> ClientSession:
        session = ClientSession(client_id, self.config)
        self.sessions[client_id] = session
        return session

    def remove_session(self, client_id: str):
        if client_id in self.sessions:
            del self.sessions[client_id]

    async def process_audio(self, client_id: str, audio_chunk: np.ndarray):
        """
        Receive audio chunk and add to session buffer.
        """
        if client_id not in self.sessions:
            return
        
        session = self.sessions[client_id]
        session.add_audio(audio_chunk)

    async def run_transcription_loop(self, client_id: str, send_callback):
        """
        Continuous loop to transcribe the session's audio buffer.
        """
        if client_id not in self.sessions:
            return

        session = self.sessions[client_id]
        interval = self.config.transcription.interval
        
        # Minimum audio duration required before starting transcription (2 seconds)
        min_audio_duration = 2.0
        min_samples = int(min_audio_duration * self.config.audio.sample_rate)
        
        while client_id in self.sessions:
            start_time = time.time()
            
            # Check if we have enough audio to transcribe (at least 2 seconds)
            if len(session.audio_buffer) >= min_samples:
                # 1. VAD check
                if self.vad.is_speech(session.audio_buffer):
                    try:
                        # Transcribe the entire buffer for maximum context and accuracy
                        segments = self.transcriber.transcribe(session.audio_buffer)
                        
                        if segments:
                            # Combine all segments into a single full transcript
                            full_text = " ".join([seg["text"].strip() for seg in segments]).strip()
                            
                            if full_text:
                                # Stability check for the full text
                                if full_text == session.last_partial_text:
                                    session.same_output_count += 1
                                else:
                                    session.same_output_count = 0
                                    session.last_partial_text = full_text
                                
                                is_final = session.same_output_count >= self.config.transcription.same_output_threshold
                                
                                # Send the entire accumulated transcript back to the client
                                await send_callback({
                                    "text": full_text,
                                    "completed": is_final,
                                    # Include metadata for the whole range
                                    "start": segments[0]["start"],
                                    "end": segments[-1]["end"]
                                })
                                
                                if is_final:
                                    # When finalized, we reset stability but we DO NOT prune the buffer
                                    # as per user request to keep the entire message context.
                                    # The ClientSession.max_buffer_duration will still prevent infinite growth.
                                    session.last_partial_text = ""
                                    session.same_output_count = 0

                    except Exception as e:
                        logger.error(f"Transcription error for {client_id}: {e}")
                
            # Sleep to maintain the interval
            elapsed = time.time() - start_time
            sleep_time = max(0.01, interval - elapsed)
            await asyncio.sleep(sleep_time)
