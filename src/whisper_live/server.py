import asyncio
import logging
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import json

from .config import load_config
from .transcriber import Transcriber
from .vad import VAD
from .stream_processor import StreamProcessor

# Setup logging
config = load_config()
logging.basicConfig(
    level=getattr(logging, config.logging.level),
    format=config.logging.format
)
# Reduce noise from third party libraries
logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

app = FastAPI(title="Whisper Live Transcription")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.server.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
transcriber = Transcriber(config.model)
vad = VAD(config.vad)
processor = StreamProcessor(config, transcriber, vad)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = f"{websocket.client.host}:{websocket.client.port}"
    logger.info(f"Client connected: {client_id}")
    
    processor.create_session(client_id)
    
    async def send_to_client(data: dict):
        try:
            # Use send_text for JSON to avoid overhead of send_json if possible, 
            # but send_json is fine.
            await websocket.send_json(data)
        except Exception:
            # Silent fail on send if connection is closing
            pass

    # Start transcription loop for this client
    transcription_task = asyncio.create_task(
        processor.run_transcription_loop(client_id, send_to_client)
    )
    
    try:
        while True:
            # Receive message from client
            # Use a timeout to check for disconnection more frequently if needed,
            # but receive() is generally fine.
            message = await websocket.receive()
            
            if "bytes" in message:
                # Binary audio data
                audio_bytes = message["bytes"]
                # Convert bytes to float32 numpy array
                # Assuming 16-bit PCM mono
                audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                await processor.process_audio(client_id, audio_data)
                
            elif "text" in message:
                # JSON control message
                try:
                    data = json.loads(message["text"])
                    # Only log important control messages
                    if data.get("type") != "ping":
                        logger.debug(f"Received control message from {client_id}: {data}")
                except json.JSONDecodeError:
                    pass
            
            elif message.get("type") == "websocket.disconnect":
                break
                    
    except (WebSocketDisconnect, asyncio.CancelledError):
        logger.info(f"Client disconnected: {client_id}")
    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}")
    finally:
        processor.remove_session(client_id)
        if not transcription_task.done():
            transcription_task.cancel()
            try:
                await asyncio.wait_for(transcription_task, timeout=0.5)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        logger.info(f"Session cleaned up for {client_id}")

def main():
    uvicorn.run(
        "whisper_live.server:app",
        host=config.server.host,
        port=config.server.port,
        reload=False,
        log_level="warning"
    )

if __name__ == "__main__":
    main()
