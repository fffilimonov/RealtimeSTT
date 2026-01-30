#!/usr/bin/env python3
"""
Multi-Client WebSocket STT Server with MLX Support
Based on PR #284 architecture but simplified for MLX backend
"""
import asyncio
import websockets
import json
import sys
import os
import time
import threading
import uuid
from datetime import datetime
from collections import deque
import numpy as np
from scipy.signal import resample

# Add RealtimeSTT to path
sys.path.insert(0, '/Users/vf/asr/RealtimeSTT')
from RealtimeSTT import AudioToTextRecorder

class ClientSession:
    """Manages a single client session"""
    
    def __init__(self, session_id, model='medium', backend='mlx-whisper', language='en'):
        self.session_id = session_id
        self.model = model
        self.backend = backend
        self.language = language
        
        self.control_socket = None
        self.data_socket = None
        self.recorder = None
        self.recorder_ready = threading.Event()
        self.stop_recorder = False
        
        self.last_activity = time.time()
        self.created_at = time.time()
        
        self.message_queue = None  # Will be created when loop is set
        
        print(f"[{self.session_id[:8]}] Creating session (model={model}, backend={backend})")
        self._initialize_recorder()
    
    def _initialize_recorder(self):
        """Initialize RealtimeSTT recorder in background thread"""
        def recorder_thread():
            try:
                self.recorder = AudioToTextRecorder(
                    use_microphone=False,
                    spinner=False,
                    model=self.model,
                    backend=self.backend,
                    language=self.language,
                    silero_sensitivity=0.05,
                    post_speech_silence_duration=0.2,
                    min_length_of_recording=0.3,
                    min_gap_between_recordings=0.1,
                    on_realtime_transcription_update=self._on_realtime_text,
                    level=30,  # WARNING level
                )
                
                print(f"[{self.session_id[:8]}] Recorder initialized")
                self.recorder_ready.set()
                
                # Process transcriptions
                def process_text(text):
                    text = text.strip()
                    if text:
                        # Put message in queue instead of trying to send directly
                        try:
                            if self.message_queue:
                                self.message_queue.put_nowait({
                                    'type': 'fullSentence',
                                    'text': text
                                })
                                print(f"[{self.session_id[:8]}] Sentence queued: {text}")
                            else:
                                print(f"[{self.session_id[:8]}] No queue yet!")
                        except Exception as e:
                            print(f"[{self.session_id[:8]}] Queue error: {e}")
                
                while not self.stop_recorder:
                    if self.recorder:
                        self.recorder.text(process_text)
                        
            except Exception as e:
                print(f"[{self.session_id[:8]}] Recorder error: {e}")
                self.recorder_ready.set()
        
        self.recorder_thread = threading.Thread(target=recorder_thread, daemon=True)
        self.recorder_thread.start()
    
    def _on_realtime_text(self, text):
        """Handle real-time transcription updates"""
        if text.strip() and self.message_queue:
            try:
                self.message_queue.put_nowait({
                    'type': 'realtime',
                    'text': text
                })
            except Exception as e:
                print(f"[{self.session_id[:8]}] Queue error (realtime): {e}")
    
    async def _send_message(self, message):
        """Send message to client via data socket"""
        print(f"[{self.session_id[:8]}] Attempting to send: {message['type']}")
        if not self.data_socket:
            print(f"[{self.session_id[:8]}] No data socket!")
            return
        if self.data_socket.closed:
            print(f"[{self.session_id[:8]}] Data socket closed!")
            return
        try:
            msg_str = json.dumps(message)
            await self.data_socket.send(msg_str)
            print(f"[{self.session_id[:8]}] ✓ Sent: {message['type']}")
        except Exception as e:
            print(f"[{self.session_id[:8]}] Send error: {e}")
    
    def set_loop(self, loop):
        """Set the event loop for async operations"""
        self.loop = loop
        self.message_queue = asyncio.Queue()  # Create queue with proper loop
        print(f"[{self.session_id[:8]}] Message queue created")
    
    def set_control_socket(self, socket):
        """Set control WebSocket"""
        self.control_socket = socket
        print(f"[{self.session_id[:8]}] Control socket connected")
    
    def set_data_socket(self, socket):
        """Set data WebSocket"""
        self.data_socket = socket
        print(f"[{self.session_id[:8]}] Data socket connected")
    
    def feed_audio(self, audio_bytes):
        """Feed audio data to recorder"""
        if self.recorder and self.recorder_ready.is_set():
            self.recorder.feed_audio(audio_bytes)
            self.last_activity = time.time()
    
    def is_inactive(self, timeout):
        """Check if session has been inactive"""
        return (time.time() - self.last_activity) > timeout
    
    def cleanup(self):
        """Clean up session resources"""
        print(f"[{self.session_id[:8]}] Cleaning up session")
        
        self.stop_recorder = True
        
        if self.recorder:
            try:
                self.recorder.abort()
                self.recorder.stop()
                self.recorder.shutdown()
            except:
                pass
            self.recorder = None
        
        if self.recorder_thread and self.recorder_thread.is_alive():
            self.recorder_thread.join(timeout=5)
        
        print(f"[{self.session_id[:8]}] Session cleaned up")


class MLXSTTServer:
    """WebSocket STT Server with MLX support"""
    
    def __init__(self, control_port=8765, data_port=8766, 
                 model='medium', backend='mlx-whisper',
                 max_sessions=999, session_timeout=300):
        self.control_port = control_port
        self.data_port = data_port
        self.model = model
        self.backend = backend
        self.max_sessions = max_sessions
        self.session_timeout = session_timeout
        
        self.sessions = {}
        self.loop = None
    
    async def control_handler(self, websocket):
        """Handle control WebSocket connections"""
        session_id = str(uuid.uuid4())
        
        # Check capacity
        if len(self.sessions) >= self.max_sessions:
            await websocket.send(json.dumps({
                'type': 'error',
                'message': f'Server at capacity ({self.max_sessions} sessions)'
            }))
            await websocket.close()
            print(f"Connection rejected - at capacity ({len(self.sessions)}/{self.max_sessions})")
            return
        
        # Create session
        session = ClientSession(session_id, self.model, self.backend)
        session.set_loop(self.loop)
        session.set_control_socket(websocket)
        self.sessions[session_id] = session
        
        # Send session ID
        await websocket.send(json.dumps({
            'type': 'session_init',
            'session_id': session_id
        }))
        
        print(f"[{session_id[:8]}] Control connected ({len(self.sessions)}/{self.max_sessions} sessions)")
        
        try:
            async for message in websocket:
                # Handle control commands if needed
                pass
        except websockets.exceptions.ConnectionClosed:
            print(f"[{session_id[:8]}] Control disconnected")
        finally:
            # Don't cleanup yet - data socket might still be active
            pass
    
    async def data_handler(self, websocket):
        """Handle data WebSocket connections"""
        session_id = None
        
        try:
            # First message must contain session_id
            first_msg = await websocket.recv()
            data = json.loads(first_msg)
            session_id = data.get('session_id')
            
            if not session_id or session_id not in self.sessions:
                await websocket.send(json.dumps({
                    'type': 'error',
                    'message': 'Invalid or missing session_id'
                }))
                return
            
            session = self.sessions[session_id]
            session.set_data_socket(websocket)
            
            # Wait for recorder to be ready
            if not session.recorder_ready.wait(timeout=30):
                await websocket.send(json.dumps({
                    'type': 'error',
                    'message': 'Recorder initialization timeout'
                }))
                return
            
            print(f"[{session_id[:8]}] Data connected, ready to receive audio")
            
            # Start the recorder
            session.recorder.start()
            print(f"[{session_id[:8]}] Recorder started")
            
            # Start message sender task
            async def send_queued_messages():
                while True:
                    try:
                        msg = await session.message_queue.get()
                        await websocket.send(json.dumps(msg))
                        print(f"[{session_id[:8]}] ✓ Sent: {msg['type']}")
                    except asyncio.CancelledError:
                        break
                    except Exception as e:
                        print(f"[{session_id[:8]}] Sender error: {e}")
            
            sender_task = asyncio.create_task(send_queued_messages())
            
            # Process audio messages
            async for message in websocket:
                if isinstance(message, bytes):
                    # Parse metadata + audio
                    try:
                        metadata_len = int.from_bytes(message[:4], byteorder='little')
                        metadata_json = message[4:4+metadata_len].decode('utf-8')
                        metadata = json.loads(metadata_json)
                        
                        sample_rate = metadata.get('sampleRate', 16000)
                        audio_chunk = message[4+metadata_len:]
                        
                        # Resample if needed
                        if sample_rate != 16000:
                            audio_np = np.frombuffer(audio_chunk, dtype=np.int16)
                            num_samples = int(len(audio_np) * 16000 / sample_rate)
                            resampled = resample(audio_np, num_samples)
                            audio_chunk = resampled.astype(np.int16).tobytes()
                        
                        session.feed_audio(audio_chunk)
                        
                    except Exception as e:
                        print(f"[{session_id[:8]}] Audio processing error: {e}")
                        
        except websockets.exceptions.ConnectionClosed:
            print(f"[{session_id[:8]}] Data disconnected")
        finally:
            # Cancel sender task
            if 'sender_task' in locals():
                sender_task.cancel()
            
            # Cleanup session when data connection closes
            if session_id and session_id in self.sessions:
                self.sessions[session_id].cleanup()
                del self.sessions[session_id]
                print(f"Session cleaned up ({len(self.sessions)}/{self.max_sessions} active)")
    
    async def cleanup_inactive_sessions(self):
        """Periodically cleanup inactive sessions"""
        while True:
            await asyncio.sleep(30)  # Check every 30s
            
            inactive = []
            for sid, session in self.sessions.items():
                if session.is_inactive(self.session_timeout):
                    inactive.append(sid)
            
            for sid in inactive:
                print(f"[{sid[:8]}] Timeout - cleaning up")
                self.sessions[sid].cleanup()
                del self.sessions[sid]
    
    async def start(self):
        """Start the server"""
        self.loop = asyncio.get_event_loop()
        
        print(f"="*70)
        print(f"MLX STT WebSocket Server")
        print(f"="*70)
        print(f"Model: {self.model}")
        print(f"Backend: {self.backend}")
        print(f"Control port: {self.control_port}")
        print(f"Data port: {self.data_port}")
        print(f"Max sessions: {self.max_sessions}")
        print(f"Session timeout: {self.session_timeout}s")
        print(f"="*70)
        
        # Start servers
        control_server = await websockets.serve(
            self.control_handler, '0.0.0.0', self.control_port
        )
        data_server = await websockets.serve(
            self.data_handler, '0.0.0.0', self.data_port
        )
        
        print(f"✅ Control server: ws://0.0.0.0:{self.control_port}")
        print(f"✅ Data server: ws://0.0.0.0:{self.data_port}")
        print(f"✅ Server ready - Press Ctrl+C to stop")
        print()
        
        # Start cleanup task
        cleanup_task = asyncio.create_task(self.cleanup_inactive_sessions())
        
        try:
            await asyncio.gather(
                control_server.wait_closed(),
                data_server.wait_closed(),
                cleanup_task
            )
        except KeyboardInterrupt:
            print("\nShutting down server...")
            
            # Cleanup all sessions
            for session in list(self.sessions.values()):
                session.cleanup()
            
            cleanup_task.cancel()
            print("Server stopped")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='MLX STT WebSocket Server')
    parser.add_argument('--control-port', type=int, default=8765, help='Control WebSocket port')
    parser.add_argument('--data-port', type=int, default=8766, help='Data WebSocket port')
    parser.add_argument('--model', default='medium', help='Whisper model size')
    parser.add_argument('--backend', default='mlx-whisper', help='Backend (mlx-whisper or faster-whisper)')
    parser.add_argument('--max-sessions', type=int, default=3, help='Max concurrent sessions')
    parser.add_argument('--timeout', type=int, default=300, help='Session timeout (seconds)')
    
    args = parser.parse_args()
    
    server = MLXSTTServer(
        control_port=args.control_port,
        data_port=args.data_port,
        model=args.model,
        backend=args.backend,
        max_sessions=args.max_sessions,
        session_timeout=args.timeout
    )
    
    asyncio.run(server.start())
