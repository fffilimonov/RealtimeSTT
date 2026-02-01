#!/usr/bin/env python3
"""
WebSocket STT Server with Shared Whisper Worker Pool
Each session has AudioToTextRecorder, but they share Whisper workers
"""
import asyncio
import websockets
import json
import sys
import time
import uuid
import numpy as np
from scipy.signal import resample
import multiprocessing as mp

sys.path.insert(0, '/Users/vf/asr/RealtimeSTT')
from RealtimeSTT import AudioToTextRecorder
from whisper_worker_pool import WhisperWorkerPool


class SessionRecorder:
    """Manages AudioToTextRecorder for a session"""
    
    def __init__(self, session_id, language='en'):
        self.session_id = session_id
        self.language = language
        self.recorder = None
        self.message_queue = None
        self.active = False
        
        print(f"[{session_id[:8]}] Session recorder created (lang={language})")
    
    def start(self, whisper_pool):
        """Initialize and start recorder with shared pool"""
        # Pass worker pool queue, results dict, and completion queue to AudioToTextRecorder
        pool_queues = (whisper_pool.request_queue, whisper_pool.results, whisper_pool.completion_queue)
        
        self.recorder = AudioToTextRecorder(
            use_microphone=False,
            spinner=False,
            model='medium',  # Model name (not loaded here, workers have it)
            backend='mlx-whisper',
            language=self.language,
            # Optimized settings: reduce boundary losses with acceptable latency
            silero_use_onnx=True,             # Use CPU-based ONNX (more efficient than MPS for VAD)
            silero_sensitivity=0.15,          # Less aggressive than 0.05, more than default 0.4
            post_speech_silence_duration=0.7, # Wait longer to finalize (reduce boundary loss)
            min_length_of_recording=0.5,      # Longer minimum to avoid tiny fragments
            min_gap_between_recordings=0,
            level=30,
            whisper_pool_queues=pool_queues,  # Use shared worker pool!
        )
        self.recorder.start()
        self.active = True
        print(f"[{self.session_id[:8]}] Recorder started (using shared pool)")
    
    def feed_audio(self, audio_bytes):
        """Feed audio to recorder"""
        if self.recorder and self.active:
            self.recorder.feed_audio(audio_bytes)
    
    def get_text(self, callback):
        """Get transcribed text (blocking)"""
        if self.recorder:
            self.recorder.text(callback)
    
    def stop(self):
        """Stop recorder"""
        self.active = False
        if self.recorder:
            try:
                self.recorder.abort()
                self.recorder.stop()
                self.recorder.shutdown()
            except:
                pass
            self.recorder = None
        print(f"[{self.session_id[:8]}] Recorder stopped")


class SharedPoolServer:
    """WebSocket server with shared Whisper worker pool"""
    
    def __init__(self, control_port=8765, data_port=8766,
                 num_workers=3, model='medium', backend='mlx-whisper', save_audio=False):
        self.control_port = control_port
        self.data_port = data_port
        self.num_workers = num_workers
        self.model = model
        self.backend = backend
        self.save_audio = save_audio
        
        self.sessions = {}
        self.loop = None
        self.whisper_pool = None
    
    async def initialize(self):
        """Initialize Whisper worker pool"""
        print(f"{'='*70}")
        print(f"Shared Whisper Pool STT Server")
        print(f"{'='*70}")
        print(f"Control port: {self.control_port}")
        print(f"Data port: {self.data_port}")
        print(f"Whisper workers: {self.num_workers}")
        print(f"Model: {self.model}")
        print(f"{'='*70}\n")
        
        # Initialize Whisper worker pool
        def init_pool():
            self.whisper_pool = WhisperWorkerPool(
                num_workers=self.num_workers,
                model=self.model,
                backend=self.backend,
                save_audio=self.save_audio
            )
            self.whisper_pool.start()
        
        await self.loop.run_in_executor(None, init_pool)
    
    async def monitor_stats(self):
        """Periodically log pool statistics"""
        while True:
            await asyncio.sleep(5)
            if self.whisper_pool:
                stats = self.whisper_pool.stats()
                print(f"[STATS] Active sessions: {len(self.sessions)} | "
                      f"Queue size: {stats['queue_size']} | "
                      f"Workers: {stats['alive_workers']}/{stats['total_workers']}")
    
    async def control_handler(self, websocket):
        """Handle control connections"""
        session_id = str(uuid.uuid4())
        
        # Get language
        try:
            init_msg = await asyncio.wait_for(websocket.recv(), timeout=2.0)
            init_data = json.loads(init_msg)
            language = init_data.get('language', 'en')
        except:
            language = 'en'
        
        # Create session recorder
        recorder = SessionRecorder(session_id, language)
        recorder.message_queue = asyncio.Queue()
        self.sessions[session_id] = recorder
        
        # Send session ID
        await websocket.send(json.dumps({
            'type': 'session_init',
            'session_id': session_id,
            'language': language
        }))
        
        print(f"[{session_id[:8]}] Control connected ({len(self.sessions)} sessions)")
        
        try:
            async for message in websocket:
                pass
        except websockets.exceptions.ConnectionClosed:
            pass
    
    async def data_handler(self, websocket):
        """Handle data connections"""
        session_id = None
        sender_task = None
        transcription_task = None
        
        try:
            # Get session ID
            first_msg = await websocket.recv()
            data = json.loads(first_msg)
            session_id = data.get('session_id')
            
            if not session_id or session_id not in self.sessions:
                await websocket.send(json.dumps({
                    'type': 'error',
                    'message': 'Invalid session_id'
                }))
                return
            
            recorder = self.sessions[session_id]
            print(f"[{session_id[:8]}] Data connected")
            
            # Start recorder
            await self.loop.run_in_executor(None, recorder.start, self.whisper_pool)
            
            # Start message sender
            async def send_messages():
                while True:
                    try:
                        msg = await recorder.message_queue.get()
                        await websocket.send(json.dumps(msg))
                    except asyncio.CancelledError:
                        break
                    except:
                        break
            
            sender_task = asyncio.create_task(send_messages())
            
            # Start transcription collector
            async def collect_transcriptions():
                def on_text(text):
                    text = text.strip()
                    if text and recorder.message_queue:
                        try:
                            recorder.message_queue.put_nowait({
                                'type': 'fullSentence',
                                'text': text
                            })
                        except:
                            pass
                
                while recorder.active:
                    try:
                        await self.loop.run_in_executor(None, recorder.get_text, on_text)
                    except:
                        break
            
            transcription_task = asyncio.create_task(collect_transcriptions())
            
            # Process audio
            async for message in websocket:
                if isinstance(message, bytes):
                    try:
                        metadata_len = int.from_bytes(message[:4], byteorder='little')
                        metadata_json = message[4:4+metadata_len].decode('utf-8')
                        metadata = json.loads(metadata_json)
                        
                        sample_rate = metadata.get('sampleRate', 16000)
                        audio_chunk = message[4+metadata_len:]
                        
                        if sample_rate != 16000:
                            audio_np = np.frombuffer(audio_chunk, dtype=np.int16)
                            num_samples = int(len(audio_np) * 16000 / sample_rate)
                            resampled = resample(audio_np, num_samples)
                            audio_chunk = resampled.astype(np.int16).tobytes()
                        
                        recorder.feed_audio(audio_chunk)
                    except Exception as e:
                        print(f"[{session_id[:8]}] Audio error: {e}")
        
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            if sender_task:
                sender_task.cancel()
            if transcription_task:
                transcription_task.cancel()
            
            if session_id and session_id in self.sessions:
                await self.loop.run_in_executor(None, self.sessions[session_id].stop)
                del self.sessions[session_id]
                print(f"[{session_id[:8]}] Session cleaned up ({len(self.sessions)} active)")
    
    async def start(self):
        """Start server"""
        self.loop = asyncio.get_event_loop()
        
        await self.initialize()
        
        control_server = await websockets.serve(
            self.control_handler, '0.0.0.0', self.control_port
        )
        data_server = await websockets.serve(
            self.data_handler, '0.0.0.0', self.data_port
        )
        
        print(f"✅ Control server: ws://0.0.0.0:{self.control_port}")
        print(f"✅ Data server: ws://0.0.0.0:{self.data_port}")
        print(f"✅ Server ready\n")
        
        # Start stats monitoring
        stats_task = asyncio.create_task(self.monitor_stats())
        
        try:
            await asyncio.gather(
                control_server.wait_closed(),
                data_server.wait_closed()
            )
        except KeyboardInterrupt:
            print("\nShutting down...")
            stats_task.cancel()
            if self.whisper_pool:
                await self.loop.run_in_executor(None, self.whisper_pool.shutdown)


if __name__ == '__main__':
    import argparse
    
    mp.set_start_method('spawn', force=True)
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--control-port', type=int, default=8765)
    parser.add_argument('--data-port', type=int, default=8766)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--model', default='medium')
    parser.add_argument('--backend', default='mlx-whisper')
    parser.add_argument('--save-audio', action='store_true', help='Save audio chunks to /tmp')
    
    args = parser.parse_args()
    
    server = SharedPoolServer(
        control_port=args.control_port,
        data_port=args.data_port,
        num_workers=args.workers,
        model=args.model,
        backend=args.backend,
        save_audio=args.save_audio
    )
    
    asyncio.run(server.start())
