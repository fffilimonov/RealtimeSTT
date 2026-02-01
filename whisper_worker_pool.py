#!/usr/bin/env python3
"""
Worker Pool for Whisper Model Only
Workers process transcription requests from multiple sessions
"""
import multiprocessing as mp
import queue
import sys
import time

sys.path.insert(0, '/Users/vf/asr/RealtimeSTT')


class WhisperWorker:
    """Worker that only runs Whisper model transcriptions"""
    
    def __init__(self, worker_id, request_queue, results_dict, completion_queue, ready_event,
                 model='medium', backend='mlx-whisper', model_path=None, save_audio=False):
        self.worker_id = worker_id
        self.request_queue = request_queue
        self.results_dict = results_dict
        self.completion_queue = completion_queue
        self.ready_event = ready_event
        self.model = model
        self.backend = backend
        self.model_path = model_path
        self.save_audio = save_audio
        self.audio_counter = 0
    
    def run(self):
        """Worker main loop"""
        print(f"[Whisper Worker {self.worker_id}] Loading model...")
        
        # Import and initialize whisper based on backend
        if self.backend == 'mlx-whisper':
            import mlx_whisper
            import os
            
            # Check for local model first
            if self.model_path:
                model_id = self.model_path
            else:
                # Check if model exists in local models/ directory
                script_dir = os.path.dirname(os.path.abspath(__file__))
                local_model_path = os.path.join(script_dir, 'models', f'whisper-{self.model}')
                
                if os.path.exists(local_model_path):
                    model_id = local_model_path
                    print(f"[Whisper Worker {self.worker_id}] Using local model: {local_model_path}")
                else:
                    # Fallback to HuggingFace
                    model_map = {
                        'tiny': 'mlx-community/whisper-tiny',
                        'base': 'mlx-community/whisper-base', 
                        'small': 'mlx-community/whisper-small',
                        'medium': 'mlx-community/whisper-medium',
                        'large': 'mlx-community/whisper-large-v3',
                        'large-v3': 'mlx-community/whisper-large-v3',
                        'large-v3-turbo': 'mlx-community/whisper-large-v3-turbo'
                    }
                    model_id = model_map.get(self.model, self.model)
            
            # Load model
            self.model_instance = None  # MLX loads on first use
            self.model_path_or_id = model_id
            
            # Force load model into memory with dummy transcription
            import mlx_whisper
            import numpy as np
            print(f"[Whisper Worker {self.worker_id}] Pre-loading MLX model into RAM...")
            dummy_audio = np.zeros(16000, dtype=np.float32)  # 1 second of silence
            _ = mlx_whisper.transcribe(dummy_audio, path_or_hf_repo=model_id)
            
            print(f"[Whisper Worker {self.worker_id}] MLX model loaded: {model_id}")
        
        else:  # faster-whisper
            from faster_whisper import WhisperModel
            
            self.model_instance = WhisperModel(
                self.model,
                device='cpu',
                compute_type='int8'
            )
            print(f"[Whisper Worker {self.worker_id}] Faster-Whisper model loaded")
        
        self.ready_event.set()
        
        # Process transcription requests
        while True:
            try:
                # Track queue wait time
                queue_get_start = time.time()
                request = self.request_queue.get(timeout=1)
                queue_wait_time = time.time() - queue_get_start
                
                if request is None:  # Shutdown signal
                    print(f"[Whisper Worker {self.worker_id}] Shutting down")
                    break
                
                request_id = request['request_id']
                audio_data = request['audio']
                language = request.get('language', '')
                submit_time = request.get('submit_time', time.time())
                
                # Calculate time request was in queue
                queue_wait_total = time.time() - submit_time
                print(f"[W{self.worker_id}] Processing {request_id[:12]}... | Queue wait: {queue_wait_total:.3f}s")
                
                # Save audio for debugging if enabled
                if self.save_audio:
                    self.audio_counter += 1
                    audio_filename = f"/tmp/whisper_audio_worker{self.worker_id}_{self.audio_counter:04d}.wav"
                    try:
                        import wave
                        import numpy as np
                        
                        # Convert to int16 if it's float32
                        if isinstance(audio_data, np.ndarray):
                            if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
                                # Float audio: scale from [-1, 1] to int16 range
                                audio_int16 = (audio_data * 32767).astype(np.int16)
                            else:
                                audio_int16 = audio_data.astype(np.int16)
                        else:
                            # Assume bytes, convert to numpy first
                            audio_int16 = np.frombuffer(audio_data, dtype=np.int16)
                        
                        with wave.open(audio_filename, 'wb') as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)  # 16-bit
                            wf.setframerate(16000)
                            wf.writeframes(audio_int16.tobytes())
                        print(f"[Whisper Worker {self.worker_id}] Saved audio: {audio_filename} ({len(audio_int16)/16000:.2f}s)")
                    except Exception as e:
                        print(f"[Whisper Worker {self.worker_id}] Failed to save audio: {e}")
                
                try:
                    # Transcribe with timing
                    transcribe_start = time.time()
                    if self.backend == 'mlx-whisper':
                        import mlx_whisper
                        result = mlx_whisper.transcribe(
                            audio_data,
                            path_or_hf_repo=self.model_path_or_id,
                            language=language if language else None
                        )
                        text = result['text']
                    else:
                        segments, _ = self.model_instance.transcribe(
                            audio_data,
                            language=language if language else None
                        )
                        text = ' '.join([seg.text for seg in segments])
                    
                    transcribe_time = time.time() - transcribe_start
                    
                    # Store result in shared dict
                    self.results_dict[request_id] = {
                        'text': text.strip(),
                        'worker_id': self.worker_id,
                        'timestamp': time.time(),
                        'queue_wait': queue_wait_total,
                        'transcribe_time': transcribe_time
                    }
                    
                    # Signal completion via queue
                    self.completion_queue.put(request_id)
                    
                    total_time = time.time() - submit_time
                    print(f"[W{self.worker_id}] ✓ {request_id[:12]}... | Transcribe: {transcribe_time:.3f}s | Total: {total_time:.3f}s")
                    
                except Exception as e:
                    print(f"[Whisper Worker {self.worker_id}] Transcription error: {e}")
                    self.results_dict[request_id] = {
                        'text': '',
                        'error': str(e),
                        'worker_id': self.worker_id,
                        'timestamp': time.time()
                    }
                    
                    # Signal completion via queue even on error
                    self.completion_queue.put(request_id)
            
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Whisper Worker {self.worker_id}] Error: {e}")
        
        print(f"[Whisper Worker {self.worker_id}] Stopped")


class WhisperWorkerPool:
    """Pool of Whisper workers for transcription"""
    
    def __init__(self, num_workers=3, model='medium', backend='mlx-whisper', 
                 model_path=None, save_audio=False):
        self.num_workers = num_workers
        self.model = model
        self.backend = backend
        self.model_path = model_path
        self.save_audio = save_audio
        
        self.request_queue = mp.Queue()
        # Use Manager.dict() for results and completion queue for notifications
        self.manager = mp.Manager()
        self.results = self.manager.dict()
        self.completion_queue = mp.Queue()  # Workers notify completion here
        
        self.workers = []
        self.worker_processes = []
        
        print(f"{'='*70}")
        print(f"Initializing Whisper Worker Pool")
        print(f"{'='*70}")
        print(f"Workers: {num_workers}")
        print(f"Model: {model}")
        print(f"Backend: {backend}")
        print(f"{'='*70}\n")
    
    def start(self):
        """Start all workers"""
        ready_events = []
        
        for i in range(self.num_workers):
            ready_event = mp.Event()
            ready_events.append(ready_event)
            
            worker = WhisperWorker(
                worker_id=i,
                request_queue=self.request_queue,
                results_dict=self.results,
                completion_queue=self.completion_queue,
                ready_event=ready_event,
                model=self.model,
                backend=self.backend,
                model_path=self.model_path,
                save_audio=self.save_audio
            )
            
            process = mp.Process(target=worker.run)
            process.start()
            
            self.workers.append(worker)
            self.worker_processes.append(process)
        
        # Wait for all workers to be ready
        print("Waiting for workers to load models...")
        for i, event in enumerate(ready_events):
            event.wait()
            print(f"✓ Whisper Worker {i} ready")
        
        print(f"\n✅ All {self.num_workers} Whisper workers ready!\n")
    
    def submit_transcription(self, request_id, audio_data, language=''):
        """Submit transcription request"""
        self.request_queue.put({
            'request_id': request_id,
            'audio': audio_data,
            'language': language,
            'submit_time': time.time()
        })
    
    def get_result(self, request_id, timeout=30):
        """Get transcription result by request_id waiting for completion notification"""
        start_time = time.time()
        
        # Wait for completion notification
        while time.time() - start_time < timeout:
            try:
                completed_id = self.completion_queue.get(timeout=0.5)
                if completed_id == request_id:
                    # Our request is done
                    if request_id in self.results:
                        result = dict(self.results[request_id])
                        del self.results[request_id]  # Clean up
                        return result
                else:
                    # Put it back for another waiter
                    self.completion_queue.put(completed_id)
                    time.sleep(0.01)
            except queue.Empty:
                # Check if result appeared anyway
                if request_id in self.results:
                    result = dict(self.results[request_id])
                    del self.results[request_id]
                    return result
        
        return None
    
    def shutdown(self):
        """Shutdown all workers"""
        print("\nShutting down Whisper worker pool...")
        
        for _ in range(self.num_workers):
            self.request_queue.put(None)
        
        for i, process in enumerate(self.worker_processes):
            process.join(timeout=5)
            if process.is_alive():
                print(f"Force terminating worker {i}")
                process.terminate()
        
        print("Whisper worker pool stopped")
    
    def stats(self):
        """Get pool statistics"""
        alive = sum(1 for p in self.worker_processes if p.is_alive())
        qsize = 0
        try:
            qsize = self.request_queue.qsize()
        except:
            pass
        return {
            'total_workers': self.num_workers,
            'alive_workers': alive,
            'queue_size': qsize
        }


if __name__ == '__main__':
    import time
    
    mp.set_start_method('spawn', force=True)
    
    pool = WhisperWorkerPool(num_workers=3, model='medium', backend='mlx-whisper')
    pool.start()
    
    print("Worker pool ready")
    time.sleep(2)
    
    pool.shutdown()
