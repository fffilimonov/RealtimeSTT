#!/usr/bin/env python3
"""
Test client for MLX STT WebSocket Server
"""
import asyncio
import websockets
import json
import wave
import numpy as np
import time
import sys

async def test_mlx_server(audio_file, control_port=8765, data_port=8766, language='en'):
    """Test the MLX STT server"""
    
    # Load audio
    print(f"Loading audio: {audio_file}")
    with wave.open(audio_file, 'rb') as wf:
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        audio_data = np.frombuffer(frames, dtype=np.int16)
    
    duration = len(audio_data) / sample_rate
    print(f"Audio: {duration:.1f}s @ {sample_rate}Hz\n")
    
    control_url = f"ws://localhost:{control_port}"
    data_url = f"ws://localhost:{data_port}"
    
    print(f"Connecting to control: {control_url}")
    
    # Connect to control socket
    async with websockets.connect(control_url) as control_ws:
        # Send language preference
        await control_ws.send(json.dumps({'language': language}))
        
        # Receive session ID
        init_msg = await control_ws.recv()
        init_data = json.loads(init_msg)
        
        if init_data.get('type') == 'error':
            print(f"❌ Server error: {init_data['message']}")
            return
        
        session_id = init_data.get('session_id')
        print(f"✅ Session ID: {session_id}\n")
        
        print(f"Connecting to data: {data_url}")
        
        # Connect to data socket
        async with websockets.connect(data_url) as data_ws:
            # Send session ID
            await data_ws.send(json.dumps({'session_id': session_id}))
            
            print(f"✅ Data connected\n")
            
            transcriptions = []
            start_time = time.time()
            
            # Receiver task
            async def receive_messages():
                try:
                    async for message in data_ws:
                        try:
                            data = json.loads(message)
                            elapsed = time.time() - start_time
                            
                            if data['type'] == 'realtime':
                                print(f"\r[{elapsed:6.1f}s] {data['text']}", end='', flush=True)
                            elif data['type'] == 'fullSentence':
                                transcriptions.append((elapsed, data['text']))
                                print(f"\n[{elapsed:6.1f}s] ✓ {data['text']}")
                            elif data['type'] == 'error':
                                print(f"\n❌ Error: {data['message']}")
                        except json.JSONDecodeError as e:
                            print(f"\nJSON decode error: {e}")
                except websockets.exceptions.ConnectionClosed as e:
                    print(f"\nConnection closed: {e}")
                except Exception as e:
                    print(f"\nReceiver error: {e}")
            
            receiver = asyncio.create_task(receive_messages())
            
            # Give receiver time to start
            await asyncio.sleep(0.5)
            
            # Stream audio at real-time speed
            print("Streaming audio at 1.0x speed...")
            print("="*70 + "\n")
            
            chunk_duration = 0.1  # 100ms chunks
            samples_per_chunk = int(sample_rate * chunk_duration)
            
            for i in range(0, len(audio_data), samples_per_chunk):
                chunk = audio_data[i:i + samples_per_chunk]
                if len(chunk) > 0:
                    # Prepare message: metadata_length + metadata + audio
                    metadata = json.dumps({'sampleRate': sample_rate})
                    metadata_bytes = metadata.encode('utf-8')
                    metadata_len = len(metadata_bytes).to_bytes(4, byteorder='little')
                    
                    message = metadata_len + metadata_bytes + chunk.tobytes()
                    await data_ws.send(message)
                    
                    await asyncio.sleep(chunk_duration)
            
            stream_time = time.time() - start_time
            
            print(f"\n\n{'='*70}")
            print(f"Audio streaming complete ({stream_time:.1f}s)")
            print("Waiting 10s for final transcriptions...")
            
            await asyncio.sleep(10)
            
            # Don't cancel - wait for receiver to finish naturally or timeout
            try:
                await asyncio.wait_for(receiver, timeout=5)
            except asyncio.TimeoutError:
                receiver.cancel()
            
            total_time = time.time() - start_time
            
            # Results
            print(f"\n{'='*70}")
            print("RESULTS")
            print(f"{'='*70}")
            print(f"Audio duration:     {duration:.1f}s")
            print(f"Stream time:        {stream_time:.1f}s")
            print(f"Total time:         {total_time:.1f}s")
            print(f"Transcriptions:     {len(transcriptions)}\n")
            
            for i, (t, text) in enumerate(transcriptions, 1):
                print(f"  {i}. [{t:5.1f}s] {text}")
            
            print(f"{'='*70}")
            
            if abs(stream_time - duration) < 2:
                print("✅ Streaming speed correct (1.0x)")
            else:
                print(f"⚠️  Streaming speed: expected ~{duration:.1f}s, got {stream_time:.1f}s")
            
            return {
                'duration': duration,
                'total_time': total_time,
                'transcriptions': len(transcriptions),
                'texts': [t[1] for t in transcriptions]
            }

if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "test_audio/five_sentences.wav"
    control_port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    data_port = int(sys.argv[3]) if len(sys.argv) > 3 else 8766
    language = sys.argv[4] if len(sys.argv) > 4 else 'en'
    
    try:
        result = asyncio.run(test_mlx_server(audio_file, control_port, data_port, language))
        print(f"\n✅ Test complete!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
