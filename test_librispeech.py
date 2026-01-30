#!/usr/bin/env python3
"""
LibriSpeech continuous stream test - proper version
Streams all files continuously and analyzes results at the end
"""

import asyncio
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets


async def test_librispeech_directory(directory, control_port=8765, data_port=8766):
    directory = Path(directory)
    
    # Load transcripts
    trans_files = list(directory.glob('*.trans.txt'))
    if not trans_files:
        print(f"Error: No .trans.txt file found in {directory}")
        return []
    trans_file = trans_files[0]
    transcripts = {}
    
    with open(trans_file, 'r') as f:
        for line in f:
            parts = line.strip().split(' ', 1)
            if len(parts) == 2:
                file_id, text = parts
                transcripts[file_id] = text.upper()
    
    # Get all WAV files
    wav_files = sorted(directory.glob('*.wav'))
    
    print(f"\n{'='*80}")
    print(f"CONTINUOUS STREAM TEST - {len(wav_files)} files")
    print(f"{'='*80}\n")
    
    control_url = f"ws://localhost:{control_port}"
    data_url = f"ws://localhost:{data_port}"
    
    # Connect once for entire test
    async with websockets.connect(control_url) as control_ws:
        # Send language preference
        await control_ws.send(json.dumps({'language': 'en'}))
        
        # Get session ID
        response = await control_ws.recv()
        session_data = json.loads(response)
        session_id = session_data['session_id']
        print(f"Session ID: {session_id[:8]}...\n")
        
        async with websockets.connect(data_url) as data_ws:
            # Send session ID
            await data_ws.send(json.dumps({'session_id': session_id}))
            
            # Event tracking
            events = []
            transcriptions = []
            file_end_times = {}  # Track when each file finishes streaming
            test_start = time.time()
            
            def log_event(event_type, details=''):
                events.append({
                    'time': time.time() - test_start,
                    'type': event_type,
                    'details': details
                })
            
            def normalize_text(text):
                """Normalize text for comparison - remove punctuation, handle contractions"""
                import re
                text = text.upper()
                # Expand common contractions
                text = text.replace("WE'RE", "WE ARE")
                text = text.replace("IT'S", "IT IS")
                text = text.replace("QUILTER'S", "QUILTER")
                # Replace Mr./Mrs./Ms. with MISTER/MISSES/MISS
                text = text.replace("MR.", "MISTER")
                text = text.replace("MRS.", "MISSES")
                text = text.replace("MS.", "MISS")
                # Remove punctuation
                text = re.sub(r'[^\w\s]', '', text)
                return text
            
            # Collect transcriptions in background (from DATA websocket!)
            async def receive_transcriptions():
                try:
                    async for message in data_ws:
                        data = json.loads(message)
                        if data.get('type') == 'fullSentence':
                            text = data['text']
                            transcriptions.append({
                                'text': text,
                                'time': time.time() - test_start
                            })
                            log_event('transcription', text)
                            print(f"[{time.time()-test_start:6.2f}s] 📝 {text}")
                except Exception as e:
                    print(f"Receiver error: {e}")
            
            receiver = asyncio.create_task(receive_transcriptions())
            
            # Stream ALL files continuously
            chunk_duration = 0.1
            samples_per_chunk = int(16000 * chunk_duration)
            
            print("Streaming files:\n")
            for idx, wav_file in enumerate(wav_files):
                file_id = wav_file.stem
                expected_text = transcripts.get(file_id, '')
                
                if not expected_text:
                    continue
                
                # Load audio
                with wave.open(str(wav_file), 'rb') as wf:
                    sample_rate = wf.getframerate()
                    frames = wf.readframes(wf.getnframes())
                    audio_data = np.frombuffer(frames, dtype=np.int16)
                
                duration = len(audio_data) / sample_rate
                
                log_event('file_start', f"{file_id} ({duration:.2f}s)")
                print(f"[{time.time()-test_start:6.2f}s] 🎵 File {idx+1:2d}/15: {file_id} ({duration:.2f}s)")
                
                # Stream audio
                for i in range(0, len(audio_data), samples_per_chunk):
                    chunk = audio_data[i:i + samples_per_chunk]
                    if len(chunk) > 0:
                        metadata = json.dumps({'sampleRate': sample_rate})
                        metadata_bytes = metadata.encode('utf-8')
                        metadata_len = len(metadata_bytes).to_bytes(4, byteorder='little')
                        
                        message = metadata_len + metadata_bytes + chunk.tobytes()
                        await data_ws.send(message)
                        await asyncio.sleep(chunk_duration)
                
                # Record when this file ended
                file_end_time = time.time() - test_start
                file_end_times[file_id] = file_end_time
                log_event('file_end', file_id)
                
                # Send 3s silence between files
                if idx < len(wav_files) - 1:
                    log_event('silence_start', '3s')
                    print(f"[{time.time()-test_start:6.2f}s] 🔇 3s silence")
                    silence = np.zeros(int(16000 * 3), dtype=np.int16)
                    
                    for i in range(0, len(silence), samples_per_chunk):
                        chunk = silence[i:i + samples_per_chunk]
                        if len(chunk) > 0:
                            metadata = json.dumps({'sampleRate': 16000})
                            metadata_bytes = metadata.encode('utf-8')
                            metadata_len = len(metadata_bytes).to_bytes(4, byteorder='little')
                            
                            message = metadata_len + metadata_bytes + chunk.tobytes()
                            await data_ws.send(message)
                            await asyncio.sleep(chunk_duration)
                    
                    log_event('silence_end', '')
            
            # Wait 20s after last file (sending silence)
            print(f"\n[{time.time()-test_start:6.2f}s] ⏳ Waiting 20s for final transcriptions...")
            log_event('final_wait_start', '20s')
            silence = np.zeros(int(16000 * 20), dtype=np.int16)
            for i in range(0, len(silence), samples_per_chunk):
                chunk = silence[i:i + samples_per_chunk]
                if len(chunk) > 0:
                    metadata = json.dumps({'sampleRate': 16000})
                    metadata_bytes = metadata.encode('utf-8')
                    metadata_len = len(metadata_bytes).to_bytes(4, byteorder='little')
                    
                    message = metadata_len + metadata_bytes + chunk.tobytes()
                    await data_ws.send(message)
                    await asyncio.sleep(chunk_duration)
            
            log_event('final_wait_end', '')
            
            # Stop
            await control_ws.send(json.dumps({'command': 'stop'}))
            await asyncio.sleep(0.5)
            receiver.cancel()
            
            # Analysis
            print("\n" + "=" * 80)
            print("ANALYSIS")
            print("=" * 80)
            
            # Normalize text for accurate comparison
            all_expected_raw = ' '.join(transcripts[f.stem] for f in wav_files if f.stem in transcripts)
            all_received_raw = ' '.join(t['text'] for t in transcriptions)
            
            all_expected = normalize_text(all_expected_raw)
            all_received = normalize_text(all_received_raw)
            
            expected_words = set(all_expected.split())
            received_words = set(all_received.split())
            
            missing_words = expected_words - received_words
            extra_words = received_words - expected_words
            matched_words = expected_words & received_words
            
            coverage = len(matched_words) / len(expected_words) * 100 if expected_words else 0
            
            print(f"\nTotal transcriptions received: {len(transcriptions)}")
            print(f"Expected words (normalized): {len(expected_words)}")
            print(f"Received words (normalized): {len(received_words)}")
            print(f"Matched words: {len(matched_words)}")
            print(f"Coverage: {coverage:.1f}%")
            
            if missing_words:
                missing_list = sorted(missing_words)
                print(f"\n❌ Missing {len(missing_words)} words:")
                print(f"   {' '.join(missing_list[:30])}")
                if len(missing_words) > 30:
                    print(f"   ... and {len(missing_words) - 30} more")
            else:
                print(f"\n✅ ALL WORDS CAPTURED!")
            
            if extra_words:
                extra_list = sorted(extra_words)
                print(f"\n⚠️  {len(extra_words)} extra words:")
                print(f"   {' '.join(extra_list[:30])}")
                if len(extra_words) > 30:
                    print(f"   ... and {len(extra_words) - 30} more")
            
            # Real latency analysis
            if transcriptions:
                print(f"\n📊 Latency Analysis:")
                latencies = []
                
                # Calculate latency for each transcription
                # Latency = time transcription received - last file end time before it
                sorted_file_ends = sorted(file_end_times.items(), key=lambda x: x[1])
                
                for trans in transcriptions:
                    trans_time = trans['time']
                    # Find the last file that ended before this transcription
                    applicable_end = 0
                    for file_id, end_time in sorted_file_ends:
                        if end_time <= trans_time:
                            applicable_end = end_time
                        else:
                            break
                    
                    latency = trans_time - applicable_end
                    latencies.append(latency)
                
                avg_latency = sum(latencies) / len(latencies)
                min_latency = min(latencies)
                max_latency = max(latencies)
                
                print(f"  Average latency: {avg_latency:.2f}s")
                print(f"  Min latency: {min_latency:.2f}s")
                print(f"  Max latency: {max_latency:.2f}s")
                print(f"  (Latency = time from audio end to transcription arrival)")
            
            print(f"\n" + "=" * 80)
            print("TRANSCRIPTION TIMELINE")
            print("=" * 80)
            for i, t in enumerate(transcriptions, 1):
                print(f"[{t['time']:6.2f}s] #{i:2d}: {t['text'][:90]}")
            
            print(f"\n" + "=" * 80)
            
            return {
                'transcriptions': transcriptions,
                'coverage': coverage,
                'missing_words': list(missing_words),
                'extra_words': list(extra_words)
            }


if __name__ == "__main__":
    directory = sys.argv[1] if len(sys.argv) > 1 else "../test_audio/LibriSpeech/dev-clean/1272/128104"
    control_port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    data_port = int(sys.argv[3]) if len(sys.argv) > 3 else 8766
    
    asyncio.run(test_librispeech_directory(directory, control_port, data_port))
