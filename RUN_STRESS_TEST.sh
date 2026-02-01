#!/bin/bash
# Stress test: Launch multiple parallel clients to test max capacity

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Configuration
MAX_CLIENTS=${1:-10}  # Default: test up to 10 parallel clients
DELAY_BETWEEN_STARTS=5  # 5 seconds between each client start

echo "========================================="
echo " STRESS TEST - Max Parallel Clients"
echo "========================================="
echo ""
echo "Configuration:"
echo "  Max clients to test: $MAX_CLIENTS"
echo "  Delay between starts: ${DELAY_BETWEEN_STARTS}s"
echo "  Test files: 15 EN per client"
echo ""

# Cleanup
cleanup() {
    echo -e "\n${YELLOW}Cleaning up...${NC}"
    pkill -f "test_librispeech.py" 2>/dev/null || true
    pkill -f "test_russian.py" 2>/dev/null || true
    killall -9 Python 2>/dev/null || true
    sleep 2
}

trap cleanup EXIT INT
cleanup

# Start server
echo -e "${YELLOW}[1/3] Starting server...${NC}"

# Only cd if not already in the right directory
if [ "$(pwd)" != "/Users/vf/asr/RealtimeSTT" ]; then
    cd /Users/vf/asr/RealtimeSTT
fi

source ../venv/bin/activate

python mlx_shared_pool_server.py --workers 3 --model large-v3-turbo > /tmp/server_stress.log 2>&1 &
SERVER_PID=$!

# Wait for server
echo -e "${YELLOW}Waiting for server to be ready...${NC}"
MAX_WAIT=60
WAITED=0

while [ $WAITED -lt $MAX_WAIT ]; do
    if grep -q "Server ready" /tmp/server_stress.log 2>/dev/null; then
        echo -e "${GREEN}  ✓ Server is ready!${NC}"
        break
    fi
    
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo -e "${RED}  ✗ Server process died!${NC}"
        tail -20 /tmp/server_stress.log
        exit 1
    fi
    
    sleep 2
    WAITED=$((WAITED + 2))
    echo -n "."
done

if [ $WAITED -ge $MAX_WAIT ]; then
    echo -e "\n${RED}  ✗ Server failed to start within ${MAX_WAIT}s${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Server ready${NC}"
echo ""

# Start monitoring (no sudo - RAM and CPU only)
echo -e "${YELLOW}[2/3] Starting monitoring...${NC}"

> /tmp/stress_ram.log
> /tmp/stress_cpu.log

# Monitor RAM
while true; do
    timestamp=$(date +%s.%N)
    echo "=== $timestamp ===" >> /tmp/stress_ram.log
    top -l 1 -n 50 -o mem | grep Python >> /tmp/stress_ram.log 2>/dev/null
    sleep 1
done &
RAM_MON_PID=$!

# Monitor CPU
while true; do
    timestamp=$(date +%s.%N)
    cpu_total=$(ps aux | grep Python | grep -v grep | awk '{sum+=$3} END {print sum}')
    echo "$timestamp $cpu_total" >> /tmp/stress_cpu.log
    sleep 1
done &
CPU_MON_PID=$!

echo -e "${GREEN}✓ Monitoring started${NC}"
echo ""

# Launch parallel clients
echo -e "${YELLOW}[3/3] Launching parallel clients...${NC}"
echo "========================================="
echo ""

CLIENT_PIDS=()
START_TIME=$(date +%s)

for i in $(seq 1 $MAX_CLIENTS); do
    # For testing: use FORCE_LANG env variable if set, otherwise alternate
    if [ -n "$FORCE_LANG" ]; then
        if [ "$FORCE_LANG" = "EN" ]; then
            TEST_CMD="python test_librispeech.py ../test_audio/LibriSpeech/dev-clean/1272/128104"
            LANG_NAME="EN"
        else
            TEST_CMD="python test_russian.py ../test_audio/ru_test"
            LANG_NAME="RU"
        fi
    else
        lang=$((i % 2))  # Alternate EN/RU
        if [ $lang -eq 1 ]; then
            TEST_CMD="python test_librispeech.py ../test_audio/LibriSpeech/dev-clean/1272/128104"
            LANG_NAME="EN"
        else
            TEST_CMD="python test_russian.py ../test_audio/ru_test"
            LANG_NAME="RU"
        fi
    fi
    
    echo -e "${BLUE}[$(date +%H:%M:%S)] Client $i ($LANG_NAME) starting...${NC}"
    
    # Start client in background and redirect output
    $TEST_CMD > /tmp/client_${i}.log 2>&1 &
    CLIENT_PID=$!
    CLIENT_PIDS+=($CLIENT_PID)
    
    echo "  PID: $CLIENT_PID"
    
    # Wait delay before starting next client (except for last one)
    if [ $i -lt $MAX_CLIENTS ]; then
        sleep $DELAY_BETWEEN_STARTS
    fi
done

echo ""
echo "========================================="
echo -e "${GREEN}All $MAX_CLIENTS clients launched${NC}"
echo "Waiting for completion..."
echo "========================================="
echo ""

# Wait for all clients to complete
SUCCESS_COUNT=0
FAIL_COUNT=0

for i in $(seq 1 $MAX_CLIENTS); do
    pid=${CLIENT_PIDS[$((i-1))]}
    
    if wait $pid 2>/dev/null; then
        result=$(tail -5 /tmp/client_${i}.log | grep -E "ALL WORDS CAPTURED|Coverage: 100" || echo "UNKNOWN")
        if [[ $result == *"100"* ]] || [[ $result == *"ALL WORDS"* ]]; then
            echo -e "${GREEN}✓${NC} Client $i (PID $pid): SUCCESS"
            SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
        else
            echo -e "${RED}✗${NC} Client $i (PID $pid): FAILED (incomplete)"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    else
        echo -e "${RED}✗${NC} Client $i (PID $pid): FAILED (error)"
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "========================================="
echo "STRESS TEST RESULTS"
echo "========================================="
echo ""
echo "Test Duration: ${DURATION}s"
echo "Total Clients: $MAX_CLIENTS"
echo -e "${GREEN}Successful: $SUCCESS_COUNT${NC}"
echo -e "${RED}Failed: $FAIL_COUNT${NC}"
echo ""

if [ $SUCCESS_COUNT -eq $MAX_CLIENTS ]; then
    echo -e "${GREEN}✓ ALL CLIENTS SUCCESSFUL${NC}"
    echo "  Server handled $MAX_CLIENTS parallel clients!"
else
    echo -e "${YELLOW}⚠ Some clients failed${NC}"
    echo "  Max stable capacity: ~$SUCCESS_COUNT concurrent clients"
fi

# Stop monitoring
kill $RAM_MON_PID $CPU_MON_PID 2>/dev/null || true
sleep 2

# Analyze resource usage
echo ""
echo "========================================="
echo "RESOURCE USAGE ANALYSIS"
echo "========================================="
echo ""

python3 << 'PYEOF'
import re

# Parse RAM
with open('/tmp/stress_ram.log', 'r') as f:
    content = f.read()

samples = content.split('=== ')
ram_samples = []

for sample in samples[1:]:
    lines = sample.split('\n')
    total_mem = 0
    count = 0
    
    for line in lines[1:]:
        if 'Python' in line:
            parts = line.split()
            if len(parts) >= 8:
                mem_str = parts[7]
                if 'M' in mem_str:
                    total_mem += float(mem_str.replace('M', ''))
                elif 'G' in mem_str:
                    total_mem += float(mem_str.replace('G', '')) * 1024
                count += 1
    
    if count > 0:
        ram_samples.append({'total_mb': total_mem, 'processes': count})

if ram_samples:
    mem_values = [s['total_mb'] for s in ram_samples]
    proc_counts = [s['processes'] for s in ram_samples]
    
    print("RAM USAGE:")
    print(f"  Average: {sum(mem_values)/len(mem_values):.0f} MB ({sum(mem_values)/len(mem_values)/1024:.2f} GB)")
    print(f"  Peak: {max(mem_values):.0f} MB ({max(mem_values)/1024:.2f} GB)")
    print(f"  Max Processes: {max(proc_counts)}")
    print()

# Parse CPU
with open('/tmp/stress_cpu.log', 'r') as f:
    cpu_lines = f.readlines()

cpu_values = []
for line in cpu_lines:
    parts = line.strip().split()
    if len(parts) == 2:
        try:
            cpu_values.append(float(parts[1]))
        except:
            pass

if cpu_values:
    print("CPU USAGE:")
    print(f"  Average: {sum(cpu_values)/len(cpu_values):.1f}%")
    print(f"  Peak: {max(cpu_values):.1f}%")
    print(f"  Median: {sorted(cpu_values)[len(cpu_values)//2]:.1f}%")

PYEOF

echo ""
echo "========================================="

# Show individual client logs summary
echo ""
echo "CLIENT DETAILS:"
for i in $(seq 1 $MAX_CLIENTS); do
    coverage=$(grep "Coverage:" /tmp/client_${i}.log 2>/dev/null | tail -1 || echo "N/A")
    latency=$(grep "Average latency:" /tmp/client_${i}.log 2>/dev/null | tail -1 || echo "N/A")
    
    echo "  Client $i (EN): $coverage | $latency"
done

echo ""
echo "========================================="
echo "Test completed!"
echo ""

exit 0
