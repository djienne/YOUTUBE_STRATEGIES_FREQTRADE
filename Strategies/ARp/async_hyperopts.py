#!/usr/bin/env python3
"""Legacy concurrent random-backtest launcher; it is not Freqtrade hyperopt.

Prompts to remove ARp.json and launches helpers that mutate the shared ARp.py.
Do not run against the preserved paper checkout. Its historical 15m configuration
and shared-source concurrency are not the current hourly validation workflow.
"""
import asyncio
import sys
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR

DELAY = 20  # seconds
TIMEFRAME = "15m"
STRATEGY_FILE = os.path.join(PROJECT_ROOT, "user_data", "strategies", "ARp.py")
JSON_FILE = os.path.join(PROJECT_ROOT, "user_data", "strategies", "ARp.json")
LOGS_DIR = os.path.join(PROJECT_ROOT, f"backtest_logs_{TIMEFRAME}")
CUSTOM_HYPEROPT = os.path.join(PROJECT_ROOT, "custom_hyperopt.py")

# Check if the JSON file exists and ask the user if they want to remove it.
if os.path.exists(JSON_FILE):
    user_input = input(f"File {JSON_FILE} exists. Do you want to remove it? (y/n): ").strip().lower()
    if user_input.startswith('y'):
        try:
            os.remove(JSON_FILE)
            print(f"{JSON_FILE} has been removed.")
        except Exception as e:
            print(f"An error occurred while trying to remove {JSON_FILE}: {e}")
    else:
        print(f"Keeping {JSON_FILE}.")

async def run_hyperopt(run_id: int):
    """Run one instance of custom_hyperopt.py and print its output."""
    print(f"[Run {run_id}] Starting custom_hyperopt.py")
    proc = await asyncio.create_subprocess_exec(
        sys.executable, CUSTOM_HYPEROPT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    try:
        stdout, stderr = await proc.communicate()
    except asyncio.CancelledError:
        print(f"[Run {run_id}] Cancellation requested; terminating subprocess...")
        proc.terminate()
        try:
            await asyncio.wait_for(proc.communicate(), timeout=5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
        raise
    print(f"[Run {run_id}] Finished with exit code {proc.returncode}")
    if stdout:
        print(f"[Run {run_id}] [stdout]\n{stdout.decode()}")
    if stderr:
        print(f"[Run {run_id}] [stderr]\n{stderr.decode()}")

async def main(pool_size: int, total_runs: int):
    running = set()   # Currently running tasks.
    started = 0       # Count of processes launched so far.
    last_start_time = 0  # Time when the last process was launched.

    try:
        while started < total_runs or running:
            now = time.time()
            # If we can start a new process...
            if started < total_runs and len(running) < pool_size:
                try:
                    mod_time = os.path.getmtime(STRATEGY_FILE)
                except OSError as e:
                    print(f"Error accessing {STRATEGY_FILE}: {e}")
                    await asyncio.sleep(1)
                    continue

                # Determine when the file will be considered stable.
                file_stable_time = mod_time + DELAY
                # Enforce a delay between process launches.
                next_allowed_launch = last_start_time + DELAY
                # We cannot start before both conditions are met.
                target_time = max(file_stable_time, next_allowed_launch)
                wait_time = max(0, target_time - now)
                if wait_time > 0:
                    print(f"Waiting {wait_time:.2f} seconds before launching next process...")
                    await asyncio.sleep(wait_time)
                    continue

                # Conditions are met; launch the process.
                started += 1
                last_start_time = time.time()
                task = asyncio.create_task(run_hyperopt(started))
                running.add(task)
                task.add_done_callback(running.discard)
            else:
                # Either no runs left or pool is full; wait a short while.
                await asyncio.sleep(0.1)
    except KeyboardInterrupt:
        print("Ctrl+C detected; cancelling running tasks...")
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        raise

    print("All tasks finished.")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python async_hyperopts.py <pool_size> <total_runs>")
        sys.exit(1)
    try:
        pool_size = int(sys.argv[1])
        total_runs = int(sys.argv[2])
    except ValueError:
        print("Please provide valid integers for pool_size and total_runs.")
        sys.exit(1)

    # Count files in backtest_logs and subtract from total_runs.
    if os.path.exists(LOGS_DIR) and os.path.isdir(LOGS_DIR):
        try:
            logs_files = [f for f in os.listdir(LOGS_DIR)
                          if os.path.isfile(os.path.join(LOGS_DIR, f))]
            logs_count = len(logs_files)
            print(f"Found {logs_count} file(s) in {LOGS_DIR}.")
            total_runs -= logs_count
            print(f"Adjusted total_runs: {total_runs}")
            if total_runs <= 0:
                print("No runs to execute after accounting for existing log files. Exiting.")
                sys.exit(0)
        except Exception as e:
            print(f"Error reading files from {LOGS_DIR}: {e}")
    else:
        print(f"{LOGS_DIR} does not exist. Continuing with provided total_runs.")

    try:
        asyncio.run(main(pool_size, total_runs))
    except KeyboardInterrupt:
        print("Script cancelled by user.")
        sys.exit(0)
