#!/usr/bin/env python3
"""Legacy random-parameter backtest launcher, despite the historical filename.

Mutates ARp.py defaults and runs a native venv Freqtrade backtest at the hard-coded
15m timeframe/date range. It does not run Freqtrade hyperopt. Not a supported
launcher for the current hourly paper bot; retain for isolated historical experiments.
"""
import os
import sys
import subprocess
import datetime
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR

ENV_FOLDER = os.environ.get("FREQTRADE_VENV", os.path.join(PROJECT_ROOT, ".venv"))
STRATEGY_FILE = os.path.join(PROJECT_ROOT, "user_data", "strategies", "ARp.py")
STRATEGY_NAME = "ARp"
CONFIG_FILE_NAME = "config.json"
TIMEFRAME = "15m"
TIMEFRAME_detail = "1m"
TIMERANGE = "20200101-20250211"

def get_env_python(env_path):
    """
    Given the path to a Python virtual environment, return the path to its python executable.
    On Windows, it's expected at <env_path>/Scripts/python.exe.
    On POSIX systems, at <env_path>/bin/python.
    """
    if os.name == 'nt':
        python_exe = os.path.join(env_path, "Scripts", "python.exe")
    else:
        python_exe = os.path.join(env_path, "bin", "python")
    if not os.path.exists(python_exe):
        raise FileNotFoundError(f"Python executable not found in the environment at: {python_exe}")
    return python_exe

def extract_defaults(file_path):
    """
    Scan the given file for parameter definitions (using IntParameter or DecimalParameter)
    and extract their default expressions as text (without evaluating DEFAULTS lookups).
    
    Expected lines are like:
      ts_buy_window = IntParameter(1, 72, default=48, space='buy', optimize=True)
    Returns a dictionary mapping parameter names to their default values.
    """
    defaults = {}
    regex = re.compile(
        r'(?P<param>[\w_]+)\s*=\s*(?:IntParameter|DecimalParameter)'
        r'\([^)]*?default\s*=\s*(?P<value>[^,\)\s]+)'
    )
    try:
        with open(file_path, 'r') as f:
            for line in f:
                m = regex.search(line)
                if m:
                    param = m.group("param")
                    value = m.group("value")
                    defaults[param] = value
    except Exception as e:
        print(f"Error reading file to extract defaults: {e}")
    return defaults

def sanitize_filename(s):
    """
    Replace characters not allowed in filenames with underscores.
    """
    return re.sub(r'[\\/*?:"<>| ]+', '_', s)

def main():
    # Interpreter comes from FREQTRADE_VENV or .venv, not a command-line argument.

    env_path = ENV_FOLDER
    target_file = STRATEGY_FILE

    # Determine the directory where this script is located.
    script_dir = SCRIPT_DIR

    # Get the python executable from the specified environment.
    try:
        env_python = get_env_python(env_path)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # Ensure that randomize_defaults.py is in the same folder.
    randomize_script = os.path.join(script_dir, "randomize_defaults.py")
    if not os.path.exists(randomize_script):
        print(f"Error: randomize_defaults.py not found in {script_dir}")
        sys.exit(1)

    # Define the target strategy file to be modified.
    
    if not os.path.exists(target_file):
        print(f"Error: Target file {target_file} not found.")
        sys.exit(1)

    # NOTE: freqtrade loads <strategy>.json (ARp.json) at runtime and those parameters OVERRIDE
    # the defaults defined in the .py file. Randomizing the .py defaults below has NO EFFECT on
    # the backtest while ARp.json exists, so the "random search" would silently re-run the same
    # parameters. Warn loudly (async_hyperopts.py removes ARp.json before launching runs).
    params_json = os.path.join(os.path.dirname(target_file), f"{STRATEGY_NAME}.json")
    if os.path.exists(params_json):
        print(
            f"WARNING: {params_json} exists and OVERRIDES the randomized defaults in "
            f"{os.path.basename(target_file)}. Remove it so the random search actually varies "
            f"parameters (see async_hyperopts.py)."
        )

    # Run the randomize_defaults.py script using the environment's python.
    print("Randomizing default parameter values...")
    try:
        subprocess.run([env_python, randomize_script, target_file], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running randomize_defaults.py: {e}")
        sys.exit(1)

    # After modification, extract the default parameter values from the target file.
    defaults = extract_defaults(target_file)
    # Build a string like "ts_buy_window-13_delta_buy_window-36_..."
    defaults_str = "_".join([f"{k}-{v}" for k, v in defaults.items()])
    defaults_str = sanitize_filename(defaults_str)

    # Create a unique log filename using a timestamp and the default values.
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"backtest_{timestamp}_{defaults_str}.log"
    # Define the folder where logs will be saved.
    log_folder = os.path.join(script_dir, f"backtest_logs_{TIMEFRAME}")
    os.makedirs(log_folder, exist_ok=True)
    log_file_path = os.path.join(log_folder, log_filename)

    # Prepare the environment variables for running the freqtrade command.
    # We prepend the virtual environment's executable folder to the PATH so that
    # commands like "freqtrade" are resolved from that environment.
    env = os.environ.copy()
    if os.name == 'nt':
        env_exec_folder = os.path.join(env_path, "Scripts")
    else:
        env_exec_folder = os.path.join(env_path, "bin")
    env["PATH"] = env_exec_folder + os.pathsep + env.get("PATH", "")

    # Build the freqtrade backtesting command.
    # Note: We use `env_python -m freqtrade ...` so that the freqtrade module is run
    # with the correct environment.
    config_file = os.path.join(script_dir, "user_data", CONFIG_FILE_NAME)
    print(config_file)
    freqtrade_cmd = [
        env_python, "-m", "freqtrade", "backtesting",
        "--strategy", STRATEGY_NAME,
        "--config", config_file,
        "--timeframe", TIMEFRAME,
        "--timeframe-detail", TIMEFRAME_detail,
        "--timerange", TIMERANGE
    ]

    print("Running freqtrade backtesting command...")
    print(freqtrade_cmd)
    print("Log output will be saved to:", log_file_path)

    # Run the freqtrade command while capturing all terminal output into the log file.
    with open(log_file_path, "w") as log_file:
        process = subprocess.Popen(freqtrade_cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
        process.communicate()  # wait for the command to finish

    print("Backtesting completed. Please check the log file for details.")

if __name__ == "__main__":
    main()
