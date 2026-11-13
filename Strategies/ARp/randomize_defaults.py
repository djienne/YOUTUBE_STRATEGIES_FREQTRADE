#!/usr/bin/env python3
"""Legacy in-place randomizer of Parameter default= expressions, not FALLBACK_PARAMS.

A canonical ARp.json can override these values. Use only on isolated experiment
copies; the current paper strategy is configured through ARp.json instead.
"""
import re
import sys
import fileinput
import random

# This regex captures the whole parameter assignment up to and after the default value.
# It expects lines of the form:
#
#   ts_buy_window = IntParameter(1, 72, default=48, space='buy', optimize=True)
#   min_gap_percent = DecimalParameter(0.02, 0.10, default=0.04, decimals=2, space='buy', optimize=True)
#
# The groups are:
#   left:    Everything from the variable name up to and including "default=".
#   param_type: "IntParameter" or "DecimalParameter".
#   min_val: The first argument (min value).
#   max_val: The second argument (max value).
#   default_val: The current default value (which will be replaced).
#   right:   The remainder of the parameter call.
pattern = re.compile(
    r'(?P<left>[\w_]+\s*=\s*(?P<param_type>IntParameter|DecimalParameter)\(\s*'
    r'(?P<min_val>[^,]+)\s*,\s*'
    r'(?P<max_val>[^,]+)\s*,\s*default\s*=\s*)'
    r'(?P<default_val>[^,\)\s]+)'
    r'(?P<right>.*)'
)

def randomize_line(line):
    def repl(m):
        left = m.group("left")
        param_type = m.group("param_type")
        min_val = m.group("min_val").strip()
        max_val = m.group("max_val").strip()
        # old_default = m.group("default_val")  # not used in replacement
        right = m.group("right")
        
        # For integer parameters, sample a random integer.
        if param_type == "IntParameter":
            try:
                min_int = int(min_val)
                max_int = int(max_val)
            except ValueError:
                # If conversion fails, leave the line unchanged.
                return m.group(0)
            new_default = random.randint(min_int, max_int)
        # For decimal parameters, sample a random float.
        elif param_type == "DecimalParameter":
            try:
                min_float = float(min_val)
                max_float = float(max_val)
            except ValueError:
                return m.group(0)
            new_default = random.uniform(min_float, max_float)
            # If a decimals argument is present later, round to that many decimals.
            decimals_match = re.search(r"decimals\s*=\s*(\d+)", right)
            if decimals_match:
                decimals = int(decimals_match.group(1))
                new_default = round(new_default, decimals)
        else:
            return m.group(0)
        
        # Reassemble the line with the new default.
        return f"{left}{new_default}{right}"
    
    # Apply the substitution on the line.
    return pattern.sub(repl, line)

def main():
    if len(sys.argv) != 2:
        print("Usage: python randomize_defaults.py <python_source_file>")
        sys.exit(1)

    file_path = sys.argv[1]
    
    # Process the file in place.
    for line in fileinput.input(files=[file_path], inplace=True):
        sys.stdout.write(randomize_line(line))
    
    print("File updated successfully.")

if __name__ == '__main__':
    main()
