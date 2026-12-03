import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # the `costtree` package
sys.path.insert(0, HERE)                    # tests/bruteforce.py
