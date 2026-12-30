"""The same as h100/prices.py, from the Qwen repetitions of test 2.   python3 prices_qwen.py TEST2_FOLDER"""
import os

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prices.py")).read()
assert src.count("/run_20b_*/log.txt") == 1
exec(src.replace("/run_20b_*/log.txt", "/run_qwen_*/log.txt"))
