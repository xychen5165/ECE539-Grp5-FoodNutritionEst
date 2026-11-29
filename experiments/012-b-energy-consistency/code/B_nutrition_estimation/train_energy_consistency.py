"""B10: use the B9 model/transform and add only the fixed 0.1 energy penalty."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from B_nutrition_estimation.train_log_huber import main

if __name__=='__main__':main('B10')
