"""Run the official ten-seed API with the submitted custom agent."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',default='policy_official.json');a=p.parse_args()
 from submission import agent
 from survive_day.eval import evaluate,write_report
 report=evaluate(agent)
 write_report(report,a.out)
 print('Official evaluation complete:',a.out)
