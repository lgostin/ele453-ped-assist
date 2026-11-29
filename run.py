#!/usr/bin/env python3
"""Entry point for the baseline demo. The pipeline itself is ped_assist/pipeline.py.

  python run.py --source walk.mp4 --out annotated.mp4
  python run.py --config configs/runtime/coral.yaml --source 0
"""
from ped_assist.pipeline import main

if __name__ == "__main__":
    main()
