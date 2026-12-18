"""Portfolio evaluation helper; uses the original feature extraction and model functions."""
import argparse
import time
from pathlib import Path

import numpy as np

from feature_extract import select_features
from train import Two_Layer_Neural_Network, Mean_IoU_Function, MSE_Function


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--weights-dir", type=Path, default=Path(__file__).resolve().parent / "weights")
    parser.add_argument("--predictions", type=Path, default=None, help="Optional output CSV (target and predicted boxes)")
    args = parser.parse_args()

    hidden = np.loadtxt(args.weights_dir / "w_hidden.csv", delimiter=",")
    output = np.loadtxt(args.weights_dir / "w_output.csv", delimiter=",")
    if hidden.shape != (96, 1613) or output.shape != (4, 97):
        raise ValueError(f"Unexpected weight shapes: {hidden.shape}, {output.shape}")
    if not (np.isfinite(hidden).all() and np.isfinite(output).all()):
        raise ValueError("Non-finite weight values")

    start = time.process_time()
    x, y = select_features(args.dataset)
    y_hat, _, _, _ = Two_Layer_Neural_Network(x, hidden.T, output.T)
    cpu_time = time.process_time() - start
    print("Samples:", len(x))
    print("Mean IoU:", Mean_IoU_Function(y_hat, y))
    print("MSE (sum over 4 coordinates / samples):", MSE_Function(y_hat, y))
    print("CPU time (feature extraction + inference):", cpu_time, "s")
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.predictions, np.column_stack((y, y_hat)), delimiter=",",
                   header="target_x0,target_y0,target_x1,target_y1,pred_x0,pred_y0,pred_x1,pred_y1",
                   comments="")


if __name__ == "__main__":
    main()
