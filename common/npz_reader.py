import csv
from pathlib import Path

import numpy as np


def read_npz(path, coefficients_name):
    path = Path(path)
    npz_path = path / f"{coefficients_name}.npz"
    csv_path = path / f"{coefficients_name}.csv"

    with np.load(npz_path) as data:
        print(data.files)

        for name in data.files:
            array = data[name]
            print(name, array.shape, array.dtype)

        coefficient_names = [name for name in data.files if name.startswith("component_")]
        coefficient_columns = [
            f"dct_{row}_{column}" for row in range(8) for column in range(8)
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["component", "block_row", "block_column", *coefficient_columns])

            for name in coefficient_names:
                coefficients = data[name]
                for block_row in range(coefficients.shape[0]):
                    for block_column in range(coefficients.shape[1]):
                        block = coefficients[block_row, block_column].reshape(-1)
                        writer.writerow([name, block_row, block_column, *block.tolist()])

    print(f"Saved all component coefficients to {csv_path}")