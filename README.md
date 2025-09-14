README.md template
# Project Name

## Overview
This project demonstrates Run-Length Encoding (RLE) for segmentation masks and how to train models for multi-class segmentation.

## Folder Structure
- data/: Input datasets
- outputs/: Predicted masks
- .env: Environment variables
- requirements.txt: Python dependencies
- setup_env.sh: Script to create virtual environment

## How to Set Up
1. Clone the repo.
2. Fill in your paths in `.env`.
3. Run the environment setup script:
   ```bash
   bash setup_env.sh
   ```

Activate the virtual environment:

```
source venv/bin/activate   # Windows: venv\Scripts\activate
```
Run your scripts as needed.

RLE Encoding Example

Mask:

0 0 1 1 0
0 0 1 1 0
0 0 0 0 0
1 1 0 0 0
1 1 0 0 0


Flattened and RLE: "3 2 8 2 16 2 21 2"

Notes

Each class in multi-class masks is encoded separately.

.env allows each person to customize paths and batch sizes.