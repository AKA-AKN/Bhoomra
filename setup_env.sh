#!/bin/bash

# 1. Create virtual environment
python -m venv venv

# 2. Activate virtual environment
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Upgrade pip
pip install --upgrade pip

# 4. Install all modules from requirements.txt
pip install -r requirements.txt

echo "Environment setup complete!"
