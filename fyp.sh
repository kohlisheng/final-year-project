#!/bin/bash

echo "======================================"
echo " FinBERT Stock Analyzer Setup"
echo "======================================"

# 建立 virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# 啓動 venv
source venv/bin/activate

# 更新 pip
echo "Updating pip..."
pip install --upgrade pip

# 安裝 libraries
echo "Installing required libraries..."

pip install \
torch \
transformers \
tensorflow \
scikit-learn \
pandas \
numpy \
matplotlib \
yfinance \
feedparser \
beautifulsoup4 \
requests

echo "======================================"
echo " Running Program..."
echo "======================================"

# 執行程式
python fypv5.py