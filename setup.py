#!/bin/bash

set -e

echo "🚀 Setting up LOCAL Doc Companion (full setup)..."

# -------- 1. Install Homebrew if missing --------
if ! command -v brew &> /dev/null
then
    echo "🍺 Homebrew not found. Installing..."

    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

    # Add brew to PATH (Apple Silicon vs Intel)
    if [[ -d "/opt/homebrew/bin" ]]; then
        echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
        eval "$(/opt/homebrew/bin/brew shellenv)"
    else
        echo 'eval "$(/usr/local/bin/brew shellenv)"' >> ~/.zprofile
        eval "$(/usr/local/bin/brew shellenv)"
    fi
else
    echo "✅ Homebrew already installed"
fi

# -------- 2. Install dependencies via brew --------
echo "📦 Installing system dependencies..."

brew update
brew install python3 git curl

# -------- 3. Install Ollama --------
if ! command -v ollama &> /dev/null
then
    echo "🧠 Installing Ollama..."
    brew install ollama
else
    echo "✅ Ollama already installed"
fi

# -------- 4. Start Ollama --------
echo "🚀 Starting Ollama service..."
nohup ollama serve > /dev/null 2>&1 &

sleep 3

# -------- 5. Pull models --------
echo "⬇️ Pulling models (this may take a while)..."
ollama pull llama3
ollama pull nomic-embed-text

# -------- 6. Python virtual environment --------
echo "🐍 Setting up Python virtual environment..."

python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip

# -------- 7. Python dependencies --------
echo "📚 Installing Python packages..."

pip install requests beautifulsoup4 numpy faiss-cpu ollama

# -------- 8. Done --------
echo ""
echo "✅ Setup complete!"
echo ""
echo "👉 To run:"
echo "source venv/bin/activate"
echo "python doc_companion_local.py"
echo ""
echo "💡 Tip: First run may be slow due to embeddings"
