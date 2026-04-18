# Offline Image Tagger

Automatically tag your images with OCR text extraction and AI-powered categorization. Everything runs locally on your M1 Mac for complete privacy.

## Features

- **Multilingual OCR**: Extracts text in English, Chinese (Simplified & Traditional), Japanese, Korean, and 80+ languages
- **Transformer OCR**: Optional TrOCR model for higher accuracy on printed English text
- **AI Categorization**: Automatically categorizes images using OpenAI's CLIP model
- **Fast Search**: Full-text search across all your images in any language
- **Completely Offline**: All processing happens locally, no internet required
- **SQLite Database**: Fast, lightweight storage for metadata
- **M1 Optimized**: Uses Metal Performance Shaders (MPS) for GPU acceleration

## Categories Detected

The system can detect 40+ categories including:
- Animals (cat, dog, pet)
- People (person, portrait, selfie, group photo)
- Nature (landscape, mountains, beach, forest)
- Documents (text, screenshot, receipt, invoice, account info)
- Food, vehicles, architecture, art, and more

## Installation

### 1. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

**Note**: First run will download models (~350MB for CLIP, ~100MB for EasyOCR English+Chinese+Japanese). Additional language models are downloaded as needed.

## Usage

### Process Images

Process all images in a directory (with English + Simplified Chinese + Japanese OCR by default):

```bash
python image_tagger.py process /path/to/your/images
```

Process with custom languages:

```bash
# English + Traditional Chinese
python image_tagger.py process /path/to/your/images --languages en ch_tra

# English + Simplified Chinese + Japanese + Korean
python image_tagger.py process /path/to/your/images --languages en ch_sim ja ko

# Only English
python image_tagger.py process /path/to/your/images --languages en

# Only Japanese
python image_tagger.py process /path/to/your/images --languages ja
```

**Supported Languages:**
- `en` - English
- `ch_sim` - Simplified Chinese (简体中文)
- `ch_tra` - Traditional Chinese (繁體中文)
- `ja` - Japanese (日本語)
- `ja` - Japanese
- `ko` - Korean
- `fr` - French
- `de` - German
- `es` - Spanish
- `ru` - Russian
- And 70+ more! See [EasyOCR language list](https://www.jaided.ai/easyocr/)

Process without subdirectories:

```bash
python image_tagger.py process /path/to/your/images --no-recursive
```

Skip OCR for faster processing (categorization only):

```bash
# Only categorize, no text extraction (~10x faster)
python image_tagger.py process /path/to/your/images --no-ocr
```

Try GPU acceleration for OCR (experimental on M1):

```bash
# May speed up OCR, but could be unstable
python image_tagger.py process /path/to/your/images --use-gpu
```

Use transformer-based OCR (TrOCR) for better accuracy:

```bash
# More accurate for printed English text (documents, screenshots, receipts)
# English only, ~330MB model download on first run
python image_tagger.py process /path/to/your/images --use-transformer

# Combine with GPU for faster processing
python image_tagger.py process /path/to/your/images --use-transformer --use-gpu
```

Use PaddleOCR for better CJK (Chinese/Japanese/Korean) support:

```bash
# Best accuracy for Chinese text (transformer-based, ~10MB models)
python image_tagger.py process /path/to/your/images --use-paddle

# Specify language (default is Chinese + English)
python image_tagger.py process /path/to/your/images --use-paddle --languages ch en

# Japanese support
python image_tagger.py process /path/to/your/images --use-paddle --languages japan en

# Korean support
python image_tagger.py process /path/to/your/images --use-paddle --languages korean en

# With GPU acceleration
python image_tagger.py process /path/to/your/images --use-paddle --use-gpu
```

Use a custom database file:

```bash
python image_tagger.py process /path/to/your/images --db my_images.db
```

### Performance Options

| Option | Speed | OCR Model | Languages | GPU | Use Case |
|--------|-------|-----------|-----------|-----|----------|
| Default | Normal | EasyOCR | 80+ | CLIP only | General multilingual text |
| `--use-paddle` | Normal | PaddleOCR | CJK + 80+ | CLIP only | **Best for Chinese/Japanese/Korean** |
| `--use-paddle --use-gpu` | Fast | PaddleOCR | CJK + 80+ | Both | **Fastest + best for CJK** |
| `--use-transformer` | Normal | TrOCR | English | CLIP only | Best accuracy for English documents |
| `--use-transformer --use-gpu` | Fast | TrOCR | English | Both | Fastest + most accurate for English |
| `--no-ocr` | Fast | None | N/A | CLIP only | Quick categorization, no text search |
| `--use-gpu` | Faster* | EasyOCR | 80+ | Both | Experimental, may be unstable |

*GPU acceleration for EasyOCR is experimental and may not work reliably on M1 Macs.

**When to use PaddleOCR (`--use-paddle`):**
- Processing Chinese, Japanese, or Korean text (significantly better than EasyOCR)
- Need transformer-based accuracy for CJK languages
- Want smaller model sizes (~10MB vs ~100MB)
- Best choice for Asian language documents, receipts, screenshots

**When to use TrOCR (`--use-transformer`):**
- Processing documents, receipts, invoices, screenshots with English text
- Need highest accuracy for printed English text
- Don't need multilingual support
- Have ~500MB extra space for model (330MB TrOCR + existing models)

### Search Images

Search by any text in any language (filename, OCR text, or categories):

```bash
# English searches
python image_tagger.py search "invoice"
python image_tagger.py search "cat"
python image_tagger.py search "vacation"

# Chinese searches
python image_tagger.py search "发票"
python image_tagger.py search "猫"
python image_tagger.py search "账单"
python image_tagger.py search "身份证"

# Japanese searches
python image_tagger.py search "領収書"
python image_tagger.py search "猫"
python image_tagger.py search "写真"

# Korean searches
python image_tagger.py search "영수증"
python image_tagger.py search "고양이"
```

Search by specific category:

```bash
python image_tagger.py category "landscape"
python image_tagger.py category "document"
python image_tagger.py category "person"
```

Limit results:

```bash
python image_tagger.py search "cat" --limit 10
```

### View Statistics

```bash
python image_tagger.py stats
```

### List All Tags

```bash
# Show all tags with their counts
python image_tagger.py tags

# Show only tags that appear at least 5 times
python image_tagger.py tags --min-count 5
```

## OCR Model Comparison

This tool supports three OCR engines:

### EasyOCR (Default)
- **Languages**: 80+ languages including English, Chinese, Japanese, Korean, etc.
- **Best for**: Multilingual documents, handwritten text, mixed-language images
- **Model size**: ~100MB per language pair
- **Accuracy**: Good for general use
- **Speed**: 2-5 seconds per image on M1
- **Technology**: LSTM-based deep learning

### PaddleOCR (Transformer-based, `--use-paddle`) ⭐ **Recommended for CJK**
- **Languages**: Chinese, Japanese, Korean, English + 80+ languages
- **Best for**: CJK text (significantly better than EasyOCR), receipts, documents, screenshots
- **Model size**: ~10MB per language (much smaller than EasyOCR)
- **Accuracy**: Higher accuracy than EasyOCR for CJK languages (10-20% improvement)
- **Speed**: Similar to EasyOCR (2-5 seconds), faster with `--use-gpu`
- **Technology**: PP-OCRv4 with transformer components
- **Advantages**: 
  - Better text detection for complex layouts
  - Handles rotated text automatically
  - Smaller models, faster downloads
  - State-of-the-art for Chinese text

### TrOCR (Transformer-based, `--use-transformer`)
- **Languages**: English only (printed text optimized)
- **Best for**: English documents, receipts, invoices, screenshots, clean printed text
- **Model size**: ~330MB (microsoft/trocr-base-printed)
- **Accuracy**: Higher accuracy than EasyOCR for printed English text
- **Speed**: Similar to EasyOCR (2-5 seconds), faster with `--use-gpu`
- **Technology**: Vision Transformer + Text Transformer (encoder-decoder)

## Recommendations:

1. **For Chinese/Japanese/Korean text**: Use `--use-paddle` (best accuracy + smaller models)
2. **For English-only text**: Use `--use-transformer` (highest accuracy for English)
3. **For multilingual mixed text**: Use default EasyOCR or `--use-paddle`
4. **For handwritten text**: Use default EasyOCR
5. **For quick categorization without text**: Use `--no-ocr`

## Examples

### Example 1: Process multilingual photos (English + Chinese + Japanese)

```bash
# Process all images with default languages (English + Chinese + Japanese)
python image_tagger.py process ~/Pictures

# Search for receipts in English
python image_tagger.py search "receipt"

# Search for receipts in Chinese
python image_tagger.py search "发票"

# Search for receipts in Japanese
python image_tagger.py search "領収書"

# Find Chinese ID cards
python image_tagger.py search "身份証"

# Find all cat photos
python image_tagger.py category "cat"

# Find vacation photos
python image_tagger.py search "beach OR travel OR vacation"
```

### Example 2: Process screenshots

```bash
# Process screenshots folder
python image_tagger.py process ~/Desktop/Screenshots

# Find screenshots with specific text
python image_tagger.py search "error message"

# Find all documents
python image_tagger.py category "document"
```

## How It Works

1. **Image Processing**: Scans your directory for images (jpg, png, gif, etc.)
2. **OCR Extraction**: Uses EasyOCR to extract all text from each image
3. **Categorization**: Uses CLIP to match images with 40+ predefined categories
4. **Storage**: Saves metadata to SQLite database with full-text search
5. **Search**: Query by filename, OCR text, or categories instantly

## Performance

On a 16GB M1 Mac:
- Processing speed: ~2-5 seconds per image (depending on size and complexity)
- Search: Instant (full-text index)
- Memory usage: ~2-3GB (models loaded in memory)

## Database Schema

The SQLite database stores:
- File path and name
- OCR extracted text
- Detected categories (JSON array)
- Image dimensions
- File size
- Processing date

## Privacy

- ✅ Everything runs locally
- ✅ No internet connection required (after initial model download)
- ✅ No data sent to external servers
- ✅ Full control over your data

## Troubleshooting

### Models not downloading

If you're behind a firewall, manually download models:
- CLIP: https://github.com/openai/CLIP
- EasyOCR: Models auto-download on first run

### Out of memory errors

If processing large images, reduce batch size or process fewer images at once.

### Slow processing

First run downloads models (~450MB total). Subsequent runs are faster. On M1, GPU acceleration (MPS) is enabled automatically.

## Adding Custom Categories

Edit the `categories` list in `image_tagger.py` line 47-66 to add your own categories:

```python
self.categories = [
    "your custom category",
    "another category",
    # ... existing categories
]
```

## Requirements

- Python 3.8+
- macOS (M1/M2 with MPS support) or any system with CPU/CUDA
- ~500MB disk space for models
- ~2GB RAM for processing

## License

MIT License - Feel free to modify and use as needed.
