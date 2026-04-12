# Offline Image Tagger

Automatically tag your images with OCR text extraction and AI-powered categorization. Everything runs locally on your M1 Mac for complete privacy.

## Features

- **Multilingual OCR**: Extracts text in English, Chinese (Simplified & Traditional), Japanese, Korean, and 80+ languages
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

**Note**: First run will download models (~350MB for CLIP, ~100MB for EasyOCR English+Chinese). Additional language models are downloaded as needed.

## Usage

### Process Images

Process all images in a directory (with English + Simplified Chinese OCR by default):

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
```

**Supported Languages:**
- `en` - English
- `ch_sim` - Simplified Chinese (简体中文)
- `ch_tra` - Traditional Chinese (繁體中文)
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

Use a custom database file:

```bash
python image_tagger.py process /path/to/your/images --db my_images.db
```

### Performance Options

| Option | Speed | OCR | GPU | Use Case |
|--------|-------|-----|-----|----------|
| Default | Normal | ✓ | CLIP only | Best accuracy, supports text search |
| `--no-ocr` | Fast | ✗ | CLIP only | Quick categorization, no text search |
| `--use-gpu` | Faster* | ✓ | Both | Experimental, may be unstable |

*GPU acceleration for OCR is experimental and may not work reliably on M1 Macs.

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

## Examples

### Example 1: Process your Photos library with Chinese support

```bash
# Process all images with English + Chinese OCR
python image_tagger.py process ~/Pictures --languages en ch_sim

# Search for receipts in English
python image_tagger.py search "receipt"

# Search for receipts in Chinese
python image_tagger.py search "发票"

# Find Chinese ID cards
python image_tagger.py search "身份证"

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
