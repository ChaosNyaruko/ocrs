#!/usr/bin/env python3
"""
Offline Image Tagger
Automatically tags images with OCR text and categories for easy searching.
"""

import os
import sys
import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import argparse
from datetime import datetime
from PIL import Image
import torch
import clip
import easyocr
from tqdm import tqdm


class ImageTagger:
    def __init__(
        self,
        db_path: str = "image_tags.db",
        languages: Optional[List[str]] = None,
        enable_ocr: bool = True,
        use_gpu: bool = False,
    ):
        """Initialize the image tagger with OCR and CLIP models.

        Args:
            db_path: Path to SQLite database file
            languages: List of language codes for OCR (e.g., ['en', 'ch_sim', 'ch_tra'])
                      Default is ['en', 'ch_sim'] (English + Simplified Chinese)
            enable_ocr: Whether to enable OCR text extraction (default: True)
            use_gpu: Try to use GPU for OCR (experimental for M1/MPS, may be unstable)
        """
        self.db_path = db_path
        self.enable_ocr = enable_ocr
        self.setup_database()

        # Initialize CLIP model for categorization
        print("Loading CLIP model...")
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.clip_model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        print(f"CLIP using device: {self.device}")

        # Initialize EasyOCR reader with multiple languages (only if OCR is enabled)
        if enable_ocr:
            if languages is None:
                languages = ["en", "ch_sim"]  # English + Simplified Chinese by default

            print(f"Loading OCR model for languages: {', '.join(languages)}...")

            # Try GPU if requested (experimental on M1)
            if use_gpu:
                try:
                    print("⚠️  Attempting to use GPU for OCR (experimental on M1)...")
                    self.ocr_reader = easyocr.Reader(languages, gpu=True)
                    print("✓ GPU mode enabled for OCR")
                except Exception as e:
                    print(f"⚠️  GPU mode failed ({e}), falling back to CPU")
                    self.ocr_reader = easyocr.Reader(languages, gpu=False)
                    print("✓ OCR using CPU")
            else:
                self.ocr_reader = easyocr.Reader(languages, gpu=False)
                print("✓ OCR using CPU (use --use-gpu to try GPU acceleration)")
        else:
            print("OCR disabled - will only categorize images")
            self.ocr_reader = None

        # Predefined categories for classification
        self.categories = [
            "cat",
            "dog",
            "animal",
            "pet",
            "person",
            "people",
            "portrait",
            "selfie",
            "landscape",
            "nature",
            "mountains",
            "beach",
            "forest",
            "document",
            "text",
            "screenshot",
            "receipt",
            "invoice",
            "food",
            "meal",
            "restaurant",
            "car",
            "vehicle",
            "transportation",
            "building",
            "architecture",
            "city",
            "indoor",
            "outdoor",
            "art",
            "drawing",
            "painting",
            "meme",
            "comic",
            "chart",
            "graph",
            "diagram",
            "product",
            "shopping",
            "account info",
            "personal document",
            "ID",
            "family",
            "friends",
            "group photo",
            "travel",
            "vacation",
            "night",
            "sunset",
            "sunrise",
        ]

    def setup_database(self):
        """Create SQLite database for storing image metadata."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT UNIQUE NOT NULL,
                file_name TEXT NOT NULL,
                processed_date TEXT NOT NULL,
                ocr_text TEXT,
                categories TEXT,
                file_size INTEGER,
                image_width INTEGER,
                image_height INTEGER
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_file_path ON images(file_path)
        """)

        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
                file_path, file_name, ocr_text, categories
            )
        """)

        conn.commit()
        conn.close()

    def extract_ocr_text(self, image_path: str) -> str:
        """Extract text from image using OCR."""
        if not self.enable_ocr or self.ocr_reader is None:
            return ""

        try:
            result = self.ocr_reader.readtext(image_path, detail=0)
            return " ".join(result)
        except Exception as e:
            print(f"OCR error for {image_path}: {e}")
            return ""

    def categorize_image(self, image_path: str, threshold: float = 0.25) -> List[str]:
        """Categorize image using CLIP model."""
        try:
            image = Image.open(image_path).convert("RGB")
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)

            # Prepare text prompts
            text_prompts = [f"a photo of {category}" for category in self.categories]
            text_inputs = clip.tokenize(text_prompts).to(self.device)

            # Calculate similarity
            with torch.no_grad():
                image_features = self.clip_model.encode_image(image_input)
                text_features = self.clip_model.encode_text(text_inputs)

                # Normalize features
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                # Calculate cosine similarity
                similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

            # Get categories above threshold
            matched_categories = []
            for i, score in enumerate(similarity[0]):
                if score.item() > threshold:
                    matched_categories.append((self.categories[i], score.item()))

            # Sort by score and return top categories
            matched_categories.sort(key=lambda x: x[1], reverse=True)
            return [cat for cat, score in matched_categories[:10]]  # Top 10 categories

        except Exception as e:
            print(f"Categorization error for {image_path}: {e}")
            return []

    def process_image(self, image_path: str) -> Dict:
        """Process a single image: extract OCR text and categorize."""
        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Get file info
        file_size = path.stat().st_size

        # Get image dimensions
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except:
            width, height = 0, 0

        # Extract OCR text (skip if disabled)
        if self.enable_ocr:
            print(f"  Extracting text...")
            ocr_text = self.extract_ocr_text(image_path)
        else:
            ocr_text = ""

        # Categorize image
        print(f"  Categorizing...")
        categories = self.categorize_image(image_path)

        return {
            "file_path": str(path.absolute()),
            "file_name": path.name,
            "processed_date": datetime.now().isoformat(),
            "ocr_text": ocr_text,
            "categories": categories,
            "file_size": file_size,
            "image_width": width,
            "image_height": height,
        }

    def save_to_database(self, metadata: Dict):
        """Save image metadata to database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Insert or replace in main table
        cursor.execute(
            """
            INSERT OR REPLACE INTO images 
            (file_path, file_name, processed_date, ocr_text, categories, 
             file_size, image_width, image_height)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                metadata["file_path"],
                metadata["file_name"],
                metadata["processed_date"],
                metadata["ocr_text"],
                json.dumps(metadata["categories"]),
                metadata["file_size"],
                metadata["image_width"],
                metadata["image_height"],
            ),
        )

        # Update FTS table
        cursor.execute(
            """
            INSERT OR REPLACE INTO images_fts
            (rowid, file_path, file_name, ocr_text, categories)
            SELECT id, file_path, file_name, ocr_text, categories
            FROM images WHERE file_path = ?
        """,
            (metadata["file_path"],),
        )

        conn.commit()
        conn.close()

    def process_directory(self, directory: str, recursive: bool = True):
        """Process all images in a directory."""
        path = Path(directory)

        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        # Find all image files
        image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp"}

        if recursive:
            image_files = [
                f for f in path.rglob("*") if f.suffix.lower() in image_extensions
            ]
        else:
            image_files = [
                f for f in path.glob("*") if f.suffix.lower() in image_extensions
            ]

        print(f"Found {len(image_files)} images to process\n")

        # Process each image
        for image_file in tqdm(image_files, desc="Processing images"):
            try:
                print(f"\nProcessing: {image_file.name}")
                metadata = self.process_image(str(image_file))
                self.save_to_database(metadata)

                # Print results
                if metadata["ocr_text"]:
                    print(f"  OCR: {metadata['ocr_text'][:100]}...")
                if metadata["categories"]:
                    print(f"  Categories: {', '.join(metadata['categories'][:5])}")

            except Exception as e:
                print(f"Error processing {image_file}: {e}")
                continue

    def search(self, query: str, limit: int = 20) -> List[Dict]:
        """Search images by text query."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Full-text search
        cursor.execute(
            """
            SELECT i.file_path, i.file_name, i.ocr_text, i.categories,
                   i.image_width, i.image_height, i.processed_date
            FROM images i
            JOIN images_fts fts ON i.id = fts.rowid
            WHERE images_fts MATCH ?
            LIMIT ?
        """,
            (query, limit),
        )

        results = []
        for row in cursor.fetchall():
            results.append(
                {
                    "file_path": row[0],
                    "file_name": row[1],
                    "ocr_text": row[2],
                    "categories": json.loads(row[3]) if row[3] else [],
                    "image_width": row[4],
                    "image_height": row[5],
                    "processed_date": row[6],
                }
            )

        conn.close()
        return results

    def search_by_category(self, category: str, limit: int = 20) -> List[Dict]:
        """Search images by category."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT file_path, file_name, ocr_text, categories,
                   image_width, image_height, processed_date
            FROM images
            WHERE categories LIKE ?
            LIMIT ?
        """,
            (f"%{category}%", limit),
        )

        results = []
        for row in cursor.fetchall():
            results.append(
                {
                    "file_path": row[0],
                    "file_name": row[1],
                    "ocr_text": row[2],
                    "categories": json.loads(row[3]) if row[3] else [],
                    "image_width": row[4],
                    "image_height": row[5],
                    "processed_date": row[6],
                }
            )

        conn.close()
        return results

    def get_stats(self) -> Dict:
        """Get database statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM images")
        total_images = cursor.fetchone()[0]

        cursor.execute('SELECT COUNT(*) FROM images WHERE ocr_text != ""')
        images_with_text = cursor.fetchone()[0]

        conn.close()

        return {"total_images": total_images, "images_with_text": images_with_text}

    def get_all_tags(self) -> Dict[str, int]:
        """Get all unique tags/categories with their counts."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            'SELECT categories FROM images WHERE categories IS NOT NULL AND categories != ""'
        )

        tag_counts = {}
        for row in cursor.fetchall():
            try:
                categories = json.loads(row[0])
                for category in categories:
                    tag_counts[category] = tag_counts.get(category, 0) + 1
            except:
                continue

        conn.close()

        # Sort by count (descending)
        return dict(sorted(tag_counts.items(), key=lambda x: x[1], reverse=True))

    def get_sample_ocr_text(self, limit: int = 50) -> List[str]:
        """Get sample OCR text snippets for word cloud or analysis."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT DISTINCT ocr_text 
            FROM images 
            WHERE ocr_text IS NOT NULL AND ocr_text != ""
            LIMIT ?
        """,
            (limit,),
        )

        texts = [row[0] for row in cursor.fetchall()]
        conn.close()

        return texts


def main():
    parser = argparse.ArgumentParser(
        description="Offline Image Tagger - Tag images with OCR and categories"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Process command
    process_parser = subparsers.add_parser(
        "process", help="Process images in a directory"
    )
    process_parser.add_argument("directory", help="Directory containing images")
    process_parser.add_argument(
        "--no-recursive", action="store_true", help="Do not process subdirectories"
    )
    process_parser.add_argument(
        "--db", default="image_tags.db", help="Database file path"
    )
    process_parser.add_argument(
        "--languages",
        nargs="+",
        default=["en", "ch_sim"],
        help="OCR language codes (e.g., en ch_sim ch_tra ja ko). Default: en ch_sim",
    )
    process_parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip OCR text extraction (faster, only categorize images)",
    )
    process_parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Try to use GPU for OCR (experimental on M1, may be unstable but faster)",
    )

    # Search command
    search_parser = subparsers.add_parser("search", help="Search processed images")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument(
        "--limit", type=int, default=20, help="Maximum number of results"
    )
    search_parser.add_argument(
        "--db", default="image_tags.db", help="Database file path"
    )

    # Category search command
    category_parser = subparsers.add_parser("category", help="Search by category")
    category_parser.add_argument("category", help="Category name")
    category_parser.add_argument(
        "--limit", type=int, default=20, help="Maximum number of results"
    )
    category_parser.add_argument(
        "--db", default="image_tags.db", help="Database file path"
    )

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show database statistics")
    stats_parser.add_argument(
        "--db", default="image_tags.db", help="Database file path"
    )

    # Tags command
    tags_parser = subparsers.add_parser(
        "tags", help="List all available tags/categories"
    )
    tags_parser.add_argument("--db", default="image_tags.db", help="Database file path")
    tags_parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum number of images for a tag to be shown",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Initialize tagger with languages if provided
    if args.command == "process":
        tagger = ImageTagger(
            db_path=args.db,
            languages=args.languages if not args.no_ocr else None,
            enable_ocr=not args.no_ocr,
            use_gpu=args.use_gpu if not args.no_ocr else False,
        )
    else:
        tagger = ImageTagger(db_path=args.db)

    if args.command == "process":
        tagger.process_directory(args.directory, recursive=not args.no_recursive)
        print("\n✓ Processing complete!")

    elif args.command == "search":
        results = tagger.search(args.query, args.limit)
        print(f"\nFound {len(results)} results:\n")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['file_name']}")
            print(f"   Path: {result['file_path']}")
            if result["ocr_text"]:
                print(f"   Text: {result['ocr_text'][:100]}...")
            if result["categories"]:
                print(f"   Categories: {', '.join(result['categories'][:5])}")
            print()

    elif args.command == "category":
        results = tagger.search_by_category(args.category, args.limit)
        print(f"\nFound {len(results)} images with category '{args.category}':\n")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['file_name']}")
            print(f"   Path: {result['file_path']}")
            if result["categories"]:
                print(f"   Categories: {', '.join(result['categories'][:5])}")
            print()

    elif args.command == "stats":
        stats = tagger.get_stats()
        print("\nDatabase Statistics:")
        print(f"  Total images: {stats['total_images']}")
        print(f"  Images with text: {stats['images_with_text']}")

    elif args.command == "tags":
        tags = tagger.get_all_tags()

        if not tags:
            print("\nNo tags found. Process some images first!")
            return

        # Filter by minimum count
        filtered_tags = {
            tag: count for tag, count in tags.items() if count >= args.min_count
        }

        print(f"\nFound {len(filtered_tags)} unique tags/categories:")
        print(f"{'Tag':<30} {'Count':>10}")
        print("-" * 42)

        for tag, count in filtered_tags.items():
            print(f"{tag:<30} {count:>10}")

        print(f"\nTotal images tagged: {sum(filtered_tags.values())}")
        print(
            f"\nUse 'python image_tagger.py category <tag>' to search by a specific tag"
        )


if __name__ == "__main__":
    main()
