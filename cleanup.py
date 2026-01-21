#!/usr/bin/env python3
"""
Minimal cleanup script for Project Argus

Removes generated files: models, training plots, cache files, etc.
"""

import os
import shutil
import argparse
from pathlib import Path


def cleanup_models(confirm=True):
    """Remove all model files."""
    models_dir = Path("models")
    if not models_dir.exists():
        print("✓ No models directory found")
        return
    
    model_files = list(models_dir.glob("*.pt"))
    if not model_files:
        print("✓ No model files found")
        return
    
    print(f"Found {len(model_files)} model file(s)")
    if confirm:
        response = input("Delete all model files? (y/N): ")
        if response.lower() != 'y':
            print("✗ Cancelled")
            return
    
    for model_file in model_files:
        model_file.unlink()
    print(f"✓ Deleted {len(model_files)} model file(s)")


def cleanup_training_plots(confirm=True):
    """Remove training result plots."""
    # Check results directory
    results_dir = Path("results")
    plot_files = []
    
    if results_dir.exists():
        plot_files.extend(results_dir.glob("*.png"))
    
    # Also check root directory for any remaining plots
    patterns = [
        "*_training_results.png",
        "*_results.png"
    ]
    
    for pattern in patterns:
        for file in Path(".").glob(pattern):
            if file.name.startswith("."):
                continue
            # Only add if it's actually a file (not a directory)
            if file.is_file():
                plot_files.append(file)
    
    if not plot_files:
        print("✓ No plot files found")
        return
    
    print(f"Found {len(plot_files)} plot file(s)")
    if confirm:
        response = input("Delete training plots? (y/N): ")
        if response.lower() != 'y':
            print("✗ Cancelled")
            return
    
    deleted_count = 0
    for plot_file in plot_files:
        if plot_file.exists():
            plot_file.unlink()
            deleted_count += 1
    
    print(f"✓ Deleted {deleted_count} plot file(s)")


def cleanup_cache(confirm=True):
    """Remove Python cache files."""
    cache_dirs = []
    cache_files = []
    
    # Find __pycache__ directories
    for pycache in Path(".").rglob("__pycache__"):
        cache_dirs.append(pycache)
    
    # Find .pyc files (but exclude those inside __pycache__ directories)
    # since they'll be deleted when we remove the directories
    pycache_paths = {str(p) for p in cache_dirs}
    for pyc in Path(".").rglob("*.pyc"):
        # Check if this .pyc file is inside a __pycache__ directory
        is_inside_pycache = any(str(pyc.parent) == str(pycache) or str(pycache) in str(pyc.parent) 
                               for pycache in cache_dirs)
        if not is_inside_pycache:
            cache_files.append(pyc)
    
    if not cache_dirs and not cache_files:
        print("✓ No cache files found")
        return
    
    if confirm:
        response = input(f"Delete {len(cache_dirs)} cache dir(s) and {len(cache_files)} cache file(s)? (y/N): ")
        if response.lower() != 'y':
            print("✗ Cancelled")
            return
    
    # Delete directories first (this will also delete .pyc files inside them)
    for cache_dir in cache_dirs:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
    
    # Then delete any remaining .pyc files (shouldn't be any, but just in case)
    deleted_files = 0
    for cache_file in cache_files:
        if cache_file.exists():
            cache_file.unlink()
            deleted_files += 1
    
    total_deleted = len(cache_dirs) + deleted_files
    print(f"✓ Deleted {len(cache_dirs)} cache directory/ies and {deleted_files} cache file(s)")


def cleanup_experiments(confirm=True):
    """Remove experiment result files."""
    exp_dir = Path("experiments")
    if not exp_dir.exists():
        print("✓ No experiments directory found")
        return
    
    csv_files = list(exp_dir.glob("*.csv"))
    if not csv_files:
        print("✓ No experiment CSV files found")
        return
    
    print(f"Found {len(csv_files)} CSV file(s)")
    if confirm:
        response = input("Delete experiment CSV files? (y/N): ")
        if response.lower() != 'y':
            print("✗ Cancelled")
            return
    
    for csv_file in csv_files:
        csv_file.unlink()
    print(f"✓ Deleted {len(csv_files)} CSV file(s)")


def cleanup_latex(confirm=True):
    """Remove LaTeX build files."""
    paper_dir = Path("paper")
    if not paper_dir.exists():
        print("✓ No paper directory found")
        return
    
    latex_extensions = [".aux", ".log", ".out", ".synctex.gz", ".fdb_latexmk", ".fls"]
    latex_files = []
    
    for ext in latex_extensions:
        latex_files.extend(paper_dir.glob(f"*{ext}"))
    
    if not latex_files:
        print("✓ No LaTeX build files found")
        return
    
    print(f"Found {len(latex_files)} LaTeX build file(s)")
    if confirm:
        response = input("Delete LaTeX build files? (y/N): ")
        if response.lower() != 'y':
            print("✗ Cancelled")
            return
    
    for latex_file in latex_files:
        latex_file.unlink()
    print(f"✓ Deleted {len(latex_files)} LaTeX build file(s)")


def cleanup_all(confirm=True):
    """Clean up everything."""
    print("🧹 Starting full cleanup...\n")
    cleanup_models(confirm=confirm)
    cleanup_training_plots(confirm=confirm)
    cleanup_experiments(confirm=confirm)
    cleanup_cache(confirm=confirm)
    cleanup_latex(confirm=confirm)
    print("\n✅ Cleanup complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Clean up generated files in Project Argus",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cleanup.py --all              # Clean everything (with confirmation)
  python cleanup.py --all --yes        # Clean everything (no confirmation)
  python cleanup.py --models           # Clean only model files
  python cleanup.py --plots            # Clean only training plots
  python cleanup.py --cache            # Clean only cache files
        """
    )
    
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Clean everything"
    )
    parser.add_argument(
        "--models", "-m",
        action="store_true",
        help="Clean model files"
    )
    parser.add_argument(
        "--plots", "-p",
        action="store_true",
        help="Clean training plot files"
    )
    parser.add_argument(
        "--cache", "-c",
        action="store_true",
        help="Clean cache files"
    )
    parser.add_argument(
        "--experiments", "-e",
        action="store_true",
        help="Clean experiment CSV files"
    )
    parser.add_argument(
        "--latex", "-l",
        action="store_true",
        help="Clean LaTeX build files"
    )
    parser.add_argument(
        "--yes", "-y",
        action="store_true",
        help="Skip confirmation prompts"
    )
    
    args = parser.parse_args()
    
    # If no specific option, show help
    if not any([args.all, args.models, args.plots, args.cache, args.experiments, args.latex]):
        parser.print_help()
        return
    
    confirm = not args.yes
    
    print("🧹 Project Argus Cleanup Script\n")
    
    if args.all:
        cleanup_all(confirm=confirm)
    else:
        if args.models:
            cleanup_models(confirm=confirm)
        if args.plots:
            cleanup_training_plots(confirm=confirm)
        if args.cache:
            cleanup_cache(confirm=confirm)
        if args.experiments:
            cleanup_experiments(confirm=confirm)
        if args.latex:
            cleanup_latex(confirm=confirm)
        
        print("\n✅ Cleanup complete!")


if __name__ == "__main__":
    main()

