"""
Main execution script for stock price prediction with model training
"""
import os
import sys
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    """Main execution function with model training"""

    print("🚀 STOCK PRICE PREDICTION PIPELINE WITH MODEL TRAINING")
    print("=" * 80)

    # Import modules (with error handling)
    try:
        from data_fetcher import StockDataFetcher
        from data_processor import DataProcessor
        from model_preparator import create_model_datasets
        from model_trainer import train_models_for_all_tasks
        from model_evaluator import evaluate_all_models
        from config import OUTPUT_DIR
        print("✅ All modules imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all required files are in the same directory")
        return

    # Optional imports (don't fail if missing)
    try:
        from visualizer import StockVisualizer
        visualizer = StockVisualizer()
        has_visualizer = True
        print("✅ Visualizer loaded")
    except ImportError:
        print("⚠️ Visualizer not available (optional)")
        has_visualizer = False

    # Select stock symbol
    symbol = "RELIANCE.NS"  # You can change this

    print(f"\n📊 Processing {symbol}")
    print("=" * 60)

    try:
        # Step 1: Initialize components
        fetcher = StockDataFetcher()
        processor = DataProcessor()

        # Step 2: Fetch raw data
        print("\n🔄 STEP 1: FETCHING DATA")
        print("-" * 40)

        raw_data = fetcher.fetch_stock_data(symbol, period="2y")

        if raw_data is None:
            print("❌ Failed to fetch data. Please check:")
            print("  • Internet connection")
            print("  • Stock symbol is correct")
            print("  • yfinance is installed: pip install yfinance")
            return

        print(f"✅ Successfully fetched {len(raw_data)} days of data")

        # Step 3: Process data
        print("\n🔄 STEP 2: PROCESSING DATA")
        print("-" * 40)

        clean_data, feature_groups = processor.process_stock_data(raw_data)

        if clean_data is None:
            print("❌ Failed to process data")
            return

        print(f"✅ Successfully processed data: {clean_data.shape}")

        # Step 4: Create visualizations (optional)
        if has_visualizer:
            print("\n🔄 STEP 3: CREATING VISUALIZATIONS")
            print("-" * 40)
            try:
                print("📊 Creating technical analysis charts...")
                visualizer.plot_enhanced_analysis(clean_data.tail(252), symbol)
                print("✅ Visualizations created")
            except Exception as e:
                print(f"⚠️ Visualization failed: {e}")

        # Step 5: Prepare model data
        print("\n🔄 STEP 4: MODEL DATA PREPARATION")
        print("-" * 40)

        datasets = create_model_datasets(clean_data, symbol)

        if not datasets:
            print("❌ Failed to create datasets")
            return

        print(f"✅ Created {len(datasets)} datasets for different prediction tasks")

        # Step 6: Train models
        print("\n🔄 STEP 5: MODEL TRAINING")
        print("-" * 40)

        training_results = train_models_for_all_tasks(datasets, symbol)

        if not training_results or not training_results.get('results'):
            print("❌ Model training failed")
            return

        print("✅ Model training completed")

        # Step 7: Evaluate models
        print("\n🔄 STEP 6: MODEL EVALUATION")
        print("-" * 40)

        try:
            evaluation_results = evaluate_all_models(training_results, datasets, symbol)
            print("✅ Model evaluation completed")
        except Exception as e:
            print(f"⚠️ Model evaluation failed: {e}")
            print("This is not critical - models are still trained and saved")

        # Step 8: Backtesting (optional)
        print("\n🔄 STEP 7: BACKTESTING (OPTIONAL)")
        print("-" * 40)

        try:
            from backtest_runner import run_complete_backtest
            print("🤖 Running AI trading backtest...")

            runner, results = run_complete_backtest(symbol, "next_day_return")

            if results is not None:
                print("✅ Backtesting completed successfully!")
                print(f"📊 Check 'output' folder for detailed results")
            else:
                print("⚠️ Backtesting failed - but models are still available")

        except ImportError:
            print("⚠️ Backtesting not available (backtest_runner.py missing)")
        except Exception as e:
            print(f"⚠️ Backtesting failed: {e}")

        # Step 9: Save results and summary
        print("\n🔄 STEP 8: SAVING RESULTS")
        print("-" * 40)

        try:
            # Save processed data
            output_filename = f"{symbol.replace('.NS', '')}_processed_data.csv"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            clean_data.to_csv(output_path)
            print(f"💾 Processed data saved: {output_path}")

            # Save model summaries if available
            if training_results.get('summaries'):
                for target_type, summary in training_results['summaries'].items():
                    if summary is not None:
                        summary_filename = f"{symbol.replace('.NS', '')}_{target_type}_model_summary.csv"
                        summary_path = os.path.join(OUTPUT_DIR, summary_filename)
                        summary.to_csv(summary_path, index=False)
                        print(f"💾 Model summary saved: {summary_path}")

        except Exception as e:
            print(f"⚠️ Error saving results: {e}")

        # Final summary
        print(f"\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"📁 Output directory: {OUTPUT_DIR}")
        print(f"📊 Processed data shape: {clean_data.shape}")
        print(f"🎯 Prediction tasks: {list(datasets.keys())}")

        # Count trained models
        total_models = 0
        for target_type, target_results in training_results.get('results', {}).items():
            total_models += len(target_results)

        print(f"🤖 Total models trained: {total_models}")

        # Show model files created
        print(f"\n📂 Model files created:")
        symbol_clean = symbol.replace('.NS', '').replace('.BO', '').lower()
        model_files = [f for f in os.listdir(OUTPUT_DIR) if f.startswith(symbol_clean) and 'model.joblib' in f]
        for file in model_files[:5]:  # Show first 5
            print(f"  • {file}")
        if len(model_files) > 5:
            print(f"  • ... and {len(model_files) - 5} more")

        print(f"\n🎯 WHAT'S NEXT?")
        print("-" * 40)
        print("1. 🌐 Run web interface: streamlit run web_app.py")
        print("2. 🔮 Get live predictions: python predictor.py")
        print("3. 📊 Check output folder for charts and data")
        print("4. 🔄 Try different stocks by changing the symbol")

        return True

    except KeyboardInterrupt:
        print("\n⏸️ Pipeline interrupted by user")
        return False

    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        print("\n🔧 TROUBLESHOOTING TIPS:")
        print("1. Check if all required packages are installed")
        print("2. Ensure you have internet connection for data fetching")
        print("3. Verify all .py files are in the same directory")
        print("4. Try running individual components first")

        # Print full traceback for debugging
        import traceback
        print(f"\n📋 Full error details:")
        traceback.print_exc()
        return False


def check_requirements():
    """Check if required packages are installed - FIXED VERSION"""
    # Package name mapping: install_name -> import_name
    required_packages = {
        'yfinance': 'yfinance',
        'pandas': 'pandas',
        'numpy': 'numpy',
        'scikit-learn': 'sklearn',  # This is the fix!
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'xgboost': 'xgboost',
        'lightgbm': 'lightgbm',
        'joblib': 'joblib'
    }

    missing_packages = []
    working_packages = []

    for install_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            working_packages.append(install_name)
            print(f"✅ {install_name}")
        except ImportError:
            missing_packages.append(install_name)
            print(f"❌ {install_name}")

    if missing_packages:
        print(f"\n❌ Missing required packages:")
        for package in missing_packages:
            print(f"  • {package}")
        print(f"\n📦 Install missing packages:")
        print(f"pip install {' '.join(missing_packages)}")
        return False

    print(f"\n✅ All {len(working_packages)} required packages are installed!")
    return True

def quick_test():
    """Quick test to verify setup"""
    print("🧪 QUICK SETUP TEST")
    print("=" * 30)

    # Test data fetching
    try:
        from data_fetcher import StockDataFetcher
        fetcher = StockDataFetcher()
        test_data = fetcher.fetch_stock_data("RELIANCE.NS", period="5d")
        if test_data is not None:
            print("✅ Data fetching works")
        else:
            print("❌ Data fetching failed")
            return False
    except Exception as e:
        print(f"❌ Data fetching error: {e}")
        return False

    # Test data processing
    try:
        from data_processor import DataProcessor
        processor = DataProcessor()
        clean_data, _ = processor.process_stock_data(test_data)
        if clean_data is not None:
            print("✅ Data processing works")
        else:
            print("❌ Data processing failed")
            return False
    except Exception as e:
        print(f"❌ Data processing error: {e}")
        return False

    print("✅ All basic components working!")
    return True

if __name__ == "__main__":
    print("🚀 STOCK PRICE PREDICTION SYSTEM")
    print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Check requirements
    if not check_requirements():
        exit(1)

    # Quick test
    if not quick_test():
        print("\n❌ Setup test failed. Please fix issues before running full pipeline.")
        exit(1)

    # Run main pipeline
    print("\n" + "="*60)
    success = main()

    if success:
        print(f"\n🎉 SUCCESS! Pipeline completed at {datetime.now().strftime('%H:%M:%S')}")
    else:
        print(f"\n💥 FAILED! Pipeline failed at {datetime.now().strftime('%H:%M:%S')}")