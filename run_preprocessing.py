from src.preprocessing import DataPreprocessor
import traceback

print('BEGIN')
processor = DataPreprocessor()
try:
    processor.process()
    print('END')
except Exception as error:
    print('ERROR', error)
    traceback.print_exc()
