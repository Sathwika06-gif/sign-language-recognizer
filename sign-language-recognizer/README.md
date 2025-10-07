Sign Language Recognizer

1. Download ASL dataset and place in data/asl_alphabet/<A-Z> folders.
2. pip install -r requirements.txt
3. python train.py   # trains and saves models/
4. python predict.py  # run webcam predictor (press 'q' to quit)

Notes:
- Training on CPU will be slow. Use GPU if available.
- You can reduce IMG_SIZE and EPOCHS for quicker runs.
