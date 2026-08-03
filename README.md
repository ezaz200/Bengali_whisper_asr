# Bengali_whisper_asr
 Fine-tuned Whisper for Bengali ASR on SLR37
# Bengali Whisper ASR

Fine-tuned OpenAI Whisper-small on SLR37 Bengali
speech dataset. Achieved XX% WER vs baseline 60% WER.

# Results
| Model | WER |
|---|---|
| Whisper-small baseline | ~60% |
| Whisper-small fine-tuned | XX% |

## Dataset
OpenSLR SLR37 — 1000+ Bengali audio clips, 16kHz FLAC

## How to run
pip install -r requirements.txt

Open notebooks/bengali_whisper_asr.ipynb in Colab.

## Tests
The reusable pipeline logic from the notebook lives in `bengali_asr/`
(data pairing/splitting, audio preprocessing and augmentation, label
collation, WER/CER metrics).

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dev]"
    pytest

`pytest` prints a coverage report for `bengali_asr`.

## Tech stack
Python · HuggingFace Transformers · Whisper · PyTorch
Google Colab T4 GPU

## Author
Ezaz  — ECE Student
github.com/ezaz200