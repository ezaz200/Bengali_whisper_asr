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

Open Bengali_Whispers.ipynb in Colab.

## Security notes
- Dependencies are version-bounded in `requirements.txt`; the Colab install cell uses the same bounds.
- Model/processor downloads use `trust_remote_code=False` and `use_safetensors=True`, and read a
  `MODEL_REVISION` constant — set it to a commit SHA to pin the exact weights you audited.
- Never hardcode an `HF_TOKEN` in the notebook; use Colab Secrets (`google.colab.userdata`).
- Uploaded audio in the inference cell is checked for extension, size, and duration before decoding.

## Tech stack
Python · HuggingFace Transformers · Whisper · PyTorch
Google Colab T4 GPU

## Author
Ezaz  — ECE Student
github.com/ezaz200