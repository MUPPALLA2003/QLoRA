QLoRA from Scratch 🧊

A research-grade, from-scratch implementation of QLoRA (Quantized Low-Rank Adaptation) in PyTorch. No peft, no bitsandbytes: the NF4 quantizer, double quantization, low-rank adapters, and weight merging are all written by hand and kept readable.

Validated by fine-tuning BERT on IMDB sentiment: 92.7% test accuracy with the base weights stored in 4-bit, within ~0.6 points of full-precision LoRA.

Show Image Hugging Face

✨ What's inside
Component	Description
🗜️ NF4 quantization	4-bit NormalFloat quantization of frozen base weights, block-wise
🔁 Double quantization	Quantizes the quantization constants to save extra memory
🧩 LoRA adapters	Trainable low-rank A/B matrices on top of the frozen 4-bit layers
📐 rsLoRA scaling	Rank-stabilized scaling (alpha / sqrt(r))
🔀 Merging	Folds adapters back into the base weights, with verified equivalence
🧪 Tests	Unit tests for quantization, adapter layers, and merge correctness
📊 Results

BERT fine-tuned on IMDB sentiment classification.

Model	Test accuracy	Test loss
Frozen baseline (no fine-tuning)	51.18%	0.6915
LoRA (full-precision base)	93.30%	0.2262
QLoRA (NF4 base)	92.72%	0.2715
QLoRA, adapters merged	92.72%	0.2715
Eval accuracy: 92.85%
Final train loss: 0.106
Merge check: merged and unmerged models give the same accuracy (92.72% vs 92.72%), confirming the merge logic.
Training loss

LoRA vs QLoRA training loss

Both runs drop sharply in the first few hundred steps and settle near 0.1.

⚙️ Training configuration
Setting	Value
Base model	BERT
Dataset	IMDB
Quantization	NF4 + double quantization
Compute dtype	fp16
LoRA rank (r)	8
LoRA alpha	8
Scaling	rsLoRA
Learning rate	3e-5
Batch size	16
Max sequence length	512
Epochs	3 (4,689 steps)
📁 Repository structure
QLoRA/
├── configs/          # Experiment configs
├── src/              # Core implementation (quantizer, adapters, merging)
├── training/         # Training and evaluation scripts
├── utils/            # Helpers
├── tests/            # Unit tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
🚀 Getting started
bash
git clone https://github.com/MUPPALLA2003/QLoRA.git
cd QLoRA
pip install -r requirements.txt
Train
bash
# TODO: replace with your actual entry point and config name
python -m training.train --config configs/<your_config>.yaml
Run tests
bash
pytest tests/
🧠 How it works
Quantize. Each frozen linear weight is split into blocks and stored in 4-bit NF4. The per-block scaling constants are themselves quantized (double quantization).
Adapt. A trainable low-rank update ΔW = (alpha / sqrt(r)) · B A is added on top. Only A and B receive gradients.
Forward. Base weights are dequantized on the fly to fp16, then y = W_deq x + ΔW x.
Merge. After training, ΔW is folded into the dequantized weights for adapter-free inference.
🤗 Model weights

Trained adapter and merged weights: KOMAL07/bert-imdb-sentiment-qlora-from-scratch

Companion LoRA project: MUPPALLA2003/LoRA

📚 References
Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs (2023)
Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (2021)
Kalajdzievski, A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (2023)
📝 License

Released under the MIT License.