# Watching an RNN Forget: Vanishing Gradient and Slow Speed

A CPU-only PyTorch mini-project demonstrating two limitations of recurrent neural networks using random synthetic sequences.

## Open in Google Colab
[Run the notebook in Colab](https://colab.research.google.com/drive/1T3qrHtN-aZtav2_BQaP-7KxM_GPA-cJL?usp=sharing)

## Experiments
1. **Gradient flow:** compare the gradient norm at the first input timestep when the loss is computed from the final output of a vanilla RNN and an LSTM. Sequence lengths: 10, 50, 100, 200, 400.
2. **Forward-pass latency:** measure CPU forward-pass time for both models at each sequence length.

Configuration: batch size 8, input size 16, hidden size 32. The notebook uses random synthetic tensors; no external dataset is needed.

## Run locally
```bash
pip install -r requirements.txt
jupyter notebook Watching_an_RNN_Forget.ipynb
```

Run all cells from top to bottom. The notebook saves:
- `experiment_A_gradient_vanishing.png`
- `experiment_B_forward_time.png`
- `gradient_results.csv`
- `timing_results.csv`

## Key concepts
- Vanishing gradients can weaken learning signals over long temporal distances.
- Earlier information may be forgotten or overwritten in recurrent hidden states.
- Recurrent computation has a sequential dependency across time steps, limiting parallelism.
- A fixed-size hidden state can become an information bottleneck.

LSTMs use gates and a cell state to mitigate some long-range gradient and memory problems, but they do not eliminate all limitations. Attention allows sequence positions to directly access relevant other positions and became a key component of Transformer architectures.

## Interpretation note
Gradient and timing measurements depend on initialization, random inputs, and runtime hardware. Treat the plots as empirical demonstrations, not universal guarantees of a perfectly monotonic curve or fixed speed ratio.
