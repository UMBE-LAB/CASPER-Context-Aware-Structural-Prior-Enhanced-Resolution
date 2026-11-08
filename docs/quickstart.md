# Quick start

Run the example in [`examples/quickstart/`](../examples/quickstart/README.md):

```bash
bash examples/quickstart/run_example.sh
```

It trains a small network on a 64 km crop of the real Montréal data, using the real training script and
the real loss, then scores it on four hours from a month it never saw. It takes about 2 minutes on four
CPU cores and needs about 2 GB of RAM.

The example shows that the installation and the data flow work. It does not reproduce the accuracy of
the paper, which comes from the 626 M-parameter model and 5,902 training hours.

Next steps:

- [input_output.md](input_output.md) describes the data and the output files.
- [theory.md](theory.md) describes the model, the loss and the conventions.
- [reproducibility.md](reproducibility.md) maps each paper result to its script.
