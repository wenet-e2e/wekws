## How to Build?

``` sh
mkdir build && cd build && cmake .. && cmake --build .
```

## How to Use?

Both executables accept an optional final argument for the filterbank window.
Omitting it keeps the original `hamming` features. Use `povey` to match the
default window in `torchaudio.compliance.kaldi.fbank` used by the Python recipes.

```sh
./build/bin/kws_main 40 80 final.onnx test.wav povey
./build/bin/stream_kws_main 40 80 final.onnx povey
```

In the C++ API, set `config.window_type = "povey"` before constructing
`wenet::FeaturePipeline`. Choose the window used when training the model.

To check both windows against reference features without ONNX Runtime or
PortAudio, run from `runtime/onnxruntime`:

```sh
c++ -std=c++17 -pthread -I. frontend/fbank_test.cc frontend/feature_pipeline.cc frontend/fft.cc -o /tmp/wekws_fbank_test
/tmp/wekws_fbank_test
```
