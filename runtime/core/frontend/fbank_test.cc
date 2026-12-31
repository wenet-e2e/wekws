// Copyright 2026 The WeKWS Authors
// Licensed under the Apache License, Version 2.0.

#include <cmath>
#include <cstdint>
#include <iterator>
#include <vector>

#include "frontend/feature_pipeline.h"
#include "utils/log.h"

namespace {

// torchaudio.compliance.kaldi.fbank on the PCM below, with num_mel_bins=8,
// sample_frequency=16000, dither=0, and window_type="hamming" or "povey".
const float kHamming[2][8] = {{10.060082f, 10.513206f, 11.228368f, 13.137561f,
                               16.603016f, 15.485280f, 19.452578f, 18.775585f},
                              {10.031855f, 10.482320f, 11.183323f, 13.101640f,
                               16.605661f, 15.478703f, 19.452482f, 18.776363f}};
const float kPovey[2][8] = {{10.047390f, 10.492664f, 11.223825f, 13.144779f,
                             16.615421f, 15.496975f, 19.465292f, 18.788034f},
                            {10.019715f, 10.477740f, 11.193491f, 13.121328f,
                             16.618097f, 15.487668f, 19.465153f, 18.789101f}};

void CheckFrames(const wenet::FeaturePipelineConfig& config,
                 const float (&expected)[2][8]) {
  wenet::FeaturePipeline frontend(config);
  std::vector<int16_t> pcm(560);
  for (int i = 0; i < 560; ++i) {
    pcm[i] = (73 * i + 17) % 257 - 128;
  }
  // Split inside the first 25 ms frame. The two frames overlap by 240 samples.
  frontend.AcceptWaveform(std::vector<int16_t>(pcm.begin(), pcm.begin() + 317));
  frontend.AcceptWaveform(std::vector<int16_t>(pcm.begin() + 317, pcm.end()));
  frontend.set_input_finished();
  CHECK(frontend.num_frames() == static_cast<int>(std::size(expected)));
  for (const auto& reference : expected) {
    std::vector<float> frame;
    CHECK(frontend.ReadOne(&frame));
    CHECK(frame.size() == std::size(reference));
    for (size_t i = 0; i < frame.size(); ++i) {
      CHECK(std::abs(frame[i] - reference[i]) < 1e-4f);
    }
  }
}

}  // namespace

int main() {
  wenet::FeaturePipelineConfig config(8, 16000);
  CheckFrames(config, kHamming);
  config.window_type = "povey";
  CheckFrames(config, kPovey);
  return 0;
}
