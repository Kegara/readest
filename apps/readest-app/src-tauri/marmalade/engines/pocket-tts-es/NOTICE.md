# pocket-tts-es

A Pocket TTS language download for Marmalade TTS (https://github.com/maxwhipw/marmalade-tts-android).

- Model weights (`spanish`): "Pocket TTS" by Kyutai (https://huggingface.co/kyutai/pocket-tts). Licence: CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/). Converted to ONNX by Marmalade; parts are
  quantized to 8-bit integers. Kyutai's Pocket TTS code is MIT.
- `speaker_proj.npy`: this model's speaker projection (the last layer of its Mimi encoder), a
  part of the same weights.

This download contains no voice recordings and no voice embeddings. The app carries its
voices; their speakers, credits, licences and sources are listed at
https://github.com/maxwhipw/marmalade-tts-android/blob/main/LICENSES/pocket-voices.md.
