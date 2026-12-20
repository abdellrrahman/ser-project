"""Demo: record from the mic or upload a wav, see the predicted emotion and the probability of each one.

Usage (from the project folder):
    python -m app.demo
Needs outputs/checkpoints/wavlm_crema_best.pt (train it first, see README.md).
"""
import gradio as gr
import numpy as np
import soundfile as sf
import torch

from src import config
from src.wavlm import WavLMHead, wave_to_features

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MIN_SECONDS = 0.5

ckpt = torch.load(config.CHECKPOINT_DIR / "wavlm_crema_best.pt", map_location=DEVICE, weights_only=False)
head = WavLMHead()
head.load_state_dict(ckpt["model"])
head.to(DEVICE).eval()


def predict(audio):
    """audio is (sample_rate, samples) from Gradio. Returns {emotion: probability}."""
    if audio is None:
        raise gr.Error("Record or upload a clip first.")
    sr, y = audio
    y = np.asarray(y)
    if y.ndim == 2:  # stereo to mono
        y = y.mean(1)
    y = y.astype(np.float32) / (32768.0 if np.issubdtype(audio[1].dtype, np.integer) else 1.0)
    if len(y) < MIN_SECONDS * sr:
        raise gr.Error(f"Clip is shorter than {MIN_SECONDS} s. Speak a full sentence.")
    feats = torch.from_numpy(wave_to_features(y, sr, DEVICE))[None].to(DEVICE)
    with torch.inference_mode():
        probs = head(feats).softmax(1)[0].cpu().numpy()
    # Keep the last input so a bad prediction can be checked later (.tmp/ is not in git).
    config.ROOT.joinpath(".tmp").mkdir(exist_ok=True)
    sf.write(config.ROOT / ".tmp" / "last_input.wav", y, sr)
    print(f"input: {sr} Hz, {len(y) / sr:.1f} s, peak {np.abs(y).max():.2f}, top: "
          + ", ".join(f"{config.EMOTIONS[i]} {probs[i]:.2f}" for i in np.argsort(probs)[::-1][:3]))
    return {e: float(p) for e, p in zip(config.EMOTIONS, probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(sources=["microphone", "upload"], type="numpy", label="Your voice (2 to 5 seconds)"),
    outputs=gr.Label(num_top_classes=config.NUM_CLASSES, label="Predicted emotion"),
    title="Speech Emotion Recognition",
    description="Frozen WavLM Large + our own classifier, trained on RAVDESS and CREMA-D (acted speech). "
                "Speak with clear, exaggerated emotion: the training clips are acted.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
