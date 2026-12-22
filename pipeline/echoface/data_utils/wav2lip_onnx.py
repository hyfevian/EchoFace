"""Wav2Lip ONNX 音频特征提取器 (batch=16 优化)

自包含 mel 计算 + ONNX Runtime 推理，不依赖外部 audio.py/hparams.py。
支持 GPU/CPU，默认 batch=16（性价比最优 sweet spot）。

用法:
    # 命令行
    python wav2lip_onnx.py --wav path/to/audio.wav --out path/to/output.npy

    # 代码内调用
    from wav2lip_onnx import extract_wav2lip_features
    feats = extract_wav2lip_features("audio.wav", onnx_path="...")
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Optional

import numpy as np

# --------------- mel 参数 (与 wav2lip256 对齐) ---------------
SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 800
HOP_LENGTH = 200
WIN_LENGTH = 800
FMIN = 55
FMAX = 7600
PREEMPHASIS = 0.97
MAX_ABS_VALUE = 4.0
MIN_LEVEL_DB = -100
REF_LEVEL_DB = 20
MEL_STEP_SIZE = 16  # ONNX encoder 每帧窗口大小 (syncnet_T=5 -> 1+5-1=5帧用16mel)
DEFAULT_BATCH = 16


def _default_onnx_path() -> str:
    """返回默认 ONNX 模型路径（EchoFace 环境变量 / 项目内置 assets）。"""
    env = os.environ.get("ECHOFACE_WAV2LIP_ONNX", "").strip()
    if env and os.path.exists(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        # EchoFace/pipeline/echoface/data_utils -> EchoFace/assets/model_a_general.onnx
        os.path.join(here, "..", "..", "..", "assets", "model_a_general.onnx"),
        os.path.join(here, "..", "model_a_general.onnx"),
        os.path.join(here, "..", "..", "..", "..", "wav2lip256", "weights", "wav2lip", "model_a_general.onnx"),
    ]
    for c in candidates:
        p = os.path.normpath(c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "找不到 model_a_general.onnx，请放到 EchoFace/assets/ 或通过 --onnx_path 指定"
    )


# --------------- mel 计算 (自包含，不依赖外部 audio.py) ---------------

def _preemphasis(wav: np.ndarray, coeff: float = PREEMPHASIS) -> np.ndarray:
    return np.append(wav[0], wav[1:] - coeff * wav[:-1])


def _melspectrogram(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """计算 mel spectrogram，输出 shape (n_mels, T)。"""
    import librosa

    wav = _preemphasis(wav)
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=1.0,
    )
    # 转 dB
    mel = np.maximum(mel, 1e-5)
    mel = 20 * np.log10(mel)
    mel = mel - REF_LEVEL_DB
    # 归一化到 [-MAX_ABS_VALUE, MAX_ABS_VALUE]
    mel = (2 * MAX_ABS_VALUE) * ((mel - MIN_LEVEL_DB) / (-MIN_LEVEL_DB)) - MAX_ABS_VALUE
    mel = np.clip(mel, -MAX_ABS_VALUE, MAX_ABS_VALUE)
    return mel.astype(np.float32)  # (80, T)


# --------------- ONNX 推理 ---------------

class Wav2LipEncoder:
    """封装 ONNX Runtime 会话，支持 batch 推理。"""

    def __init__(self, onnx_path: Optional[str] = None, providers: Optional[list] = None):
        import onnxruntime as ort

        self.onnx_path = onnx_path or _default_onnx_path()
        if providers is None:
            # 优先 CUDA，回退 CPU
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
        self.providers = providers

        self.sess = ort.InferenceSession(self.onnx_path, providers=self.providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

        # 预热
        dummy = np.zeros((1, N_MELS, MEL_STEP_SIZE), dtype=np.float32)
        for _ in range(3):
            self.sess.run(None, {self.input_name: dummy})

    def encode(self, mel_frames: np.ndarray, batch_size: int = DEFAULT_BATCH) -> np.ndarray:
        """
        参数:
            mel_frames: np.ndarray, shape (T, 80, 16) 或 (T, 16, 80)
            batch_size: 推理 batch，默认 16
        返回:
            np.ndarray, shape (T, 512)
        """
        n = mel_frames.shape[0]
        outputs = []
        for i in range(0, n, batch_size):
            batch = mel_frames[i : i + batch_size]
            out = self.sess.run(None, {self.input_name: batch})[0]
            # out shape: (B, 512, 1, 1) -> (B, 512)
            out = out.reshape(batch.shape[0], 512)
            outputs.append(out)
        return np.concatenate(outputs, axis=0).astype(np.float32)


# --------------- 主提取函数 ---------------

def extract_wav2lip_features(
    wav_path: str,
    out_path: Optional[str] = None,
    onnx_path: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH,
    sr: int = SAMPLE_RATE,
    fps: float = 25.0,
) -> np.ndarray:
    """
    从 wav 文件提取 wav2lip 512 维音频特征。

    参数:
        wav_path:   输入 wav 路径 (会被重采样到 16kHz)
        out_path:   可选，保存 .npy 路径
        onnx_path:  可选，ONNX 模型路径
        batch_size: ONNX 推理 batch，默认 16
        sr:         目标采样率
        fps:        视频帧率 (默认 25)，用于确定每帧 mel 步长
    返回:
        np.ndarray, shape (N_video_frames, 512)
    """
    import librosa

    # 1. 加载音频
    wav, file_sr = librosa.load(wav_path, sr=sr, mono=True)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)

    # 2. 计算 mel spectrogram
    mel = _melspectrogram(wav, sr=sr)  # (80, T_mel)
    # 若音频极短不足 MEL_STEP_SIZE，右侧补齐避免切窗尺寸不足 16
    if mel.shape[1] < MEL_STEP_SIZE:
        pad = np.full((mel.shape[0], MEL_STEP_SIZE - mel.shape[1]), -MAX_ABS_VALUE, dtype=np.float32)
        mel = np.concatenate([mel, pad], axis=1)
    # mel hop=200, sr=16000 -> 每秒 80 个 mel bin

    # 3. 逐帧取 mel 窗口 (与 wav2lip256 inference_torch.py 一致)
    # mel_idx_multiplier = 80. / fps = 3.2 (25fps)
    mel_idx_multiplier = 80.0 / fps
    duration_sec = len(wav) / sr
    n_video_frames = max(1, int(duration_sec * fps))
    # 每个 mel 窗口 16 个 mel bin (syncnet_T=5 -> center+2前后=5帧->16mel)
    all_mel_windows = []
    for i in range(n_video_frames):
        start_idx = int(i * mel_idx_multiplier) - int(MEL_STEP_SIZE // 2)
        start_idx = max(0, start_idx)
        if start_idx + MEL_STEP_SIZE > mel.shape[1]:
            start_idx = mel.shape[1] - MEL_STEP_SIZE
            start_idx = max(0, start_idx)
        mel_crop = mel[:, start_idx: start_idx + MEL_STEP_SIZE]  # (80, 16)
        all_mel_windows.append(mel_crop.T)  # (16, 80)
    mel_frames = np.array(all_mel_windows, dtype=np.float32)  # (N, 16, 80)

    # ONNX encoder 输入 shape: (B, 80, 16)，所以转置
    mel_frames = np.transpose(mel_frames, (0, 2, 1))  # (N, 80, 16)

    # 4. ONNX 推理 (batch)
    encoder = Wav2LipEncoder(onnx_path=onnx_path)
    features = encoder.encode(mel_frames, batch_size=batch_size)  # (N, 512)

    # 5. 保存
    if out_path:
        np.save(out_path, features)
        print(f"[wav2lip_onnx] saved {out_path}, shape={features.shape}")

    return features


def extract_wav2lip_features_from_wav_dir(
    dataset_dir: str,
    onnx_path: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH,
) -> str:
    """
    对数据集目录自动寻找 audio.wav 并提取特征保存为 aud_wav2lip512.npy。
    返回保存的 npy 路径。
    """
    wav_path = os.path.join(dataset_dir, "aud.wav")
    if not os.path.exists(wav_path):
        wav_path = os.path.join(dataset_dir, "audio.wav")
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"找不到 aud.wav 或 audio.wav: {dataset_dir}")
    out_path = os.path.join(dataset_dir, "aud_wav2lip512.npy")
    extract_wav2lip_features(wav_path, out_path=out_path, onnx_path=onnx_path, batch_size=batch_size)
    return out_path


# --------------- 命令行入口 ---------------

def main():
    parser = argparse.ArgumentParser(description="Wav2Lip ONNX 音频特征提取")
    parser.add_argument("--wav", type=str, required=True, help="输入 wav 路径")
    parser.add_argument("--out", type=str, default="", help="输出 .npy 路径 (默认 <wav>_wav2lip512.npy)")
    parser.add_argument("--onnx_path", type=str, default="", help="ONNX 模型路径")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH, help=f"推理 batch (默认 {DEFAULT_BATCH})")
    parser.add_argument("--sr", type=int, default=SAMPLE_RATE, help=f"采样率 (默认 {SAMPLE_RATE})")
    args = parser.parse_args()

    out_path = args.out if args.out else args.wav.replace(".wav", "_wav2lip512.npy")
    onnx_path = args.onnx_path if args.onnx_path else None

    t0 = time.time()
    feats = extract_wav2lip_features(
        args.wav, out_path=out_path, onnx_path=onnx_path, batch_size=args.batch_size, sr=args.sr
    )
    t1 = time.time()
    print(f"[wav2lip_onnx] done in {t1 - t0:.2f}s, shape={feats.shape}, batch={args.batch_size}")


if __name__ == "__main__":
    main()
