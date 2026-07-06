import glob
import csv
import time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from os import makedirs
from soundfile import write, read as sf_read
from os.path import join, dirname
from argparse import ArgumentParser

try:
    from torchaudio import load as ta_load
    from torchaudio.functional import resample as ta_resample
except Exception:
    ta_load = None
    ta_resample = None

# Set CUDA architecture list
from sgmse.util.other import set_torch_cuda_arch_list
set_torch_cuda_arch_list()

from sgmse.model import ScoreModel
from sgmse.util.other import pad_spec


def load_audio(path: str):
    if ta_load is not None:
        try:
            return ta_load(path)
        except Exception:
            pass

    audio, sr = sf_read(path, dtype="float32")
    if audio.ndim == 1:
        audio = audio[None, :]
    else:
        audio = np.transpose(audio)
    return torch.from_numpy(audio), sr


def resample_audio(y: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return y

    if ta_resample is not None:
        try:
            return ta_resample(y, orig_sr, target_sr)
        except Exception:
            pass

    # Fallback without librosa/numba dependency.
    new_len = int(round(y.shape[-1] * float(target_sr) / float(orig_sr)))
    y_res = F.interpolate(y.unsqueeze(0), size=new_len, mode="linear", align_corners=False)
    return y_res.squeeze(0)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--test_dir", type=str, required=True, help='Directory containing the test data')
    parser.add_argument("--enhanced_dir", type=str, required=True, help='Directory containing the enhanced data')
    parser.add_argument("--ckpt", type=str,  help='Path to model checkpoint')
    parser.add_argument("--sampler_type", type=str, default="pc", help="Sampler type for the PC sampler.")
    parser.add_argument("--corrector", type=str, choices=("ald", "langevin", "none"), default="ald", help="Corrector class for the PC sampler.")
    parser.add_argument("--corrector_steps", type=int, default=1, help="Number of corrector steps")
    parser.add_argument("--snr", type=float, default=0.5, help="SNR value for (annealed) Langevin dynmaics")
    parser.add_argument("--N", type=int, default=30, help="Number of reverse steps")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use for inference")
    parser.add_argument("--t_eps", type=float, default=0.03, help="The minimum process time (0.03 by default)")
    parser.add_argument("--metadata_csv", type=str, default=None, help="Optional CSV path for per-file timing metadata")
    args = parser.parse_args()

    # Load score model 
    model = ScoreModel.load_from_checkpoint(args.ckpt, map_location=args.device, weights_only=False)
    model.t_eps = args.t_eps
    model.eval()

    # Get list of noisy files
    noisy_files = []
    noisy_files += sorted(glob.glob(join(args.test_dir, '*.wav')))
    noisy_files += sorted(glob.glob(join(args.test_dir, '**', '*.wav')))
    noisy_files += sorted(glob.glob(join(args.test_dir, '*.flac')))
    noisy_files += sorted(glob.glob(join(args.test_dir, '**', '*.flac')))

    # Check if the model is trained on 48 kHz data
    if model.backbone == 'ncsnpp_48k':
        target_sr = 48000
        pad_mode = "reflection"
    elif model.backbone == 'ncsnpp_v2':
        target_sr = 16000
        pad_mode = "reflection"
    else:
        target_sr = 16000
        pad_mode = "zero_pad"

    metadata_rows = []

    # Enhance files
    for noisy_file in tqdm(noisy_files):
        start_time = time.perf_counter()
        filename = noisy_file.replace(args.test_dir, "")
        filename = filename[1:] if filename.startswith("/") else filename

        # Load wav
        y, sr = load_audio(noisy_file)

        # Resample if necessary
        if sr != target_sr:
            y = resample_audio(y, sr, target_sr)

        T_orig = y.size(1)   

        # Normalize
        norm_factor = y.abs().max()
        y = y / norm_factor
        
        # Prepare DNN input
        Y = torch.unsqueeze(model._forward_transform(model._stft(y.to(args.device))), 0)
        Y = pad_spec(Y, mode=pad_mode)
        
        # Reverse sampling
        if model.sde.__class__.__name__ == 'OUVESDE':
            if args.sampler_type == 'pc':
                sampler = model.get_pc_sampler('reverse_diffusion', args.corrector, Y.to(args.device), N=args.N, 
                    corrector_steps=args.corrector_steps, snr=args.snr)
            elif args.sampler_type == 'ode':
                sampler = model.get_ode_sampler(Y.to(args.device), N=args.N)
            else:
                raise ValueError(f"Sampler type {args.sampler_type} not supported")
        elif model.sde.__class__.__name__ == 'SBVESDE':
            sampler_type = 'ode' if args.sampler_type == 'pc' else args.sampler_type
            sampler = model.get_sb_sampler(sde=model.sde, y=Y.to(args.device), sampler_type=sampler_type)
        else:
            raise ValueError(f"SDE {model.sde.__class__.__name__} not supported")
            
        sample, _ = sampler()
        
        # Backward transform in time domain
        x_hat = model.to_audio(sample.squeeze(), T_orig)

        # Renormalize
        x_hat = x_hat * norm_factor

        # Write enhanced wav file
        makedirs(dirname(join(args.enhanced_dir, filename)), exist_ok=True)
        write(join(args.enhanced_dir, filename), x_hat.cpu().numpy(), target_sr)

        eval_time_seconds = time.perf_counter() - start_time
        duration_seconds = float(T_orig / target_sr)
        rtf = eval_time_seconds / duration_seconds if duration_seconds > 0 else 0.0
        metadata_rows.append({
            "filename": filename,
            "input_path": noisy_file,
            "output_path": join(args.enhanced_dir, filename),
            "evaluation_time_seconds": f"{eval_time_seconds:.6f}",
            "audio_duration_seconds": f"{duration_seconds:.6f}",
            "num_samples": str(T_orig),
            "sample_rate_hz": str(target_sr),
            "real_time_factor": f"{rtf:.6f}",
        })

    if args.metadata_csv is not None:
        makedirs(dirname(args.metadata_csv), exist_ok=True)
        with open(args.metadata_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "filename",
                    "input_path",
                    "output_path",
                    "evaluation_time_seconds",
                    "audio_duration_seconds",
                    "num_samples",
                    "sample_rate_hz",
                    "real_time_factor",
                ],
            )
            writer.writeheader()
            writer.writerows(metadata_rows)
