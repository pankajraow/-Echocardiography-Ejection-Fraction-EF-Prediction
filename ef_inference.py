import os
import cv2
import torch
import torchvision
import numpy as np
import click
import tqdm
import json

# Default normalization statistics (Kinetics-400), as a fallback
# The original EchoNet-Dynamic likely uses dataset-specific stats, 
# but Kinetics stats are a reasonable starting point for pretrained video models.
# Values are for [0, 255] range or [0, 1]? 
# Torchvision models usually expect [0, 1] range + normalization.
# We will convert to [0, 1] then normalize.
DEFAULT_MEAN = [0.43216, 0.394666, 0.37645]
DEFAULT_STD = [0.22803, 0.22145, 0.216989]

def load_video(path, max_frames=None, resize=(112, 112)):
    """Loads a video, resizes frames, and returns a numpy array (F, H, W, C)."""
    cap = cv2.VideoCapture(path)
    frames = []
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize
        frame = cv2.resize(frame, resize)
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

        if max_frames and len(frames) >= max_frames:
            break
            
    cap.release()
    return np.array(frames)

def preprocess_clip(frames, mean, std):
    """
    (T, H, W, C) -> (C, T, H, W) tensor, normalized.
    """
    # Convert to float32 [0, 1]
    frames = frames.astype(np.float32) / 255.0
    
    # Normalize
    # frames: T, H, W, C
    frames = (frames - np.array(mean)) / np.array(std)
    
    # Permute to C, T, H, W
    frames = frames.transpose(3, 0, 1, 2)
    return torch.from_numpy(frames).float()

@click.command()
@click.option("--video", type=click.Path(exists=True), required=True, help="Path to input video (AVI/MP4)")
@click.option("--weights", type=click.Path(exists=True), required=False, help="Path to pretrained weights (.pt file). If not provided, will inspect default locations.")
@click.option("--out", type=click.Path(), default="output/results.json", help="Path to output JSON file")
@click.option("--clips", type=int, default=10, help="Number of clips to sample for inference")
def main(video, weights, out, clips):
    """
    EchoNet-Dynamic / Pediatric EF Inference
    
    Estimates Ejection Fraction (EF) from an echocardiogram video.
    """
    
    # 0. Validate Input
    if not os.path.exists(video):
        print(f"Error: Video not found at {video}")
        return

    file_size_mb = os.path.getsize(video) / (1024 * 1024)
    if file_size_mb > 50:
        print(f"Error: File size {file_size_mb:.2f} MB exceeds limit 50 MB.")
        return

    ext = os.path.splitext(video)[1].lower()
    if ext not in [".avi", ".mp4"]:
        print(f"Error: Invalid file type {ext}. Supported: AVI, MP4.")
        return

    print(f"Processing {video}...")
    
    # 1. Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize architecture
    # EchoNet uses r2plus1d_18
    try:
        model = torchvision.models.video.r2plus1d_18(pretrained=False) # We load custom weights
    except Exception as e:
         # Fallback for older torch versions if needed
         print(f"Error loading model architecture: {e}")
         return

    # Replace head for regression (EF prediction)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    
    # Load Weights
    # If weights not provided, check local 'weights/best.pt'
    if weights is None:
        possible_paths = [
            "weights/best.pt",
            "weights/echonet_pediatric.pt",
            "weights/echonet_dynamic.pt"
        ]
        for p in possible_paths:
            if os.path.exists(p):
                weights = p
                break
    
    if weights and os.path.exists(weights):
        print(f"Loading weights from {weights}")
        try:
            checkpoint = torch.load(weights, map_location=device)
            # Handle state_dict keys (DataParallel wrapping 'module.')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
            
            # Remove 'module.' prefix if present
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k
                new_state_dict[name] = v
            
            model.load_state_dict(new_state_dict)
        except Exception as e:
            print(f"Error loading weights: {e}")
            return
    else:
        print("Warning: No weights found. Running with initialized weights (Garbage output expected).")
        print("Please download weights and provide --weights path.")
        
    model.to(device)
    model.eval()

    # 2. Process Video
    # EchoNet typically uses 32 frames with period 2 => 64 frames context.
    FRAMES_PER_CLIP = 32
    PERIOD = 2
    REQUIRED_LENGTH = FRAMES_PER_CLIP * PERIOD
    
    # Load all frames
    prep_start_time = os.times()[4]
    video_frames = load_video(video, resize=(112, 112))
    total_frames = video_frames.shape[0]
    print(f"Loaded video: {total_frames} frames, shape {video_frames.shape}")
    
    if total_frames < FRAMES_PER_CLIP:
         # Pad or duplicate
         print("Video too short, looping content.")
         while video_frames.shape[0] < REQUIRED_LENGTH:
             video_frames = np.concatenate([video_frames, video_frames], axis=0)
             
    total_frames = video_frames.shape[0]
    prep_end_time = os.times()[4]
    
    # Sample clips
    # We'll take `clips` uniformly spaced starts
    import random
    
    predictions = []
    
    clip_starts = np.linspace(0, max(0, total_frames - REQUIRED_LENGTH), clips).astype(int)
    # Ensure unique if short
    clip_starts = np.unique(clip_starts)

    print(f"Running inference on {len(clip_starts)} clips...")
    
    inference_start_time = os.times()[4]
    
    with torch.no_grad():
        for start_idx in clip_starts:
            # Gather frames with period
            indices = [start_idx + i * PERIOD for i in range(FRAMES_PER_CLIP)]
            indices = [min(i, total_frames - 1) for i in indices]
            
            clip = video_frames[indices]
            
            # Preprocessing for this clip (part of inference pipeline usually, but can be split)
            tensor = preprocess_clip(clip, DEFAULT_MEAN, DEFAULT_STD)
            tensor = tensor.unsqueeze(0).to(device)
            
            output = model(tensor)
            pred_ef = output.item()
            predictions.append(pred_ef)
            
    inference_end_time = os.times()[4]
    inference_duration = inference_end_time - inference_start_time
    
    # 3. Output
    avg_ef = np.mean(predictions)
    std_ef = np.std(predictions)
    
    # Determine output directory and base name
    out_path = os.path.abspath(out)
    out_dir = os.path.dirname(out_path)
    if not out_dir:
        out_dir = os.getcwd()
    
    out_name = os.path.splitext(os.path.basename(out_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    
    # Create plot
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.plot(predictions, marker='o')
    plt.title(f"Predicted EF per Clip (Avg: {avg_ef:.1f}%)")
    plt.xlabel("Clip Index")
    plt.ylabel("EF (%)")
    plt.grid(True)
    plt.axhline(avg_ef, color='r', linestyle='--', label='Mean EF')
    plt.legend()
    
    plot_filename = f"{out_name}_plot.png"
    plot_path = os.path.join(out_dir, plot_filename)
    plt.savefig(plot_path)
    plt.close()

    # Save visualization frame
    if video_frames is not None and len(video_frames) > 0:
        vis_frame = video_frames[0].copy()
        vis_frame = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
        cv2.putText(vis_frame, f"Pred EF: {avg_ef:.1f}%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        frame_filename = f"{out_name}_frame_sample.jpg"
        frame_path = os.path.join(out_dir, frame_filename)
        cv2.imwrite(frame_path, vis_frame)

    result = {
        "Predicted Ejection Fraction (%)": round(float(avg_ef), 2),
        "Predicted End-Diastolic/Systolic Frames": "Not available (Requires segmentation model)",
        "Latency Metrics": {
            "Preprocessing Time (s)": round(prep_end_time - prep_start_time, 4),
            "Inference Time (s)": round(inference_duration, 4),
            "Total Time (s)": round((inference_end_time - prep_start_time), 4)
        },
        "Metadata": {
            "Video Path": video,
            "Number of Clips": len(predictions),
            "EF Standard Deviation": round(float(std_ef), 2),
            "Generated Files": [plot_filename, frame_filename]
        }
    }
    
    print(f"Result: EF = {avg_ef:.2f}%")
    print(f"Latency: Preprocessing {result['Latency Metrics']['Preprocessing Time (s)']}s, Inference {result['Latency Metrics']['Inference Time (s)']}s")
    
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=4)
    print(f"Saved JSON results to {out_path}")

if __name__ == "__main__":
    main()
